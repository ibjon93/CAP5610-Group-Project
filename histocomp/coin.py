"""COIN: COmpression with Implicit Neural representations (Dupont et al., 2021).

Idea: an image is a function  f(x, y) -> (R, G, B).
We train a small neural network to BE that function for one image, then store
its weights (in 16-bit floats) as the compressed file. To decode, you run the
network at every pixel coordinate.

To make training fast we train many images at once: each image still gets its
own completely independent network, but all networks are stored in stacked
tensors and run with batched matrix multiplies (torch.bmm). Image i only ever
sees its own weights, so this is identical to training them one by one.
"""
import math
import subprocess
import sys
import time

import numpy as np
import torch

BITS_PER_WEIGHT = 16  # weights stored as half-precision floats, as in the COIN paper

# Tiny program that runs the exact operations COIN needs (batched matmul + backward)
# on the Apple GPU. On some macOS / PyTorch combinations this crashes the whole
# Python process, which try/except cannot catch, so we run it in a child process.
_MPS_TEST = (
    "import torch;"
    "a = torch.randn(4, 8, 8, device='mps', requires_grad=True);"
    "b = torch.randn(4, 8, 3, device='mps');"
    "torch.sin(torch.bmm(a, b)).sum().backward();"
    "torch.mps.synchronize()"
)


def _mps_works() -> bool:
    """True if the Apple GPU can run COIN's operations without crashing."""
    if not torch.backends.mps.is_available():
        return False
    result = subprocess.run([sys.executable, "-c", _MPS_TEST],
                            capture_output=True, timeout=120)
    return result.returncode == 0  # a crash gives a non-zero exit code


def get_device(requested: str = "auto") -> torch.device:
    """Pick where to train.

    requested: "auto" (default), "mps", "cuda" or "cpu".
    "auto" tries CUDA, then the Apple GPU (after a crash test), then the CPU.
    """
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if _mps_works():
        return torch.device("mps")
    if torch.backends.mps.is_available():
        print("Note: the Apple GPU (mps) failed a self-test on this macOS/PyTorch "
              "combination, so training runs on the CPU instead.")
    return torch.device("cpu")


def make_coords(height: int, width: int, device) -> torch.Tensor:
    """All pixel coordinates, scaled to [-1, 1], shape (H*W, 2) as (x, y)."""
    ys = torch.linspace(-1, 1, height)
    xs = torch.linspace(-1, 1, width)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # row-major, matches image layout
    return torch.stack([xx, yy], dim=-1).reshape(-1, 2).to(device)


def layer_dims(hidden_layers: int, width: int, in_dim: int = 2, out_dim: int = 3):
    """Sizes of every layer: 2 inputs (x, y) -> hidden ... -> 3 outputs (R, G, B)."""
    return [in_dim] + [width] * hidden_layers + [out_dim]


def count_params(hidden_layers: int, width: int) -> int:
    """Number of weights + biases in the network = number of values we must store."""
    dims = layer_dims(hidden_layers, width)
    return sum(d_in * d_out + d_out for d_in, d_out in zip(dims[:-1], dims[1:]))


def coin_bpp(hidden_layers: int, width: int, height: int, width_px: int) -> float:
    """Rate known BEFORE training: (#params x 16 bits) / #pixels."""
    return count_params(hidden_layers, width) * BITS_PER_WEIGHT / (height * width_px)


class BatchedSiren(torch.nn.Module):
    """`n_images` independent SIREN networks evaluated in parallel.

    SIREN = an MLP whose activation is sin(w0 * z). Sine activations let a small
    network represent sharp edges and fine texture from raw (x, y) inputs,
    which ReLU networks struggle with (they produce blurry images).
    """

    def __init__(self, n_images: int, hidden_layers: int, width: int, w0: float = 30.0):
        super().__init__()
        self.w0 = w0
        dims = layer_dims(hidden_layers, width)
        self.weights = torch.nn.ParameterList()
        self.biases = torch.nn.ParameterList()

        for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
            # SIREN initialisation (Sitzmann et al., 2020). It keeps the signal
            # well-scaled through the sine layers; without it training fails.
            if i == 0:
                bound = 1.0 / d_in                       # first layer
            else:
                bound = math.sqrt(6.0 / d_in) / w0       # later layers
            # One weight matrix per image: shape (n_images, d_in, d_out)
            W = torch.empty(n_images, d_in, d_out).uniform_(-bound, bound)
            b = torch.empty(n_images, 1, d_out).uniform_(-1 / math.sqrt(d_in), 1 / math.sqrt(d_in))
            self.weights.append(torch.nn.Parameter(W))
            self.biases.append(torch.nn.Parameter(b))

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """coords (P, 2) shared by all images -> predicted colours (n_images, P, 3)."""
        n = self.weights[0].shape[0]
        h = coords.unsqueeze(0).expand(n, -1, -1)       # same coordinates for every image
        last = len(self.weights) - 1
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            h = torch.bmm(h, W) + b                      # per-image linear layer
            if i < last:
                h = torch.sin(self.w0 * h)               # sine activation (not on the output)
        return h


def fit_coin(images: np.ndarray, hidden_layers: int, width: int, steps: int = 2000,
             lr: float = 1e-3, device=None, log_every: int = 50):
    """Overfit one SIREN per image, then quantise its weights to 16 bits.

    images: uint8 (B, H, W, 3)
    Returns (reconstructions uint8 (B, H, W, 3), history list of (step, mean PSNR)).
    """
    device = device or get_device()
    B, H, W, _ = images.shape

    # Targets: colours in [0, 1], flattened to (B, H*W, 3) to match the coordinate list
    target = torch.from_numpy(images).float().div(255.0).reshape(B, -1, 3).to(device)
    coords = make_coords(H, W, device)

    model = BatchedSiren(B, hidden_layers, width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # Keep the best weights seen for each image (training can get noisy near the end)
    best_mse = torch.full((B,), float("inf"), device=device)
    best_params = [p.detach().clone() for p in model.parameters()]
    history = []

    for step in range(1, steps + 1):
        pred = model(coords)
        # Per-image mean squared error. Summing them keeps every image's gradient
        # independent: image i's loss only depends on image i's weights.
        mse = ((pred - target) ** 2).mean(dim=(1, 2))
        opt.zero_grad()
        mse.sum().backward()
        opt.step()

        if step % log_every == 0 or step == steps:
            with torch.no_grad():
                mse_now = ((model(coords) - target) ** 2).mean(dim=(1, 2))
                improved = mse_now < best_mse
                best_mse = torch.where(improved, mse_now, best_mse)
                # Copy weights only for the images that improved
                for bp, p in zip(best_params, model.parameters()):
                    mask = improved.view(-1, *([1] * (p.dim() - 1)))
                    bp.copy_(torch.where(mask, p.detach(), bp))
                mean_psnr = (10 * torch.log10(1.0 / mse_now.clamp_min(1e-10))).mean().item()
                history.append((step, mean_psnr))

    with torch.no_grad():
        # Restore the best weights, then simulate storing them as 16-bit floats.
        # Decoding uses these rounded weights, so the distortion we measure is real.
        for p, bp in zip(model.parameters(), best_params):
            p.copy_(bp.half().float())
        recon = model(coords).clamp(0.0, 1.0)

    # A real decoder outputs 8-bit pixels, so round to uint8 before measuring quality
    recon = (recon * 255.0).round().to(torch.uint8).reshape(B, H, W, 3).cpu().numpy()
    return recon, history


def fit_coin_in_batches(images, hidden_layers, width, batch_size=180, **kwargs):
    """Run fit_coin over chunks of images (limits memory), concatenating results."""
    recons, histories = [], []
    for start in range(0, len(images), batch_size):
        t0 = time.time()
        r, h = fit_coin(images[start:start + batch_size], hidden_layers, width, **kwargs)
        recons.append(r)
        histories.append(h)
        print(f"    images {start}-{start + len(r) - 1}: "
              f"final PSNR {h[-1][1]:.2f} dB, {time.time() - t0:.0f}s")
    # Average the training curves across chunks, weighted by chunk size
    sizes = np.array([len(r) for r in recons], dtype=float)
    steps = [s for s, _ in histories[0]]
    mean_curve = [(s, float(np.average([h[k][1] for h in histories], weights=sizes)))
                  for k, s in enumerate(steps)]
    return np.concatenate(recons), mean_curve
