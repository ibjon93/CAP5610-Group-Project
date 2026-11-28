"""COIN++ (Dupont et al., 2022): neural compression with a SHARED base network.

Paper: "COIN++: Neural Compression Across Modalities" (arXiv 2201.12904)
Official code: https://github.com/EmilienDupont/coinpp

How it differs from COIN (Step 4):
  COIN    : every image gets its own network; all its weights are the file.
  COIN++  : one base network is shared by all images (the decoder already has
            it). Each image is stored as a short LATENT vector, which is mapped
            to MODULATIONS: per-neuron shifts added inside the base network.

    image  ->  fit latent (3 gradient steps)  ->  quantise  ->  entropy-code   (encoder)
    bits   ->  decode latent  ->  modulations  ->  base SIREN at every (x, y)  (decoder)

The base network is META-LEARNED (MAML): it is trained so that just a few
gradient steps on the latent, starting from zero, fit any tissue image well.

Differences from the official implementation (kept simple for a course project):
  * Meta-SGD: each latent dimension has its own learned inner step size
    (from the authors' follow-up "Functa"); helps short training runs.
  * Quantisation: per-dimension standardisation, then uniform bins in
    [-3 std, +3 std]. Probabilities for entropy coding are counted on the
    validation split, and the rate is the ideal arithmetic-coding length
    (-log2 p per symbol), which a real arithmetic coder matches within a few bits.
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn

from histocomp.coin import make_coords


# ======================================================================= model
class ModulatedSiren(nn.Module):
    """SIREN whose hidden layers are shifted by per-image modulations.

    hidden layer i:  h = sin( w0 * (W_i h + b_i + beta_i) )
    beta (all layers together) = latent_to_mod(latent)      <- the only per-image part
    """

    def __init__(self, width=128, depth=4, latent_dim=128, w0=50.0, inner_lr_init=1e-2):
        super().__init__()
        self.width, self.depth, self.w0 = width, depth, w0

        # Shared base network: 2 -> width -> ... -> width -> 3
        dims = [2] + [width] * depth
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(depth))
        self.out = nn.Linear(width, 3)
        self._siren_init()

        # Latent (e.g. 128 numbers) -> one shift per hidden neuron (width * depth numbers)
        self.latent_to_mod = nn.Linear(latent_dim, width * depth)
        nn.init.zeros_(self.latent_to_mod.bias)  # latent = 0  ->  no shift

        # Meta-SGD: a learned step size for every latent dimension
        self.inner_lr = nn.Parameter(torch.full((latent_dim,), inner_lr_init))

    def _siren_init(self):
        """Same SIREN initialisation as Step 4, needed for sine networks to train."""
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                d_in = layer.in_features
                bound = 1.0 / d_in if i == 0 else math.sqrt(6.0 / d_in) / self.w0
                layer.weight.uniform_(-bound, bound)
            bound = math.sqrt(6.0 / self.width) / self.w0
            self.out.weight.uniform_(-bound, bound)

    def forward(self, coords, latent):
        """coords (P, 2) shared, latent (B, d) per image -> colours (B, P, 3)."""
        B = latent.shape[0]
        mods = self.latent_to_mod(latent).view(B, self.depth, 1, self.width)  # per-layer shifts
        h = coords.unsqueeze(0)                                                # (1, P, 2)
        for i, layer in enumerate(self.layers):
            # layer(h) is (1 or B, P, width); adding (B, 1, width) gives each image its own shift
            h = torch.sin(self.w0 * (layer(h) + mods[:, i]))
        return self.out(h)


def per_image_mse(pred, target):
    """Mean squared error of each image separately -> shape (B,)."""
    return ((pred - target) ** 2).mean(dim=(1, 2))


# ======================================================================= patches
def patch_grid(images, patch_size):
    """View NHWC images as a grid of non-overlapping square patches."""
    count, height, width, channels = images.shape
    if patch_size < 1 or height % patch_size or width % patch_size:
        raise ValueError(f"Patch size {patch_size} must divide the image dimensions {height}×{width}.")
    rows, cols = height // patch_size, width // patch_size
    grid = images.reshape(count, rows, patch_size, cols, patch_size, channels)
    return grid.transpose(0, 1, 3, 2, 4, 5)


def split_patches(images, patch_size):
    """Pack each image's patches in row-major order."""
    grid = patch_grid(images, patch_size)
    return grid.reshape(-1, *grid.shape[3:])


def stitch_patches(patches, image_shape):
    """Restore images from the patch order produced by split_patches."""
    count, height, width, channels = image_shape
    _, patch_size, patch_width, patch_channels = patches.shape
    if (patch_size == 0 or patch_size != patch_width or patch_channels != channels
            or height % patch_size or width % patch_size):
        raise ValueError("Patch geometry does not match the output image dimensions.")
    grid = patches.reshape(count, height // patch_size, width // patch_size,
                           patch_size, patch_size, channels)
    return grid.transpose(0, 1, 3, 2, 4, 5).reshape(image_shape)


# ======================================================================= fitting latents
def inner_fit(model, coords, target, steps, create_graph):
    """The inner loop: fit one latent per image by gradient descent, starting at 0.

    create_graph=True during meta-training: keeps the computation graph so the
    outer update can learn "how to make these steps work well" (second-order MAML).
    """
    B = target.shape[0]
    latent = torch.zeros(B, model.inner_lr.shape[0], device=target.device, requires_grad=True)
    for _ in range(steps):
        # Sum of per-image losses: each latent's gradient depends only on its own image
        loss = per_image_mse(model(coords, latent), target).sum()
        grad, = torch.autograd.grad(loss, latent, create_graph=create_graph)
        # Keep the gradient to the learned step sizes in first-order training too.
        latent = latent - model.inner_lr * grad
    return latent


def to_target(images_uint8, device):
    """uint8 (B, H, W, 3) -> float colours in [0, 1], shape (B, H*W, 3)."""
    B = images_uint8.shape[0]
    return torch.from_numpy(images_uint8).float().div(255.0).reshape(B, -1, 3).to(device)


def fit_latents(model, images, steps, device, batch=64):
    """Encoder, part 1: find the latent vector of every image. Returns (N, d) numpy array."""
    model.eval()
    H, W = images.shape[1:3]
    coords = make_coords(H, W, device)
    out = []
    for s in range(0, len(images), batch):
        target = to_target(images[s:s + batch], device)
        with torch.enable_grad():  # we need gradients w.r.t. the latent even at test time
            latent = inner_fit(model, coords, target, steps, create_graph=False)
        out.append(latent.detach().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def decode(model, latents, size, device, batch=64):
    """Decoder: latent vectors (N, d) -> uint8 images (N, H, W, 3)."""
    model.eval()
    coords = make_coords(size, size, device)
    out = []
    for s in range(0, len(latents), batch):
        z = torch.from_numpy(latents[s:s + batch]).float().to(device)
        rgb = model(coords, z).clamp(0.0, 1.0)
        out.append((rgb * 255.0).round().to(torch.uint8).reshape(-1, size, size, 3).cpu().numpy())
    return np.concatenate(out)


# ======================================================================= meta-training
def meta_train(model, train_images, val_images, steps, batch, inner_steps, outer_lr,
               device, first_order=False, log_every=100, val_every=500,
               checkpoint_fn=None, start_step=0, history=None, opt_state=None, seed=0,
               patch_size=None):
    """Outer loop (MAML): update the shared network so that `inner_steps` steps fit any image.

    Each step:
      1. take a random batch of training patches (one patch per image in whole-image mode)
      2. inner loop: fit their latents from zero (keeping the graph)
      3. measure how well the fitted latents reconstruct the images
      4. backpropagate THROUGH the inner loop into the shared weights, and update them
    """
    train_grid = train_images[:, None, None] if patch_size is None else patch_grid(train_images, patch_size)
    grid_shape = train_grid.shape[:3]
    patch_count = math.prod(grid_shape)
    val_patches = val_images if patch_size is None else split_patches(val_images, patch_size)
    height, width = train_grid.shape[3:5]
    coords = make_coords(height, width, device)
    opt = torch.optim.Adam(model.parameters(), lr=outer_lr)
    if opt_state is not None:
        opt.load_state_dict(opt_state)
    rng = np.random.default_rng(seed + start_step)  # different batches after a resume
    history = history if history is not None else []

    t0, running = time.time(), []
    for step in range(start_step + 1, steps + 1):
        model.train()
        # Index the grid view to copy only the sampled patches into each batch.
        idx = np.unravel_index(rng.integers(0, patch_count, batch), grid_shape)
        target = to_target(train_grid[idx], device)

        latent = inner_fit(model, coords, target, inner_steps, create_graph=not first_order)
        mse = per_image_mse(model(coords, latent), target)       # quality AFTER the inner loop
        loss = mse.mean()

        opt.zero_grad()
        loss.backward()                                          # goes through the inner steps
        opt.step()
        with torch.no_grad():
            model.inner_lr.clamp_(min=0.0)                       # step sizes must stay positive

        running.append((10 * torch.log10(1.0 / mse.detach().clamp_min(1e-10))).mean().item())

        validate_now = step % val_every == 0 or step == steps
        if step % log_every == 0 or validate_now:
            done = step - start_step
            eta = (time.time() - t0) / done * (steps - step)
            train_psnr = float(np.mean(running))
            running = []
            msg = f"  step {step:>6}/{steps}  train PSNR {train_psnr:5.2f} dB"
            val_psnr = None
            if validate_now:
                # Score the same validation images, limiting GPU memory by batching.
                patch_errors = []
                for start in range(0, len(val_patches), batch):
                    val_target = to_target(val_patches[start:start + batch], device)
                    with torch.enable_grad():
                        vl = inner_fit(model, coords, val_target, inner_steps, create_graph=False)
                    with torch.no_grad():
                        vmse = per_image_mse(model(coords, vl), val_target)
                        patch_errors.append(vmse)
                # Equal-size patches contribute equally to each original image's MSE.
                image_errors = torch.cat(patch_errors).reshape(len(val_images), -1).mean(dim=1)
                val_psnr = (10 * torch.log10(1.0 / image_errors.clamp_min(1e-10))).mean().item()
                msg += f"  val PSNR {val_psnr:5.2f} dB"
            print(msg + f"  (ETA {eta / 60:5.1f} min)")
            history.append((step, train_psnr, val_psnr))
            if validate_now and checkpoint_fn is not None:
                checkpoint_fn(step, opt.state_dict(), history)
    return history


# ======================================================================= quantisation + rate
class LatentQuantizer:
    """Uniform quantiser + probability table for entropy coding.

    1. Standardise each latent dimension with its mean / std (measured on a
       calibration set; these are shared with the decoder, like the base network).
    2. Round to one of 2^bits evenly spaced levels between -clip and +clip std.
    3. Count how often each level occurs on the calibration set -> probability p.
       An arithmetic coder spends about -log2(p) bits on a symbol, so frequent
       levels (near the mean) are cheap and rare ones expensive.
    """

    def __init__(self, calib_latents, bits, clip=3.0):
        self.bits, self.clip = bits, clip
        self.levels = 2 ** bits
        self.step = 2 * clip / (self.levels - 1)                 # distance between levels
        self.mean = calib_latents.mean(axis=0)
        self.std = calib_latents.std(axis=0) + 1e-8
        # Probability of each level, shared by all dimensions (+1 so none is zero)
        counts = np.bincount(self.quantize(calib_latents).ravel(), minlength=self.levels) + 1
        self.probs = counts / counts.sum()

    def quantize(self, latents):
        """Real numbers -> integer symbols 0 .. 2^bits - 1."""
        z = (latents - self.mean) / self.std                     # standardise
        q = np.round((z + self.clip) / self.step)                # nearest level
        return np.clip(q, 0, self.levels - 1).astype(np.int64)   # values beyond +-clip are clipped

    def dequantize(self, symbols):
        """Integer symbols -> the real numbers the decoder will use."""
        return (symbols * self.step - self.clip) * self.std + self.mean

    def bits_per_image(self, symbols):
        """Ideal entropy-coded size of each image's latent, in bits."""
        return -np.log2(self.probs[symbols]).sum(axis=1)
