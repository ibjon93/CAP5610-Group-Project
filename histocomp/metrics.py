"""Rate and distortion metrics shared by every codec (JPEG, COIN, COIN++).

Rate       -> bits per pixel (bpp): how many bits the compressed image costs,
              divided by the number of pixels. Uncompressed RGB is 24 bpp.
Distortion -> PSNR (dB, higher is better): pixel-level error.
              MS-SSIM (0..1, higher is better): structural similarity across
              several scales; closer to how people judge image quality.

All functions take uint8 images shaped (N, H, W, 3) or a single (H, W, 3).
"""
import numpy as np
import torch
from pytorch_msssim import ms_ssim as _ms_ssim

# MS-SSIM downsamples the image 4 times (5 scales). pytorch_msssim requires
# the image side to be larger than (win_size - 1) * 16. The usual win_size of
# 11 needs > 160 px, so at 64x64 we use a 3x3 window (needs > 32 px).
# What matters is that every method is scored with the SAME setting.
MS_SSIM_WIN = 3


def _as_batch(images: np.ndarray) -> np.ndarray:
    """Add a batch axis if a single (H, W, 3) image is passed."""
    return images[None] if images.ndim == 3 else images


def bits_per_pixel(n_bytes, height: int, width: int):
    """Rate in bits per pixel: total bits / number of pixels."""
    return 8.0 * np.asarray(n_bytes, dtype=np.float64) / (height * width)


def psnr(original: np.ndarray, recon: np.ndarray) -> np.ndarray:
    """Peak signal-to-noise ratio per image, in dB.

    PSNR = 10 * log10(MAX^2 / MSE), with pixel values scaled to [0, 1] so MAX = 1.
    Each +3 dB roughly halves the mean squared error.
    """
    x = _as_batch(original).astype(np.float64) / 255.0
    y = _as_batch(recon).astype(np.float64) / 255.0
    # Mean squared error over all pixels and channels of each image
    mse = ((x - y) ** 2).reshape(len(x), -1).mean(axis=1)
    # Guard against a perfect reconstruction (MSE = 0 -> infinite PSNR)
    return 10.0 * np.log10(1.0 / np.maximum(mse, 1e-10))


def ms_ssim(original: np.ndarray, recon: np.ndarray) -> np.ndarray:
    """Multi-scale structural similarity per image (1.0 = identical)."""
    # pytorch_msssim expects float tensors shaped (N, C, H, W)
    x = torch.from_numpy(_as_batch(original)).permute(0, 3, 1, 2).float() / 255.0
    y = torch.from_numpy(_as_batch(recon)).permute(0, 3, 1, 2).float() / 255.0
    with torch.no_grad():  # pure evaluation, no gradients needed
        scores = _ms_ssim(x, y, data_range=1.0, size_average=False, win_size=MS_SSIM_WIN)
    return scores.cpu().numpy()
