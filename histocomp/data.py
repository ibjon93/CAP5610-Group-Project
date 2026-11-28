"""Loading PathMNIST and project-wide paths.

Every later step (JPEG baseline, COIN, COIN++) imports from here, so the
dataset, resolution and folders are defined in exactly one place.
"""
import json
from pathlib import Path

import numpy as np
from medmnist import INFO, PathMNIST

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"        # dataset downloads (git-ignored)


def results_root(size: int) -> Path:
    return PROJECT_ROOT / ("results" if size == 64 else f"results_{size}")

# ---------------------------------------------------------------- classes
# PathMNIST comes from the NCT-CRC-HE-100K colorectal cancer dataset.
# Standard abbreviations used in that literature, in label order 0..8:
SHORT_NAMES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]

# "Healthy vs unhealthy" comparison suggested by the professor:
HEALTHY_CLASS = 6  # NORM: normal colon mucosa
TUMOR_CLASS = 8    # TUM: colorectal adenocarcinoma epithelium


def class_names() -> list[str]:
    """Full class names as published in MedMNIST, in label order."""
    labels = INFO["pathmnist"]["label"]
    return [labels[str(i)] for i in range(len(labels))]


def load_split(split: str = "train", size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Return (images, labels) for one split.

    images: uint8 array of shape (N, size, size, 3), values 0..255
    labels: int array of shape (N,), values 0..8

    MedMNIST loads the archive for the requested resolution from data/.
    """
    if split not in ("train", "val", "test"):
        raise ValueError("split must be 'train', 'val' or 'test'")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds = PathMNIST(split=split, size=size, download=True, root=str(DATA_DIR))
    if ds.imgs.shape[1:] != (size, size, 3):
        raise ValueError(f"Expected {size}x{size} RGB PathMNIST images, got {ds.imgs.shape}.")
    return ds.imgs, ds.labels.squeeze(1).astype(int)


def eval_subset(size: int = 64, per_class: int = 50, seed: int = 0):
    """Fixed, class-balanced subset of the TEST split used to evaluate every codec.

    Compressing all 7,180 test images with every method is slow (especially
    COIN, which trains one network per image), so we evaluate on a subset.
    The chosen indices are saved per resolution, so JPEG, COIN and
    COIN++ are all scored on exactly the same images.

    Returns (images, labels, indices into the test split).
    """
    imgs, labels = load_split("test", size)

    root = results_root(size)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"eval_indices_{size}px_{per_class}per_class.json"

    if path.exists():
        # Reuse the saved selection so every step sees the same images
        idx = np.array(json.loads(path.read_text()), dtype=int)
    else:
        rng = np.random.default_rng(seed)
        # Draw `per_class` images from each of the 9 classes, sorted within a class
        idx = np.concatenate([
            np.sort(rng.choice(np.flatnonzero(labels == c), per_class, replace=False))
            for c in range(len(SHORT_NAMES))
        ])
        path.write_text(json.dumps(idx.tolist()))

    return imgs[idx], labels[idx], idx


def first_k_per_class(labels: np.ndarray, k: int) -> np.ndarray:
    """Positions of the first k images of each class (used to take the same
    180-image subset of the evaluation set in Steps 4, 5 and 6)."""
    return np.concatenate([np.flatnonzero(labels == c)[:k] for c in range(len(SHORT_NAMES))])


def results_dir(step: str, size: int = 64) -> Path:
    """Folder for one step's outputs, e.g. results/step2_data/."""
    out = results_root(size) / step
    out.mkdir(parents=True, exist_ok=True)
    return out
