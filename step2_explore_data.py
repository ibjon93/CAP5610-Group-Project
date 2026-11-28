"""Step 2 - Explore PathMNIST: what the data looks like before we compress it.

Produces (in results/step2_data/):
  summary.txt                 split sizes, class counts, raw size per image
  examples_per_class.png      a grid of sample images, one row per class
  class_counts.png            how many training images per class
  pca_all_classes.png         PCA of raw pixels, one panel per class
  pca_healthy_vs_tumor.png    PCA: normal mucosa vs tumour epithelium
  pca_explained_variance.png  how much variance the first k components keep
  pca_components.png          the mean image + first principal components as images

Run from the project root:
    python step2_explore_data.py              # 64x64 (default)
    python step2_explore_data.py --size 28    # quick test with the small version
"""
import argparse

import matplotlib
matplotlib.use("Agg")  # save figures to files; no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from histocomp.data import (HEALTHY_CLASS, SHORT_NAMES, TUMOR_CLASS,
                            class_names, load_split, results_dir)

# Colours: one blue for "the thing we're looking at", grey for context,
# blue/orange for the two-group comparison.
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#c9c8c2"
INK, MUTED = "#2b2b29", "#6b6a63"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.bbox": "tight",
})


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=64, choices=[28, 64, 128, 224],
                   help="image resolution in pixels")
    p.add_argument("--pca-per-class", type=int, default=600,
                   help="training images per class used for PCA (keeps it fast)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# ----------------------------------------------------------------- summary
def channel_stats(images, batch_size=64):
    """Compute RGB mean and standard deviation with bounded temporary arrays."""
    channel_sum = np.zeros(3, dtype=np.float64)
    square_sum = np.zeros(3, dtype=np.float64)
    count = 0
    for start in range(0, len(images), batch_size):
        pixels = images[start:start + batch_size].reshape(-1, 3).astype(np.float64)
        channel_sum += pixels.sum(axis=0)
        square_sum += np.einsum("ij,ij->j", pixels, pixels)
        count += len(pixels)
    mean = channel_sum / count
    return mean, np.sqrt(np.maximum(square_sum / count - mean**2, 0.0))


def summarize(splits, names, size, out):
    lines = [f"PathMNIST at {size}x{size} px", ""]
    for split, (imgs, labels) in splits.items():
        lines.append(f"{split:>5}: {len(imgs):>6} images, array shape {imgs.shape}, dtype {imgs.dtype}")
    lines.append("")

    # Raw (uncompressed) size: 3 channels x 8 bits per pixel = 24 bits per pixel.
    # This is the reference point for every compression rate we report later.
    raw_bytes = size * size * 3
    lines.append(f"Raw size per image: {raw_bytes} bytes = 24 bits per pixel (bpp)")
    lines.append("A codec at 1 bpp is therefore a 24x compression ratio.")
    lines.append("")

    train_labels = splits["train"][1]
    lines.append("Training images per class:")
    for c, name in enumerate(names):
        n = int((train_labels == c).sum())
        lines.append(f"  {c}  {SHORT_NAMES[c]:<5} {n:>6}  ({100 * n / len(train_labels):4.1f}%)  {name}")
    lines.append("")

    imgs = splits["train"][0]
    mean, std = channel_stats(imgs)
    lines.append(f"Per-channel mean (R,G,B): {np.round(mean, 1)}")
    lines.append(f"Per-channel std  (R,G,B): {np.round(std, 1)}")

    text = "\n".join(lines)
    print(text)
    (out / "summary.txt").write_text(text + "\n")


# ----------------------------------------------------------------- figures
def plot_examples(imgs, labels, names, out, n_cols=8, seed=0):
    rng = np.random.default_rng(seed)
    n_rows = len(names)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.1, n_rows * 1.15))
    for c in range(n_rows):
        idx = rng.choice(np.flatnonzero(labels == c), n_cols, replace=False)
        for j, i in enumerate(idx):
            ax = axes[c, j]
            ax.imshow(imgs[i], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axes[c, 0].set_ylabel(SHORT_NAMES[c], rotation=0, ha="right", va="center",
                              fontsize=10, color=INK)
    fig.suptitle("PathMNIST: random training images, one row per tissue class",
                 color=INK, y=1.0)
    fig.savefig(out / "examples_per_class.png")
    plt.close(fig)


def plot_class_counts(labels, names, out):
    counts = np.bincount(labels, minlength=len(names))
    order = np.arange(len(names))[::-1]  # label 0 on top
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh([f"{SHORT_NAMES[c]}  {names[c]}" for c in order], counts[order],
            color=BLUE, height=0.7)
    for y, c in enumerate(order):
        ax.text(counts[c], y, f" {counts[c]:,}", va="center", color=MUTED, fontsize=9)
    ax.set_xlabel("training images")
    ax.set_title("Training images per class", color=INK, loc="left")
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(out / "class_counts.png")
    plt.close(fig)


def balanced_sample(labels, per_class, seed):
    rng = np.random.default_rng(seed)
    idx = [rng.choice(np.flatnonzero(labels == c), min(per_class, (labels == c).sum()),
                      replace=False) for c in np.unique(labels)]
    return np.concatenate(idx)


def run_pca(imgs, labels, per_class, seed, n_components=50):
    """PCA on raw pixel values.

    Each image becomes one long vector (size*size*3 numbers in 0..1).
    PCA finds the directions in that space with the most variation.
    """
    idx = balanced_sample(labels, per_class, seed)
    X = imgs[idx].reshape(len(idx), -1).astype(np.float32)
    X /= 255.0
    pca = PCA(n_components=n_components, random_state=seed)
    Z = pca.fit_transform(X)
    return Z, labels[idx], pca


def plot_pca_all_classes(Z, y, names, out):
    # Nine classes is more than colour can reliably separate, so we use
    # small multiples: every panel shows all points in grey and one class in blue.
    fig, axes = plt.subplots(3, 3, figsize=(9, 9), sharex=True, sharey=True)
    for c, ax in enumerate(axes.flat):
        ax.scatter(Z[:, 0], Z[:, 1], s=3, color=GREY, alpha=0.5, linewidths=0)
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=5, color=BLUE, alpha=0.8, linewidths=0)
        ax.set_title(f"{SHORT_NAMES[c]}: {names[c]}", fontsize=9, color=INK, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("PC 1")
    for ax in axes[:, 0]:
        ax.set_ylabel("PC 2")
    fig.suptitle("PCA of raw pixels (first two components), one tissue class highlighted per panel",
                 color=INK)
    fig.tight_layout()
    fig.savefig(out / "pca_all_classes.png")
    plt.close(fig)


def plot_pca_healthy_vs_tumor(Z, y, names, out):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(Z[:, 0], Z[:, 1], s=3, color=GREY, alpha=0.35, linewidths=0,
               label="other classes")
    for c, color in [(HEALTHY_CLASS, BLUE), (TUMOR_CLASS, ORANGE)]:
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=7, color=color, alpha=0.75, linewidths=0,
                   label=f"{SHORT_NAMES[c]}: {names[c]}")
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.set_title("Healthy vs tumour tissue in PCA space", color=INK, loc="left")
    ax.legend(frameon=False, loc="best", fontsize=8, markerscale=2)
    fig.savefig(out / "pca_healthy_vs_tumor.png")
    plt.close(fig)


def plot_explained_variance(pca, out):
    cum = np.cumsum(pca.explained_variance_ratio_) * 100
    k = np.arange(1, len(cum) + 1)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(k, cum, color=BLUE, linewidth=2)
    for kk in (2, 10, 50):
        if kk <= len(cum):
            ax.plot(kk, cum[kk - 1], "o", color=BLUE, markersize=5)
            ax.annotate(f"{cum[kk - 1]:.0f}% with {kk}", (kk, cum[kk - 1]),
                        textcoords="offset points", xytext=(6, -12), color=MUTED, fontsize=9)
    ax.set_xlabel("number of principal components")
    ax.set_ylabel("variance explained (%)")
    ax.set_ylim(0, 100)
    ax.grid(color="#e6e5e0", linewidth=0.8)
    ax.set_title("Cumulative variance explained by PCA", color=INK, loc="left")
    fig.savefig(out / "pca_explained_variance.png")
    plt.close(fig)


def plot_components(pca, size, out, n=7):
    """Show the mean image and the first PCs as images (rescaled to 0..1 for display)."""
    imgs = [pca.mean_] + list(pca.components_[:n])
    titles = ["mean image"] + [f"PC {i + 1}" for i in range(n)]
    fig, axes = plt.subplots(1, len(imgs), figsize=(1.6 * len(imgs), 2))
    for ax, v, t in zip(axes, imgs, titles):
        im = v.reshape(size, size, 3)
        im = (im - im.min()) / (im.max() - im.min() + 1e-8)
        ax.imshow(im, interpolation="nearest")
        ax.set_title(t, fontsize=9, color=INK)
        ax.axis("off")
    fig.suptitle("What PCA learned: mean image and principal components", color=INK, y=1.05)
    fig.savefig(out / "pca_components.png")
    plt.close(fig)


# ----------------------------------------------------------------- main
def main():
    args = parse_args()
    out = results_dir("step2_data", args.size)
    names = class_names()

    print(f"Loading PathMNIST at {args.size}px (downloads into data/ on first run)...")
    splits = {s: load_split(s, args.size) for s in ("train", "val", "test")}
    summarize(splits, names, args.size, out)

    train_imgs, train_labels = splits["train"]
    print("\nMaking figures...")
    plot_examples(train_imgs, train_labels, names, out, seed=args.seed)
    plot_class_counts(train_labels, names, out)

    Z, y, pca = run_pca(train_imgs, train_labels, args.pca_per_class, args.seed)
    plot_pca_all_classes(Z, y, names, out)
    plot_pca_healthy_vs_tumor(Z, y, names, out)
    plot_explained_variance(pca, out)
    plot_components(pca, args.size, out)

    print(f"Done. Outputs are in {out}")


if __name__ == "__main__":
    main()
