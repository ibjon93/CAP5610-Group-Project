"""Step 3 - JPEG baseline: the rate-distortion curve our neural codecs must beat.

For each JPEG quality setting we compress every image in the evaluation subset,
decode it, and record:
    rate        bits per pixel (full file, and payload only - see histocomp/jpeg.py)
    distortion  PSNR (dB) and MS-SSIM

Outputs (in results/step3_jpeg/):
    jpeg_per_image.csv       one row per (image, quality)    <- raw numbers
    jpeg_rd_curve.csv        mean over images per quality    <- the RD curve
    summary.txt              the curve as a table + header overhead
    rd_psnr.png              PSNR vs bpp
    rd_msssim.png            MS-SSIM vs bpp
    rd_psnr_per_class.png    PSNR vs bpp for each tissue class
    visual_examples.png      what the images look like at different qualities

Run from the project root:
    python step3_jpeg_baseline.py
"""
import argparse
import csv
import time

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from histocomp.data import SHORT_NAMES, eval_subset, results_dir
from histocomp.jpeg import jpeg_roundtrip
from histocomp.metrics import bits_per_pixel, ms_ssim, psnr
from histocomp.plotting import BLUE, GREY, INK, MUTED, ORANGE, apply_style

# Quality settings to sweep: dense at the low end, where the curve bends the most
DEFAULT_QUALITIES = [1, 3, 5, 8, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=64, help="image resolution (match Step 2)")
    p.add_argument("--per-class", type=int, default=50,
                   help="test images per class in the evaluation subset (9 classes)")
    p.add_argument("--qualities", type=int, nargs="+", default=DEFAULT_QUALITIES)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# ----------------------------------------------------------------- compression loop
def run_jpeg_sweep(images, qualities):
    """Compress all images at all qualities.

    Returns a dict of arrays, each shaped (n_qualities, n_images), plus the
    reconstructions (kept for the visual-examples figure).
    """
    n_q, n_img = len(qualities), len(images)
    h, w = images.shape[1:3]

    # Pre-allocate result arrays: rows = quality settings, columns = images
    res = {k: np.zeros((n_q, n_img)) for k in
           ("bytes_file", "bytes_payload", "psnr", "ms_ssim")}
    recons = np.zeros((n_q, *images.shape), dtype=np.uint8)

    for qi, q in enumerate(tqdm(qualities, desc="JPEG qualities")):
        # Encode + decode each image individually (JPEG is a per-image codec)
        for i, img in enumerate(images):
            recon, n_file, n_payload = jpeg_roundtrip(img, q)
            recons[qi, i] = recon
            res["bytes_file"][qi, i] = n_file
            res["bytes_payload"][qi, i] = n_payload

        # Distortion metrics are computed for the whole batch at once (faster)
        res["psnr"][qi] = psnr(images, recons[qi])
        res["ms_ssim"][qi] = ms_ssim(images, recons[qi])

    # Convert byte counts into the rate measure we report everywhere
    res["bpp_file"] = bits_per_pixel(res["bytes_file"], h, w)
    res["bpp_payload"] = bits_per_pixel(res["bytes_payload"], h, w)
    return res, recons


# ----------------------------------------------------------------- saving numbers
def save_csvs(res, qualities, labels, indices, out):
    # 1) Per-image table: lets us redo any analysis later without recompressing
    keys = ["bytes_file", "bytes_payload", "bpp_file", "bpp_payload", "psnr", "ms_ssim"]
    with open(out / "jpeg_per_image.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["test_index", "label", "class", "quality", *keys])
        for qi, q in enumerate(qualities):
            for i in range(len(labels)):
                wr.writerow([indices[i], labels[i], SHORT_NAMES[labels[i]], q,
                             *[f"{res[k][qi, i]:.6g}" for k in keys]])

    # 2) RD curve: average over images for each quality (one point per quality)
    with open(out / "jpeg_rd_curve.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["quality", "bpp_file", "bpp_payload", "psnr", "ms_ssim"])
        for qi, q in enumerate(qualities):
            wr.writerow([q, *[f"{res[k][qi].mean():.4f}" for k in
                              ("bpp_file", "bpp_payload", "psnr", "ms_ssim")]])


def write_summary(res, qualities, n_images, out):
    lines = [f"JPEG baseline on {n_images} test images (mean over images)", "",
             f"{'quality':>7} {'bpp_file':>9} {'bpp_payload':>12} {'PSNR dB':>8} {'MS-SSIM':>8}"]
    for qi, q in enumerate(qualities):
        lines.append(f"{q:>7} {res['bpp_file'][qi].mean():>9.3f} "
                     f"{res['bpp_payload'][qi].mean():>12.3f} "
                     f"{res['psnr'][qi].mean():>8.2f} {res['ms_ssim'][qi].mean():>8.4f}")

    # How much of each file is header? (same for every quality -> it's fixed overhead)
    header_bytes = (res["bytes_file"] - res["bytes_payload"]).mean()
    header_bpp = (res["bpp_file"] - res["bpp_payload"]).mean()
    lines += ["", f"Average JPEG header: {header_bytes:.0f} bytes = {header_bpp:.2f} bpp "
                  "of pure overhead per image"]

    text = "\n".join(lines)
    print(text)
    (out / "summary.txt").write_text(text + "\n")


# ----------------------------------------------------------------- figures
def plot_rd(res, qualities, metric, ylabel, title, fname, out):
    """Rate-distortion curve: mean metric vs mean bpp, one point per quality."""
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    y = res[metric].mean(axis=1)
    # Two series: same distortion, different ways of counting the rate
    for key, color, label in [("bpp_payload", BLUE, "JPEG, payload only (header shared)"),
                              ("bpp_file", ORANGE, "JPEG, full file")]:
        ax.plot(res[key].mean(axis=1), y, "-o", color=color, lw=2, ms=4, label=label)

    # Label a few quality settings on the payload curve so the axis is readable
    for qi, q in enumerate(qualities):
        if q in (5, 20, 50, 90):
            ax.annotate(f"q={q}", (res["bpp_payload"][qi].mean(), y[qi]),
                        textcoords="offset points", xytext=(6, -10), fontsize=8, color=MUTED)

    ax.set_xlabel("rate (bits per pixel)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(out / fname)
    plt.close(fig)


def plot_rd_per_class(res, labels, out):
    """Small multiples: each panel = one class in blue, the all-image average in grey."""
    fig, axes = plt.subplots(3, 3, figsize=(9, 8.5), sharex=True, sharey=True)
    x_all = res["bpp_payload"].mean(axis=1)
    y_all = res["psnr"].mean(axis=1)
    for c, ax in enumerate(axes.flat):
        m = labels == c  # images belonging to this class
        ax.plot(x_all, y_all, color=GREY, lw=2)  # context: overall average
        ax.plot(res["bpp_payload"][:, m].mean(axis=1), res["psnr"][:, m].mean(axis=1),
                "-o", color=BLUE, lw=2, ms=3)
        ax.set_title(SHORT_NAMES[c], fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("bpp (payload)")
    for ax in axes[:, 0]:
        ax.set_ylabel("PSNR (dB)")
    fig.suptitle("JPEG per tissue class (blue) vs average over all classes (grey)",
                 color=INK)
    fig.tight_layout()
    fig.savefig(out / "rd_psnr_per_class.png")
    plt.close(fig)


def plot_visual_examples(images, labels, recons, res, qualities, out,
                         show_classes=("ADI", "LYM", "NORM", "TUM"),
                         show_q=(3, 10, 30, 90)):
    """Grid: one row per class, original + reconstructions at a few qualities."""
    show_q = [q for q in show_q if q in qualities]
    rows = [SHORT_NAMES.index(c) for c in show_classes]
    fig, axes = plt.subplots(len(rows), 1 + len(show_q),
                             figsize=(1.9 * (1 + len(show_q)), 2.15 * len(rows)))
    for r, c in enumerate(rows):
        i = np.flatnonzero(labels == c)[0]  # first evaluation image of this class
        axes[r, 0].imshow(images[i], interpolation="nearest")
        axes[r, 0].set_title(f"{SHORT_NAMES[c]} original\n24 bpp", fontsize=8)
        for j, q in enumerate(show_q):
            qi = qualities.index(q)
            axes[r, j + 1].imshow(recons[qi, i], interpolation="nearest")
            axes[r, j + 1].set_title(
                f"q={q}: {res['bpp_payload'][qi, i]:.2f} bpp\n"
                f"{res['psnr'][qi, i]:.1f} dB, MS-SSIM {res['ms_ssim'][qi, i]:.3f}",
                fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("JPEG reconstructions (bpp = payload only)", color=INK, y=1.0)
    fig.tight_layout()
    fig.savefig(out / "visual_examples.png")
    plt.close(fig)


# ----------------------------------------------------------------- main
def main():
    t_start = time.time()  # measure the total run time
    args = parse_args()
    apply_style()
    out = results_dir("step3_jpeg", args.size)

    # Same fixed subset that COIN and COIN++ will be evaluated on later
    images, labels, indices = eval_subset(args.size, args.per_class, args.seed)
    print(f"Evaluation subset: {len(images)} test images at {args.size}px")

    res, recons = run_jpeg_sweep(images, args.qualities)

    save_csvs(res, args.qualities, labels, indices, out)
    write_summary(res, args.qualities, len(images), out)

    plot_rd(res, args.qualities, "psnr", "PSNR (dB)",
            "JPEG rate-distortion: PSNR", "rd_psnr.png", out)
    plot_rd(res, args.qualities, "ms_ssim", "MS-SSIM",
            "JPEG rate-distortion: MS-SSIM", "rd_msssim.png", out)
    plot_rd_per_class(res, labels, out)
    plot_visual_examples(images, labels, recons, res, args.qualities, out)

    # Total run time: printed and stored next to the results
    msg = f"Total run time: {(time.time() - t_start) / 60:.1f} min"
    with open(out / "summary.txt", "a") as f:
        f.write(f"\n{msg}\n")
    print(f"\n{msg}. Outputs are in {out}")


if __name__ == "__main__":
    main()
