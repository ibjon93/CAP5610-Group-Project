"""Step 4 - COIN: compress each image by overfitting a tiny SIREN network to it.

For several network sizes ("configs") we:
  1. compute the rate in advance: #params x 16 bits / #pixels
  2. train one network per image until it reproduces that image
  3. round the weights to 16-bit floats, decode, and measure PSNR / MS-SSIM
Each network size gives ONE point on the COIN rate-distortion curve.
Bigger network -> more bits -> better reconstruction.

Outputs (in results/step4_coin/):
    coin_per_image.csv        one row per (image, config)
    coin_rd_curve.csv         mean over images per config
    summary.txt               COIN table next to JPEG on the same images
    training_curves.png       PSNR during training, one line per config
    rd_psnr_vs_jpeg.png       COIN vs JPEG, PSNR
    rd_msssim_vs_jpeg.png     COIN vs JPEG, MS-SSIM
    visual_examples.png       COIN vs JPEG at (nearly) the same bpp
    recons_<config>.npz       reconstructions, reused in the final comparison (git-ignored)

Run from the project root (Step 3 must have been run first):
    python step4_coin.py --quick          # ~1-2 min smoke test: 9 images, 2 configs
    python step4_coin.py                  # default: 20 images per class (180 images)
    python step4_coin.py --images-per-class 50   # all 450 evaluation images (slow)
"""
import argparse
import csv
import time
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from histocomp.coin import coin_bpp, count_params, fit_coin_in_batches, get_device
from histocomp.data import RESULTS_DIR, SHORT_NAMES, eval_subset, results_dir
from histocomp.jpeg import jpeg_roundtrip
from histocomp.metrics import bits_per_pixel, ms_ssim, psnr
from histocomp.plotting import CATEGORICAL, INK, METHOD_COLORS, MUTED, apply_style

# Network sizes as "<hidden layers>x<width>". With 64x64 images these give
# roughly 0.3 to 3.6 bpp (see the printed table when the script starts).
DEFAULT_CONFIGS = ["2x6", "2x8", "2x12", "3x12", "3x16", "4x16"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--per-class", type=int, default=50,
                   help="size of the Step 3 evaluation subset (must match Step 3)")
    p.add_argument("--images-per-class", type=int, default=20,
                   help="how many of those images per class to compress with COIN")
    p.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    p.add_argument("--steps", type=int, default=2000, help="training steps per image")
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    p.add_argument("--batch", type=int, default=180, help="images trained in parallel")
    p.add_argument("--show-configs", nargs=2, default=["2x8", "3x12"],
                   help="two configs to show in the visual comparison")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"],
                   help="where to train; 'auto' tests the Apple GPU and falls back to CPU")
    p.add_argument("--quick", action="store_true", help="tiny smoke test")
    args = p.parse_args()
    if args.quick:
        # 1 image per class, 2 small configs, short training: checks that everything runs
        args.images_per_class, args.configs, args.steps = 1, ["2x8", "3x12"], 500
        args.show_configs = ["2x8", "3x12"]
    return args


def parse_config(cfg: str):
    """'3x12' -> (3 hidden layers, width 12)."""
    layers, width = cfg.lower().split("x")
    return int(layers), int(width)


def select_images(labels, k):
    """Positions (within the evaluation subset) of the first k images of each class."""
    return np.concatenate([np.flatnonzero(labels == c)[:k] for c in range(len(SHORT_NAMES))])


# ----------------------------------------------------------------- JPEG on the same images
def load_jpeg_curve(test_indices):
    """Average the Step 3 per-image JPEG results over exactly the images COIN used."""
    path = RESULTS_DIR / "step3_jpeg" / "jpeg_per_image.csv"
    if not path.exists():
        raise FileNotFoundError("Run step3_jpeg_baseline.py first.")
    wanted = set(int(i) for i in test_indices)
    by_q = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            if int(row["test_index"]) in wanted:
                by_q[int(row["quality"])].append(row)
    curve = {k: [] for k in ("quality", "bpp_payload", "bpp_file", "psnr", "ms_ssim")}
    for q in sorted(by_q):
        curve["quality"].append(q)
        for k in ("bpp_payload", "bpp_file", "psnr", "ms_ssim"):
            curve[k].append(np.mean([float(r[k]) for r in by_q[q]]))
    return {k: np.array(v) for k, v in curve.items()}


# ----------------------------------------------------------------- figures
def plot_training_curves(histories, out):
    """Mean PSNR during training. Flat at the end = training has converged."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, (cfg, hist) in enumerate(histories.items()):
        steps, values = zip(*hist)
        ax.plot(steps, values, color=CATEGORICAL[i % len(CATEGORICAL)], lw=2, label=cfg)
    ax.set_xlabel("training step")
    ax.set_ylabel("mean PSNR on the image being fitted (dB)")
    ax.set_title("COIN training: does each network size converge?")
    ax.legend(title="layers x width", fontsize=9, title_fontsize=9)
    fig.savefig(out / "training_curves.png")
    plt.close(fig)


def plot_rd_vs_jpeg(coin, jpeg, metric, ylabel, fname, out):
    """COIN points vs the JPEG curves on the same images."""
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.plot(jpeg["bpp_payload"], jpeg[metric], "-o", color=METHOD_COLORS["jpeg_payload"],
            lw=2, ms=3, label="JPEG, payload only")
    ax.plot(jpeg["bpp_file"], jpeg[metric], "-o", color=METHOD_COLORS["jpeg_file"],
            lw=2, ms=3, label="JPEG, full file")
    ax.plot(coin["bpp"], coin[metric], "-s", color=METHOD_COLORS["coin"],
            lw=2, ms=6, label="COIN (one network per image)")
    # Label each COIN point with its network size
    for x, y, cfg in zip(coin["bpp"], coin[metric], coin["config"]):
        ax.annotate(cfg, (x, y), textcoords="offset points", xytext=(5, 5),
                    fontsize=8, color=MUTED)
    ax.set_xlim(0, max(4.5, coin["bpp"].max() + 0.3))
    ax.set_xlabel("rate (bits per pixel)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"COIN vs JPEG: {ylabel}")
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(out / fname)
    plt.close(fig)


def plot_visual_examples(images, labels, recons, show_cfgs, size, out,
                         show_classes=("ADI", "LYM", "NORM", "TUM")):
    """Original | COIN config A | JPEG at the same bpp | COIN config B | JPEG at same bpp."""
    cols = 1 + 2 * len(show_cfgs)
    fig, axes = plt.subplots(len(show_classes), cols, figsize=(1.95 * cols, 2.2 * len(show_classes)))
    for r, cname in enumerate(show_classes):
        i = np.flatnonzero(labels == SHORT_NAMES.index(cname))[0]
        img = images[i]
        axes[r, 0].imshow(img, interpolation="nearest")
        axes[r, 0].set_title(f"{cname} original\n24 bpp", fontsize=8)
        for j, cfg in enumerate(show_cfgs):
            L, W = parse_config(cfg)
            target_bpp = coin_bpp(L, W, size, size)
            rec = recons[cfg][i]
            ax = axes[r, 1 + 2 * j]
            ax.imshow(rec, interpolation="nearest")
            ax.set_title(f"COIN {cfg}: {target_bpp:.2f} bpp\n"
                         f"{psnr(img, rec)[0]:.1f} dB, MS-SSIM {ms_ssim(img, rec)[0]:.3f}",
                         fontsize=8)
            # Find the JPEG quality whose payload size is closest to COIN's rate
            best = min((abs(bits_per_pixel(jpeg_roundtrip(img, q)[2], size, size) - target_bpp), q)
                       for q in range(1, 96))
            jrec, _, n_payload = jpeg_roundtrip(img, best[1])
            ax = axes[r, 2 + 2 * j]
            ax.imshow(jrec, interpolation="nearest")
            ax.set_title(f"JPEG q={best[1]}: {bits_per_pixel(n_payload, size, size):.2f} bpp\n"
                         f"{psnr(img, jrec)[0]:.1f} dB, MS-SSIM {ms_ssim(img, jrec)[0]:.3f}",
                         fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("COIN vs JPEG at matched rate (JPEG bpp = payload only)", color=INK, y=1.0)
    fig.tight_layout()
    fig.savefig(out / "visual_examples.png")
    plt.close(fig)


# ----------------------------------------------------------------- main
def main():
    t_start = time.time()  # measure the total run time
    args = parse_args()
    apply_style()
    out = results_dir("step4_coin")
    device = get_device(args.device)  # auto: GPU if it passes a crash test, else CPU

    # Same evaluation subset as Step 3, then the first k images of each class
    all_imgs, all_labels, all_idx = eval_subset(args.size, args.per_class)
    sel = select_images(all_labels, args.images_per_class)
    images, labels, test_idx = all_imgs[sel], all_labels[sel], all_idx[sel]
    print(f"Device: {device}. Compressing {len(images)} images with COIN, "
          f"{args.steps} steps each.\n")

    # The rate of every config is known before training: print it up front
    print(f"{'config':>7} {'params':>7} {'bpp':>6}")
    for cfg in args.configs:
        L, W = parse_config(cfg)
        print(f"{cfg:>7} {count_params(L, W):>7} {coin_bpp(L, W, args.size, args.size):>6.2f}")
    print()

    rows, histories, recons = [], {}, {}
    for cfg in args.configs:
        L, W = parse_config(cfg)
        bpp = coin_bpp(L, W, args.size, args.size)
        print(f"Config {cfg} ({count_params(L, W)} params, {bpp:.2f} bpp)")
        t0 = time.time()
        rec, hist = fit_coin_in_batches(images, L, W, batch_size=args.batch,
                                        steps=args.steps, lr=args.lr, device=device)
        print(f"  done in {time.time() - t0:.0f}s")

        recons[cfg], histories[cfg] = rec, hist
        # Keep the reconstructions for the final comparison step (file is git-ignored)
        np.savez_compressed(out / f"recons_{cfg}.npz", recons=rec, test_index=test_idx)

        # Measure quality of the decoded (16-bit weight) reconstructions
        p, m = psnr(images, rec), ms_ssim(images, rec)
        for i in range(len(images)):
            rows.append([test_idx[i], labels[i], SHORT_NAMES[labels[i]], cfg,
                         count_params(L, W), f"{bpp:.6g}", f"{p[i]:.6g}", f"{m[i]:.6g}"])

    # ---- save per-image results
    with open(out / "coin_per_image.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["test_index", "label", "class", "config", "params", "bpp", "psnr", "ms_ssim"])
        wr.writerows(rows)

    # ---- RD curve: mean over images for each config
    coin = {"config": [], "bpp": [], "psnr": [], "ms_ssim": []}
    for cfg in args.configs:
        r = [row for row in rows if row[3] == cfg]
        coin["config"].append(cfg)
        coin["bpp"].append(float(r[0][5]))
        coin["psnr"].append(np.mean([float(x[6]) for x in r]))
        coin["ms_ssim"].append(np.mean([float(x[7]) for x in r]))
    coin = {k: np.array(v) for k, v in coin.items()}
    with open(out / "coin_rd_curve.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["config", "bpp", "psnr", "ms_ssim"])
        for i in range(len(coin["config"])):
            wr.writerow([coin["config"][i], f"{coin['bpp'][i]:.4f}",
                         f"{coin['psnr'][i]:.4f}", f"{coin['ms_ssim'][i]:.4f}"])

    # ---- summary: each COIN point next to JPEG interpolated at the same rate
    jpeg = load_jpeg_curve(test_idx)
    lines = [f"COIN on {len(images)} test images ({args.steps} steps, lr {args.lr})", "",
             "JPEG columns: JPEG (payload only) interpolated to the same bpp, same images", "",
             f"{'config':>7} {'bpp':>6} {'COIN PSNR':>10} {'JPEG PSNR':>10} "
             f"{'COIN MS-SSIM':>13} {'JPEG MS-SSIM':>13}"]
    for i, cfg in enumerate(coin["config"]):
        b = coin["bpp"][i]
        # np.interp: read the JPEG curve at exactly COIN's bpp (curve is sorted by bpp)
        jp = np.interp(b, jpeg["bpp_payload"], jpeg["psnr"])
        jm = np.interp(b, jpeg["bpp_payload"], jpeg["ms_ssim"])
        lines.append(f"{cfg:>7} {b:>6.2f} {coin['psnr'][i]:>10.2f} {jp:>10.2f} "
                     f"{coin['ms_ssim'][i]:>13.4f} {jm:>13.4f}")
    text = "\n".join(lines)
    print("\n" + text)
    (out / "summary.txt").write_text(text + "\n")

    # ---- figures
    plot_training_curves(histories, out)
    plot_rd_vs_jpeg(coin, jpeg, "psnr", "PSNR (dB)", "rd_psnr_vs_jpeg.png", out)
    plot_rd_vs_jpeg(coin, jpeg, "ms_ssim", "MS-SSIM", "rd_msssim_vs_jpeg.png", out)
    show = [c for c in args.show_configs if c in recons]
    if show:
        plot_visual_examples(images, labels, recons, show, args.size, out)

    # Total run time: printed and stored next to the results
    msg = f"Total run time: {(time.time() - t_start) / 60:.1f} min"
    with open(out / "summary.txt", "a") as f:
        f.write(f"\n{msg}\n")
    print(f"\n{msg}. Outputs are in {out}")


if __name__ == "__main__":
    main()
