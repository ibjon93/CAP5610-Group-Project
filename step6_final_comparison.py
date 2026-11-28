"""Step 6 - Final comparison: every method on the same images, figures + LaTeX tables.

Reads the results of Steps 3-5 (nothing is retrained) and writes to results/step6_final/:

  figures/
    fig_rd_low_rate.png      PSNR and MS-SSIM vs bpp, 0-1.2 bpp (main result)
    fig_rd_zoom.png          same, zoomed to 0-0.3 bpp (where COIN++ wins)
    fig_rd_full_range.png    same, 0-5 bpp
    fig_visual_low_rate.png  original | JPEG | COIN | COIN++ for 4 tissue classes
    fig_training.png         COIN++ validation PSNR during meta-training
  tables/                    LaTeX snippets: \\input{...} them in the report
    tab_main.tex             COIN++ vs JPEG (and COIN) at the same rate
    tab_ablation.tex         effect of training length, fitting steps, latent size and width
    tab_per_class.tex        COIN++ vs JPEG per tissue class at ~0.1 bpp
  summary.txt                headline numbers + crossover rate + total run time

Run from the project root:
    python step6_final_comparison.py

Edit MAIN_MODELS / ABLATION below if your folder names differ.
"""
import argparse
import csv
import re
import time
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from histocomp.compare import load_coin_curve, load_jpeg_curve
from histocomp.data import (RESULTS_DIR, SHORT_NAMES, eval_subset, first_k_per_class,
                            results_dir)
from histocomp.jpeg import jpeg_roundtrip
from histocomp.metrics import bits_per_pixel, ms_ssim, psnr
from histocomp.plotting import BLUE, INK, METHOD_COLORS, MUTED, apply_style

COINPP_DIR = RESULTS_DIR / "step5_coinpp"

# Main comparison: (base width, latent size, run folder, eval folder, colour key)
MAIN_MODELS = [
    (128, 128, "w128_d128_15k_steps", "w128_d128_15k_steps_10", "coinpp"),
    (256, 128, "w256_d128_15k_steps", "w256_d128_15k_steps_10", "coinpp_w256"),
    (128, 256, "w128_d256_15k_steps", "w128_d256_15k_steps_10", "coinpp_d256"),
    (128, 512, "w128_d512_15k_steps", "w128_d512_15k_steps_10", "coinpp_d512"),
]
# Ablation rows: (width, latent, training steps, fitting steps, run folder, eval folder)
ABLATION = [
    (128, 128, 3000, 3, "w128_d128_3k_steps", ""),
    (128, 128, 15000, 3, "w128_d128_15k_steps", "w128_d128_15k_steps_3"),
    (128, 128, 15000, 10, "w128_d128_15k_steps", "w128_d128_15k_steps_10"),
    (256, 128, 15000, 10, "w256_d128_15k_steps", "w256_d128_15k_steps_10"),
    (128, 256, 15000, 3, "w128_d256_15k_steps", "w128_d256_15k_steps_3"),
    (128, 256, 15000, 10, "w128_d256_15k_steps", "w128_d256_15k_steps_10"),
    (128, 512, 15000, 3, "w128_d512_15k_steps", "w128_d512_15k_steps_3"),
    (128, 512, 15000, 10, "w128_d512_15k_steps", "w128_d512_15k_steps_10"),
]
MAIN_BITS = 4          # bit-width used for the per-class table and the visual figure
SHOW_CLASSES = ("ADI", "LYM", "NORM", "TUM")
COIN_SHOWN = "2x6"     # smallest COIN network (lowest rate COIN can reach)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--per-class", type=int, default=50)
    p.add_argument("--images-per-class", type=int, default=20)
    return p.parse_args()


# ======================================================================= loading
def eval_dir(run, sub):
    """Folder holding one COIN++ evaluation (coinpp_rd_curve.csv etc.).

    Accepts the old name too (test_15k_steps_<n>), so renaming folders is optional.
    """
    run_dir = COINPP_DIR / run
    candidates = [run_dir / sub] if sub else [run_dir]
    if sub:
        fit = sub.rsplit("_", 1)[-1]                       # "w128_d128_15k_steps_10" -> "10"
        candidates += [run_dir / f"test_15k_steps_{fit}", run_dir / f"test_steps_{fit}"]
    for c in candidates:
        if (c / "coinpp_rd_curve.csv").exists():
            return c
    return candidates[0]  # not found: load_coinpp prints a warning


def find_training_history(run):
    """training_history.csv may sit in the run folder or in one of its subfolders."""
    found = sorted((COINPP_DIR / run).rglob("training_history.csv"))
    return found[0] if found else None


def load_coinpp(folder):
    """RD curve + per-image rows + the unquantised PSNR of one COIN++ evaluation."""
    curve_path = folder / "coinpp_rd_curve.csv"
    if not curve_path.exists():
        print(f"  ! missing {curve_path} - skipped")
        return None
    with open(curve_path) as f:
        rows = list(csv.DictReader(f))
    curve = {k: np.array([float(r[k]) for r in rows]) for k in ("bpp", "psnr", "ms_ssim")}
    curve["bits"] = np.array([int(r["bits"]) for r in rows])
    with open(folder / "coinpp_per_image.csv") as f:
        curve["per_image"] = list(csv.DictReader(f))
    # "Unquantised latents: 1.00 bpp, PSNR 22.28 dB" -> 22.28
    m = re.search(r"Unquantised latents:.*PSNR ([\d.]+) dB", (folder / "summary.txt").read_text())
    curve["float_psnr"] = float(m.group(1)) if m else float("nan")
    curve["folder"] = folder
    print(f"  loaded {folder.relative_to(RESULTS_DIR)}")
    return curve


def interp_jpeg(jpeg, bpp, metric):
    """JPEG quality at exactly `bpp` (payload), read off its RD curve."""
    order = np.argsort(jpeg["bpp_payload"])
    return np.interp(bpp, jpeg["bpp_payload"][order], jpeg[metric][order])


# ======================================================================= figures
def plot_rd(jpeg, coin, models, xmax, path, title, ylims=None):
    """Two panels (PSNR, MS-SSIM) with every method; one colour per method everywhere."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, (metric, ylabel) in zip(axes, [("psnr", "PSNR (dB)"), ("ms_ssim", "MS-SSIM")]):
        ax.plot(jpeg["bpp_payload"], jpeg[metric], "-o", color=METHOD_COLORS["jpeg_payload"],
                lw=2, ms=3, label="JPEG, payload only")
        # Only draw series that have points inside the visible range (keeps the legend honest)
        if jpeg["bpp_file"].min() < xmax:
            ax.plot(jpeg["bpp_file"], jpeg[metric], "-o", color=METHOD_COLORS["jpeg_file"],
                    lw=2, ms=3, label="JPEG, full file")
        if coin is not None and coin["bpp"].min() < xmax:
            ax.plot(coin["bpp"], coin[metric], "-s", color=METHOD_COLORS["coin"], lw=2, ms=5,
                    label="COIN (one network per image)")
        for (width, latent), (curve, color) in models.items():
            if curve["bpp"].min() >= xmax:
                continue
            label = f"COIN++ width {width}, latent {latent}"
            ax.plot(curve["bpp"], curve[metric], "-D", color=color, lw=2, ms=5, label=label)
        ax.set_xlim(0, xmax)
        if ylims:                      # optional zoom: {"psnr": (lo, hi), "ms_ssim": (lo, hi)}
            ax.set_ylim(*ylims[metric])
        ax.set_xlabel("rate (bits per pixel)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, x=0.02, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.16, 1, 1))  # leave room at the bottom for the legend
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_training(path):
    """Validation PSNR during meta-training for each base width and latent size."""
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for width, latent, run, _, key in MAIN_MODELS:
        hist = find_training_history(run)
        if hist is None:
            print(f"  ! no training_history.csv under {run} - not plotted")
            continue
        with open(hist) as f:
            pts = [(int(r["step"]), float(r["val_psnr"])) for r in csv.DictReader(f)
                   if r["val_psnr"] not in ("", "None")]
        ax.plot(*zip(*pts), "-o", color=METHOD_COLORS[key], lw=2, ms=3,
                label=f"COIN++ width {width}, latent {latent}")
    ax.set_xlabel("meta-training step")
    ax.set_ylabel("validation PSNR after 3 fitting steps (dB)")
    ax.set_title("COIN++ meta-training")
    ax.legend(fontsize=9, loc="lower right")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_visual(images, labels, test_idx, main, size, path):
    """Rows = tissue classes; columns = original, JPEG, COIN, COIN++ (each with its own rate)."""
    rec_pp = np.load(main["folder"] / "recons.npz")
    pp_idx = list(rec_pp["test_index"])
    coin_file = RESULTS_DIR / "step4_coin" / f"recons_{COIN_SHOWN}.npz"
    rec_coin = np.load(coin_file) if coin_file.exists() else None
    pp_rate = {(int(r["test_index"]), int(r["bits"])): float(r["bpp"]) for r in main["per_image"]}

    cols = 3 + (rec_coin is not None)
    fig, axes = plt.subplots(len(SHOW_CLASSES), cols, figsize=(2.3 * cols, 2.45 * len(SHOW_CLASSES)))
    for r, cname in enumerate(SHOW_CLASSES):
        i = np.flatnonzero(labels == SHORT_NAMES.index(cname))[0]
        img, tid = images[i], int(test_idx[i])
        panels = [(img, f"{cname}: original\n24 bpp")]

        # COIN++ (main model, MAIN_BITS) and its exact per-image rate
        pp = rec_pp[f"bits{MAIN_BITS}"][pp_idx.index(tid)]
        rate = pp_rate[(tid, MAIN_BITS)]
        # JPEG quality whose payload is closest to that rate
        q = min(range(1, 96), key=lambda qq: abs(
            bits_per_pixel(jpeg_roundtrip(img, qq)[2], size, size) - rate))
        jrec, _, n_pay = jpeg_roundtrip(img, q)
        panels.append((jrec, f"JPEG q={q}: {bits_per_pixel(n_pay, size, size):.2f} bpp\n"
                             f"{psnr(img, jrec)[0]:.1f} dB"))
        if rec_coin is not None:
            c = rec_coin["recons"][list(rec_coin["test_index"]).index(tid)]
            panels.append((c, f"COIN {COIN_SHOWN}: 0.32 bpp\n{psnr(img, c)[0]:.1f} dB"))
        panels.append((pp, f"COIN++ {MAIN_BITS} bit: {rate:.2f} bpp\n{psnr(img, pp)[0]:.1f} dB"))

        for j, (im, title) in enumerate(panels):
            axes[r, j].imshow(im, interpolation="nearest")
            axes[r, j].set_title(title, fontsize=9)
            axes[r, j].axis("off")
    fig.suptitle("Reconstructions at the lowest rates (JPEG matched to the COIN++ rate)",
                 color=INK, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ======================================================================= LaTeX tables
def write_table(path, header, rows, caption, label, align):
    """Small booktabs table, ready for \\input{} in Overleaf."""
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}",
              rf"\label{{{label}}}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n")


def fmt_diff(x):
    """Signed difference, bold when COIN++ wins."""
    s = f"{x:+.2f}"
    return rf"\textbf{{{s}}}" if x > 0 else s


# ======================================================================= main
def main():
    t_start = time.time()
    args = parse_args()
    apply_style()
    out = results_dir("step6_final")
    (out / "figures").mkdir(exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)

    # Same 180 test images as Steps 4 and 5
    all_imgs, all_labels, all_idx = eval_subset(args.size, args.per_class)
    sel = first_k_per_class(all_labels, args.images_per_class)
    images, labels, test_idx = all_imgs[sel], all_labels[sel], all_idx[sel]

    jpeg = load_jpeg_curve(test_idx)
    coin = load_coin_curve(test_idx)
    models = {}
    for width, latent, run, sub, key in MAIN_MODELS:
        c = load_coinpp(eval_dir(run, sub))
        if c is not None:
            models[width, latent] = (c, METHOD_COLORS[key])
    if not models:
        raise SystemExit("No COIN++ results found - check MAIN_MODELS folder names.")
    main_width, main_latent = next(iter(models))
    main_curve = models[main_width, main_latent][0]
    main_label = f"width {main_width}, latent {main_latent}"

    # ---- figures
    print("Figures...")
    plot_rd(jpeg, coin, models, 1.2, out / "figures" / "fig_rd_low_rate.png",
            f"All methods on the same {len(images)} test images (low-rate region)")
    # Zoom on the region where COIN++ beats JPEG (small MS-SSIM gap is visible here)
    plot_rd(jpeg, coin, models, 0.3, out / "figures" / "fig_rd_zoom.png",
            "Zoom on the lowest rates, where COIN++ beats JPEG",
            ylims={"psnr": (18.5, 24.0), "ms_ssim": (0.60, 0.82)})
    plot_rd(jpeg, coin, models, 5.0, out / "figures" / "fig_rd_full_range.png",
            f"All methods on the same {len(images)} test images (full range)")
    plot_training(out / "figures" / "fig_training.png")
    plot_visual(images, labels, test_idx, main_curve, args.size,
                out / "figures" / "fig_visual_low_rate.png")

    # ---- Table 1: every COIN++ point vs JPEG (and COIN where in range) at the same rate
    print("Tables...")
    rows = []
    for (width, latent), (c, _) in models.items():
        for k in range(len(c["bits"])):
            b = c["bpp"][k]
            jp, jm = interp_jpeg(jpeg, b, "psnr"), interp_jpeg(jpeg, b, "ms_ssim")
            in_coin = coin is not None and coin["bpp"][0] <= b <= coin["bpp"][-1]
            cp = f"{np.interp(b, coin['bpp'], coin['psnr']):.2f}" if in_coin else "--"
            rows.append([str(width), str(latent), str(c["bits"][k]), f"{b:.3f}",
                         f"{c['psnr'][k]:.2f}", f"{jp:.2f}", fmt_diff(c["psnr"][k] - jp), cp,
                         f"{c['ms_ssim'][k]:.3f}", f"{jm:.3f}"])
    write_table(out / "tables" / "tab_main.tex",
                ["Width", "Latent", "Bits", "bpp", "COIN++", "JPEG", r"$\Delta$", "COIN",
                 "COIN++", "JPEG"], rows,
                "COIN++ compared with JPEG (payload only) and COIN at the same rate on the "
                f"{len(images)} test images. Columns 5--8: PSNR (dB); last two: MS-SSIM. "
                "Below the JPEG rate range, the lowest measured JPEG setting is shown. "
                r"$\Delta$ = COIN++ minus JPEG (bold: COIN++ better). "
                "-- = outside the rate range COIN can reach.",
                "tab:main", "rrrrrrrrrr")

    # ---- Table 2: ablation
    rows = []
    for width, latent, steps, fit, run, sub in ABLATION:
        c = load_coinpp(eval_dir(run, sub))
        if c is None:
            continue
        k = list(c["bits"]).index(MAIN_BITS)
        rows.append([str(width), str(latent), f"{steps // 1000}k", str(fit), f"{c['float_psnr']:.2f}",
                     f"{c['bpp'][k]:.3f}", f"{c['psnr'][k]:.2f}", f"{c['ms_ssim'][k]:.3f}"])
    write_table(out / "tables" / "tab_ablation.tex",
                ["Width", "Latent", "Train steps", "Fit steps", "PSNR (float)",
                 f"bpp ({MAIN_BITS} bit)", f"PSNR ({MAIN_BITS} bit)", f"MS-SSIM ({MAIN_BITS} bit)"],
                rows,
                "COIN++ ablation. PSNR (float): latents stored unquantised, i.e. the quality "
                "ceiling of each model. Remaining columns at "
                f"{MAIN_BITS}-bit quantisation with entropy coding.",
                "tab:ablation", "rrrrrrrr")

    # ---- Table 3: per class, main model at MAIN_BITS vs JPEG of the same class
    jpeg_rows = list(csv.DictReader(open(RESULTS_DIR / "step3_jpeg" / "jpeg_per_image.csv")))
    rows, wins = [], 0
    for c_id, cname in enumerate(SHORT_NAMES):
        pp = [r for r in main_curve["per_image"]
              if int(r["bits"]) == MAIN_BITS and r["class"] == cname]
        ids = set(r["test_index"] for r in pp)
        by_q = defaultdict(list)
        for r in jpeg_rows:
            if r["test_index"] in ids:
                by_q[int(r["quality"])].append(r)
        jc = {k: np.array([np.mean([float(r[k]) for r in by_q[q]]) for q in sorted(by_q)])
              for k in ("bpp_payload", "psnr", "ms_ssim")}
        b = np.mean([float(r["bpp"]) for r in pp])
        p_pp = np.mean([float(r["psnr"]) for r in pp])
        m_pp = np.mean([float(r["ms_ssim"]) for r in pp])
        p_j, m_j = interp_jpeg(jc, b, "psnr"), interp_jpeg(jc, b, "ms_ssim")
        # JPEG cannot go below its quality-1 rate: then we compare with that (larger) file
        dag = r"$^\dagger$" if b < jc["bpp_payload"].min() else ""
        wins += p_pp > p_j
        rows.append([cname, f"{b:.3f}", f"{p_pp:.2f}", f"{p_j:.2f}{dag}",
                     fmt_diff(p_pp - p_j), f"{m_pp:.3f}", f"{m_j:.3f}{dag}"])
    write_table(out / "tables" / "tab_per_class.tex",
                ["Class", "bpp", "COIN++", "JPEG", r"$\Delta$", "COIN++", "JPEG"], rows,
                f"Per-class comparison at {MAIN_BITS}-bit COIN++ ({main_label}). Columns 3--5: "
                "PSNR (dB); last two: MS-SSIM. JPEG interpolated to the same rate within each "
                r"class. $^\dagger$JPEG cannot reach this rate; its lowest-rate (quality 1) "
                "result is shown, which uses more bits.",
                "tab:per_class", "lrrrrrr")

    # ---- headline numbers
    c = main_curve
    diffs = [c["psnr"][k] - interp_jpeg(jpeg, c["bpp"][k], "psnr") for k in range(len(c["bits"]))]
    best = int(np.argmax(diffs))
    # Crossover: first rate where JPEG catches up with COIN++ (linear between the two points)
    cross = "not reached"
    for k in range(1, len(diffs)):
        if diffs[k - 1] > 0 >= diffs[k]:
            x0, x1 = c["bpp"][k - 1], c["bpp"][k]
            cross = f"{x0 + (x1 - x0) * diffs[k - 1] / (diffs[k - 1] - diffs[k]):.3f} bpp"
    lines = [f"Final comparison on {len(images)} test images", "",
             f"Largest gain over JPEG for the reference COIN++ model: {diffs[best]:+.2f} dB at {c['bpp'][best]:.3f} bpp "
             f"({c['bits'][best]} bits, {main_label})",
             f"COIN++ ({main_label}) stops beating JPEG at about: {cross}",
             f"Per class at {MAIN_BITS} bits: COIN++ better PSNR in {wins} of 9 classes"]
    if (128, 128) in models and (256, 128) in models:
        lines.extend(["", "Base width comparison (latent 128, 15000 training steps, 10 fitting steps)"])
        for width in (128, 256):
            curve = models[width, 128][0]
            k = list(curve["bits"]).index(MAIN_BITS)
            lines.append(f"Width {width}: unquantised PSNR {curve['float_psnr']:.2f} dB; "
                         f"{MAIN_BITS}-bit PSNR {curve['psnr'][k]:.2f} dB, "
                         f"MS-SSIM {curve['ms_ssim'][k]:.4f}, {curve['bpp'][k]:.4f} bpp")
    lines.extend(["", "Outputs: figures/ and tables/ (use \\input{tables/...} in LaTeX)",
                  f"Total run time: {(time.time() - t_start) / 60:.1f} min"])
    text = "\n".join(lines)
    print("\n" + text)
    (out / "summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
