"""Step 6 - Final comparison: every method on the same images, figures + LaTeX tables.

Reads the results of Steps 3-5 (nothing is retrained) and writes to results/step6_final/:

  figures/
    fig_rd_low_rate.png      PSNR and MS-SSIM vs bpp, 0-1.2 bpp (main result)
    fig_rd_zoom.png          same, zoomed to 0-0.3 bpp
    fig_rd_full_range.png    same, 0-5 bpp
    fig_visual_low_rate.png  original | JPEG | COIN | COIN++ for 4 tissue classes
    fig_training.png         COIN++ validation PSNR during meta-training
  tables/                    LaTeX snippets: \\input{...} them in the report
    tab_main.tex             COIN++ vs JPEG (and COIN) at the same rate
    tab_ablation.tex         effect of training length, fitting steps, latent size
    tab_per_class.tex        COIN++ vs JPEG per tissue class at ~0.1 bpp
  summary.txt                headline numbers + crossover rate + total run time

Run from the project root:
    python step6_final_comparison.py

For a named 224px run:
    python step6_final_comparison.py --size 224 --run-name w512_d128_224 --test-steps 10
"""
import argparse
import csv
import re
import time

import matplotlib.pyplot as plt
import numpy as np

from histocomp.coin import coin_bpp
from histocomp.compare import fmt_score, jpeg_at_rate, load_coin_curve, load_jpeg_curve, same_image_ids
from histocomp.data import SHORT_NAMES, eval_subset, first_k_per_class, results_dir, results_root
from histocomp.jpeg import jpeg_roundtrip
from histocomp.metrics import bits_per_pixel, ms_ssim, psnr
from histocomp.plotting import BLUE, INK, METHOD_COLORS, MUTED, apply_style

# The three COIN++ models in the main comparison: (label, run folder, eval folder, colour key)
MAIN_MODELS = [
    ("COIN++ latent 128", "d128_15k_steps", "d128_15k_steps_10", "coinpp"),
    ("COIN++ latent 256", "d256_15k_steps", "d256_15k_steps_10", "coinpp_d256"),
    ("COIN++ latent 512", "d512_15k_steps", "d512_15k_steps_10", "coinpp_d512"),
]
# Ablation rows: (latent, training steps, fitting steps, run folder, eval folder or "" = run folder)
ABLATION = [
    (128, 3000, 3, "d128_3k_steps", ""),
    (128, 15000, 3, "d128_15k_steps", "d128_15k_steps_3"),
    (128, 15000, 10, "d128_15k_steps", "d128_15k_steps_10"),
    (256, 15000, 3, "d256_15k_steps", "d256_15k_steps_3"),
    (256, 15000, 10, "d256_15k_steps", "d256_15k_steps_10"),
    (512, 15000, 3, "d512_15k_steps", "d512_15k_steps_3"),
    (512, 15000, 10, "d512_15k_steps", "d512_15k_steps_10"),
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
    p.add_argument("--run-name", help="Step 5 run folder (omit for the original 64px report)")
    p.add_argument("--test-steps", type=int, default=10, help="latent fitting steps used in Step 5 evaluation")
    args = p.parse_args()
    if args.size != 64 and args.run_name is None:
        p.error("--run-name is required for a non-64px report")
    return args


# ======================================================================= loading
def eval_dir(run_dir, sub):
    """Folder holding one COIN++ evaluation (coinpp_rd_curve.csv etc.).

    Accepts the old name too (test_15k_steps_<n>), so renaming folders is optional.
    """
    candidates = [run_dir / sub] if sub else [run_dir]
    if sub:
        fit = sub.rsplit("_", 1)[-1]                       # "d128_15k_steps_10" -> "10"
        candidates += [run_dir / f"test_15k_steps_{fit}", run_dir / f"test_steps_{fit}"]
    for c in candidates:
        if (c / "coinpp_rd_curve.csv").exists():
            return c
    return candidates[0]  # not found: load_coinpp prints a warning


def find_training_history(run_dir):
    """training_history.csv may sit in the run folder or in one of its subfolders."""
    found = sorted(run_dir.rglob("training_history.csv"))
    return found[0] if found else None


def load_coinpp(folder, size, test_idx):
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
    summary = (folder / "summary.txt").read_text()
    model = re.search(r"COIN\+\+ \(latent (\d+)", summary)
    if model is None:
        raise ValueError(f"Missing latent dimension in {folder / 'summary.txt'}. Rerun Step 5 evaluation.")
    curve["latent_dim"] = int(model[1])
    image_sizes = {int(row.get("image_size", size)) for row in curve["per_image"]}
    patch_sizes = {int(row.get("patch_size", size)) for row in curve["per_image"]}
    if image_sizes != {size} or len(patch_sizes) != 1:
        raise ValueError(f"Inconsistent image or patch sizes in {folder} for the requested {size}px report.")
    patch_size = patch_sizes.pop()
    if patch_size < 1 or size % patch_size:
        raise ValueError(f"Patch size {patch_size} in {folder} must divide {size}px.")
    curve["patch_size"] = patch_size
    for depth in curve["bits"]:
        selected = [row for row in curve["per_image"] if int(row["bits"]) == depth]
        if not same_image_ids(selected, test_idx):
            raise ValueError(f"Image IDs in {folder} differ from the report subset at {depth} bits.")
        fixed_rate = curve["latent_dim"] * depth / patch_size**2
        if not np.allclose([float(row["bpp_fixed_length"]) for row in selected], fixed_rate,
                           atol=0, rtol=1e-5):
            raise ValueError(f"COIN++ rates in {folder} do not match {size}px images.")
    m = re.search(r"Unquantised latents:.*PSNR ([\d.]+) dB", summary)
    curve["float_psnr"] = float(m.group(1)) if m else float("nan")
    curve["folder"] = folder
    print(f"  loaded {folder.relative_to(results_root(size))}")
    return curve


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
        for label, curve, color in models:
            if curve["bpp"].min() >= xmax:
                continue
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
    fig.tight_layout(rect=(0, 0.1, 1, 1))  # leave room at the bottom for the legend
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_training(path, models):
    """Validation PSNR during meta-training for the selected models."""
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for label, run_dir, color in models:
        hist = find_training_history(run_dir)
        if hist is None:
            print(f"  ! no training_history.csv under {run_dir} - not plotted")
            continue
        with open(hist) as f:
            pts = [(int(r["step"]), float(r["val_psnr"])) for r in csv.DictReader(f)
                   if r["val_psnr"] not in ("", "None")]
        if pts:
            ax.plot(*zip(*pts), "-o", color=color, lw=2, ms=3, label=label)
    ax.set_xlabel("meta-training step")
    ax.set_ylabel("validation PSNR (dB)")
    ax.set_title("COIN++ meta-training")
    if ax.lines:
        ax.legend(fontsize=9, loc="lower right")
        fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_visual(images, labels, test_idx, main, coin, size, path):
    """Rows = tissue classes; columns = original, JPEG, COIN, COIN++ (each with its own rate)."""
    rec_pp = np.load(main["folder"] / "recons.npz")
    pp_idx = list(rec_pp["test_index"])
    coin_file = results_root(size) / "step4_coin" / f"recons_{COIN_SHOWN}.npz"
    rec_coin = None
    if coin is not None and COIN_SHOWN in coin["config"] and coin_file.is_file():
        rec_coin = np.load(coin_file)
        if rec_coin["recons"].shape[1:] != (size, size, 3) or not set(test_idx).issubset(rec_coin["test_index"]):
            raise ValueError(f"COIN reconstructions in {coin_file} differ from the report's resolution or image IDs.")
    if rec_pp[f"bits{MAIN_BITS}"].shape[1:] != (size, size, 3) or not set(test_idx).issubset(pp_idx):
        raise ValueError(f"COIN++ reconstructions in {main['folder']} differ from the report's resolution or image IDs.")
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
        panels.append((jrec, f"JPEG q={q}: {bits_per_pixel(n_pay, size, size):.3f} bpp\n"
                             f"{psnr(img, jrec)[0]:.1f} dB"))
        if rec_coin is not None:
            c = rec_coin["recons"][list(rec_coin["test_index"]).index(tid)]
            layers, width = map(int, COIN_SHOWN.split("x"))
            coin_rate = coin_bpp(layers, width, size, size)
            panels.append((c, f"COIN {COIN_SHOWN}: {coin_rate:.3f} bpp\n{psnr(img, c)[0]:.1f} dB"))
        panels.append((pp, f"COIN++ {MAIN_BITS} bit: {rate:.3f} bpp\n{psnr(img, pp)[0]:.1f} dB"))

        for j, (im, title) in enumerate(panels):
            axes[r, j].imshow(im, interpolation="nearest")
            axes[r, j].set_title(title, fontsize=9)
            axes[r, j].axis("off")
    fig.suptitle("Reconstructions with the nearest available JPEG scan rate",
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
    if not np.isfinite(x):
        return "--"
    s = f"{x:+.2f}"
    return rf"\textbf{{{s}}}" if x > 0 else s


# ======================================================================= main
def main():
    t_start = time.time()
    args = parse_args()
    apply_style()
    out = results_dir("step6_final", args.size)
    coinpp_root = results_root(args.size) / "step5_coinpp"
    (out / "figures").mkdir(exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)

    # Same 180 test images as Steps 4 and 5
    all_imgs, all_labels, all_idx = eval_subset(args.size, args.per_class)
    sel = first_k_per_class(all_labels, args.images_per_class)
    images, labels, test_idx = all_imgs[sel], all_labels[sel], all_idx[sel]

    jpeg = load_jpeg_curve(test_idx, args.size)
    coin = load_coin_curve(test_idx, args.size)
    entries = MAIN_MODELS
    if args.run_name is not None:
        entries = [(None, args.run_name, f"{args.run_name}_{args.test_steps}", "coinpp")]
    models = []
    training_models = []
    for label, run, sub, key in entries:
        run_dir = coinpp_root / run
        c = load_coinpp(eval_dir(run_dir, sub), args.size, test_idx)
        if c is not None:
            label = label or f"COIN++ latent {c['latent_dim']}"
            if c["patch_size"] != args.size:
                label += f" ({c['patch_size']}px patches)"
            models.append((label, c, METHOD_COLORS[key]))
            training_models.append((label, run_dir, METHOD_COLORS[key]))
    if not models:
        raise SystemExit(f"No matching COIN++ evaluation under {coinpp_root}. Check the Step 5 run name and fitting steps.")
    main_curve = models[0][1]

    # ---- figures
    print("Figures...")
    plot_rd(jpeg, coin, models, 1.2, out / "figures" / "fig_rd_low_rate.png",
            f"All methods on the same {len(images)} test images (low-rate region)")
    plot_rd(jpeg, coin, models, 0.3, out / "figures" / "fig_rd_zoom.png",
            "Zoom on the lowest tested rates")
    plot_rd(jpeg, coin, models, 5.0, out / "figures" / "fig_rd_full_range.png",
            f"All methods on the same {len(images)} test images (full range)")
    plot_training(out / "figures" / "fig_training.png", training_models)
    plot_visual(images, labels, test_idx, main_curve, coin, args.size,
                out / "figures" / "fig_visual_low_rate.png")

    # ---- Table 1: every COIN++ point vs JPEG (and COIN where in range) at the same rate
    print("Tables...")
    rows = []
    for _, c, _ in models:
        for k in range(len(c["bits"])):
            b = c["bpp"][k]
            jp, jm = jpeg_at_rate(jpeg, b, "psnr"), jpeg_at_rate(jpeg, b, "ms_ssim")
            in_coin = coin is not None and coin["bpp"][0] <= b <= coin["bpp"][-1]
            cp = f"{np.interp(b, coin['bpp'], coin['psnr']):.2f}" if in_coin else "--"
            rows.append([str(c["latent_dim"]), str(c["bits"][k]), f"{b:.3f}",
                         f"{c['psnr'][k]:.2f}", fmt_score(jp), fmt_diff(c["psnr"][k] - jp), cp,
                         f"{c['ms_ssim'][k]:.3f}", fmt_score(jm, 3)])
    write_table(out / "tables" / "tab_main.tex",
                ["Latent per patch", "Bits", "bpp", "COIN++", "JPEG", r"$\Delta$", "COIN",
                 "COIN++", "JPEG"], rows,
                "COIN++ compared with JPEG (payload only) and COIN at the same rate on the "
                f"{len(images)} test images. Columns 4--7: PSNR (dB); last two: MS-SSIM. "
                r"$\Delta$ = COIN++ minus JPEG (bold: COIN++ better). "
                "-- = outside the tested rate range or unavailable.",
                "tab:main", "rrrrrrrrr")

    # ---- Table 2: ablation
    rows = []
    for latent, steps, fit, run, sub in ABLATION if args.run_name is None else []:
        c = load_coinpp(eval_dir(coinpp_root / run, sub), args.size, test_idx)
        if c is None:
            continue
        k = list(c["bits"]).index(MAIN_BITS)
        rows.append([str(latent), f"{steps // 1000}k", str(fit), f"{c['float_psnr']:.2f}",
                     f"{c['bpp'][k]:.3f}", f"{c['psnr'][k]:.2f}", f"{c['ms_ssim'][k]:.3f}"])
    if rows:
        write_table(out / "tables" / "tab_ablation.tex",
                    ["Latent", "Train steps", "Fit steps", "PSNR (float)",
                     f"bpp ({MAIN_BITS} bit)", f"PSNR ({MAIN_BITS} bit)", f"MS-SSIM ({MAIN_BITS} bit)"],
                    rows,
                    "COIN++ ablation. PSNR (float) uses unquantised latents. Remaining columns at "
                    f"{MAIN_BITS}-bit quantisation with estimated entropy-coded rates.",
                    "tab:ablation", "rrrrrrr")

    # ---- Table 3: per class, main model at MAIN_BITS vs JPEG of the same class
    rows, wins, compared = [], 0, 0
    for cname in SHORT_NAMES:
        pp = [r for r in main_curve["per_image"]
              if int(r["bits"]) == MAIN_BITS and r["class"] == cname]
        ids = set(r["test_index"] for r in pp)
        jc = load_jpeg_curve(ids, args.size)
        b = np.mean([float(r["bpp"]) for r in pp])
        p_pp = np.mean([float(r["psnr"]) for r in pp])
        m_pp = np.mean([float(r["ms_ssim"]) for r in pp])
        p_j, m_j = jpeg_at_rate(jc, b, "psnr"), jpeg_at_rate(jc, b, "ms_ssim")
        if np.isfinite(p_j):
            compared += 1
            wins += p_pp > p_j
        rows.append([cname, f"{b:.3f}", f"{p_pp:.2f}", fmt_score(p_j),
                     fmt_diff(p_pp - p_j), f"{m_pp:.3f}", fmt_score(m_j, 3)])
    write_table(out / "tables" / "tab_per_class.tex",
                ["Class", "bpp", "COIN++", "JPEG", r"$\Delta$", "COIN++", "JPEG"], rows,
                f"Per-class comparison at {MAIN_BITS}-bit COIN++ (latent {main_curve['latent_dim']}). Columns 3--5: "
                "PSNR (dB); last two: MS-SSIM. JPEG interpolated to the same rate within each "
                "class. -- = outside the tested JPEG rate range.",
                "tab:per_class", "lrrrrrr")

    # ---- headline numbers
    c = main_curve
    diffs = c["psnr"] - jpeg_at_rate(jpeg, c["bpp"], "psnr")
    matched = np.flatnonzero(np.isfinite(diffs))
    headline = "COIN++ and JPEG have no matched points in the tested rate range."
    if matched.size:
        best = matched[np.argmax(diffs[matched])]
        headline = (f"Best matched COIN++ PSNR difference vs JPEG: {diffs[best]:+.2f} dB "
                    f"at {c['bpp'][best]:.3f} bpp ({c['bits'][best]} bits, latent {c['latent_dim']})")
    # Crossover: first rate where JPEG catches up with COIN++ (linear between the two points)
    cross = "none observed"
    order = np.argsort(c["bpp"])
    for left, right in zip(order[:-1], order[1:]):
        if np.isfinite(diffs[[left, right]]).all() and diffs[left] > 0 >= diffs[right]:
            x0, x1 = c["bpp"][[left, right]]
            cross = f"{x0 + (x1 - x0) * diffs[left] / (diffs[left] - diffs[right]):.3f} bpp"
            break
    lines = [f"Final comparison on {len(images)} {args.size}px test images", "",
             f"COIN++ patch size: {c['patch_size']}×{c['patch_size']} pixels",
             headline,
             f"JPEG PSNR crossover in the matched range: {cross}",
             f"Per class at {MAIN_BITS} bits: COIN++ better PSNR in {wins} of {compared} comparable classes", "",
             "Outputs: figures/ and tables/ (use \\input{tables/...} in LaTeX)",
             f"Total run time: {(time.time() - t_start) / 60:.1f} min"]
    text = "\n".join(lines)
    print("\n" + text)
    (out / "summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
