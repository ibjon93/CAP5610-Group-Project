"""Step 5 - COIN++: shared meta-learned network + short per-image latent codes.

Two phases (run both by default):
  train : meta-learn the shared base network on PathMNIST training images (slow, once)
  eval  : compress the same 180 test images as Step 4:
            fit latent (3 steps) -> quantise at several bit-widths -> entropy-code
          and compare with JPEG and COIN at the same rate.

Each bit-width gives one point on the COIN++ rate-distortion curve.
A different --latent-dim gives a different model and a whole new curve.

Folder layout (matches the naming used in the project):
    results/step5_coinpp/<run name>/                e.g. w128_d256_15k_steps/
        checkpoint.pt                               trained model (git-ignored)
        training_history.csv / training_curve.png
        <run name>_<n>/                             one evaluation, e.g. w128_d256_15k_steps_10/
                                                    (<n> = latent fitting steps at test time)
The default run name is w<width>_d<latent>_<k>k_steps (e.g. w128_d128_15k_steps); --run-name overrides it.

Files in each evaluation folder:
    coinpp_per_image.csv        one row per (image, bit-width)
    coinpp_rd_curve.csv         mean over images per bit-width
    summary.txt                 COIN++ vs JPEG vs COIN at the same rate + total run time
    rd_psnr_all.png / rd_msssim_all.png    COIN++ vs JPEG vs COIN
    visual_examples.png         COIN++ vs JPEG at matched rate

Run from the project root (Steps 3 and 4 first):
    python step5_coinpp.py --quick --device cpu        # ~2-5 min smoke test
    python step5_coinpp.py --device cpu                # real run (prints an ETA)
    python step5_coinpp.py --device cpu --resume       # continue an interrupted run
    python step5_coinpp.py --device cpu --phase eval --run-name w128_d256_15k_steps --test-steps 10
                                       # re-evaluate an existing model with 10 fitting steps
"""
import argparse
import csv
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from histocomp.coin import get_device
from histocomp.coinpp import LatentQuantizer, ModulatedSiren, decode, fit_latents, meta_train
from histocomp.compare import load_coin_curve, load_jpeg_curve
from histocomp.data import (SHORT_NAMES, eval_subset, first_k_per_class, load_split,
                            results_dir)
from histocomp.jpeg import jpeg_roundtrip
from histocomp.metrics import bits_per_pixel, ms_ssim, psnr
from histocomp.plotting import BLUE, INK, METHOD_COLORS, MUTED, apply_style


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=["all", "train", "eval"], default="all")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--size", type=int, default=64)
    # --- evaluation images (must match Steps 3-4)
    p.add_argument("--per-class", type=int, default=50, help="Step 3 subset size per class")
    p.add_argument("--images-per-class", type=int, default=20, help="as in Step 4")
    # --- model
    p.add_argument("--latent-dim", type=int, default=128, help="numbers stored per image")
    p.add_argument("--width", type=int, default=128, help="base network width")
    p.add_argument("--depth", type=int, default=4, help="base network hidden layers")
    # --- meta-training
    p.add_argument("--steps", type=int, default=3000, help="outer (meta) training steps")
    p.add_argument("--batch", type=int, default=16, help="images per meta-training step")
    p.add_argument("--inner-steps", type=int, default=3, help="gradient steps on the latent")
    p.add_argument("--outer-lr", type=float, default=1e-4, help="Adam lr for shared weights")
    p.add_argument("--first-order", action="store_true",
                   help="cheaper approximation: don't backprop through the inner gradients")
    p.add_argument("--resume", action="store_true", help="continue from checkpoint.pt")
    p.add_argument("--clip-grad", type=float, default=0.0,
                   help="gradient-norm clipping during meta-training (0 = off; try 1.0)")
    p.add_argument("--use-best", action="store_true",
                   help="evaluate checkpoint_best.pt (highest validation PSNR) instead of "
                        "the final checkpoint; results go to <run>_<n>_best/")
    p.add_argument("--run-name", default=None,
                   help="folder under results/step5_coinpp/ (default w<width>_d<latent>_<k>k_steps)")
    # --- quantisation / evaluation
    p.add_argument("--bits", type=int, nargs="+", default=[3, 4, 5, 6, 8])
    p.add_argument("--calib", type=int, default=1000,
                   help="validation images used to measure latent statistics for coding")
    p.add_argument("--show-bits", type=int, nargs=2, default=[4, 6])
    p.add_argument("--test-steps", type=int, default=None,
                   help="latent fitting steps at compression time (default: same as training).\n"
                        "Results go to a subfolder test_steps_<n>/ so nothing is overwritten.")
    p.add_argument("--quick", action="store_true", help="tiny smoke test")
    args = p.parse_args()
    args.log_every, args.val_every = 100, 500
    if args.quick:
        args.steps, args.batch, args.calib, args.images_per_class = 200, 8, 200, 2
        args.log_every, args.val_every = 20, 100
    return args


# ======================================================================= training phase
def run_training(args, out, device):
    ckpt_path = out / "checkpoint.pt"
    model = ModulatedSiren(args.width, args.depth, args.latent_dim).to(device)
    n_shared = sum(p.numel() for p in model.parameters())
    print(f"Shared network: {n_shared:,} parameters (stored once, never sent per image)")
    print(f"Per image: {args.latent_dim} latent numbers\n")

    start_step, history, opt_state = 0, [], None
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        start_step, history, opt_state = ck["step"], ck["history"], ck["opt"]
        print(f"Resuming from step {start_step}")

    def save_checkpoint(step, opt_state_now, hist, is_best=False):
        # Called every --val-every steps so a crash or Ctrl-C loses little work
        state = {"model": model.state_dict(), "opt": opt_state_now, "step": step,
                 "history": hist, "config": vars(args)}
        torch.save(state, ckpt_path)
        if is_best:
            # Separate copy of the model with the best validation PSNR so far
            torch.save(state, out / "checkpoint_best.pt")

    print("Loading training images...")
    train_imgs, _ = load_split("train", args.size)
    val_imgs, _ = load_split("val", args.size)
    monitor = val_imgs[:64]  # fixed small validation set, printed during training

    print(f"Meta-training for {args.steps} steps (batch {args.batch}, "
          f"{args.inner_steps} inner steps, {'first' if args.first_order else 'second'}-order)")
    history = meta_train(model, train_imgs, monitor, args.steps, args.batch, args.inner_steps,
                         args.outer_lr, device, first_order=args.first_order,
                         log_every=args.log_every, val_every=args.val_every,
                         checkpoint_fn=save_checkpoint, start_step=start_step,
                         history=history, opt_state=opt_state, clip_grad=args.clip_grad)

    # Training history -> CSV + figure
    with open(out / "training_history.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["step", "train_psnr", "val_psnr"])
        wr.writerows(history)
    plot_training(history, args.inner_steps, out)


def plot_training(history, inner_steps, out):
    steps = [h[0] for h in history]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(steps, [h[1] for h in history], color=BLUE, lw=2, label="training batches")
    val = [(h[0], h[2]) for h in history if h[2] is not None]
    if val:
        ax.plot(*zip(*val), "-o", color=METHOD_COLORS["jpeg_file"], lw=2, ms=4,
                label="validation images")
    ax.set_xlabel("meta-training step")
    ax.set_ylabel(f"PSNR after {inner_steps} latent steps (dB)")
    ax.set_title("COIN++ meta-training: how well do 3 steps fit a new image?")
    ax.legend(fontsize=9)
    fig.savefig(out / "training_curve.png")
    plt.close(fig)


# ======================================================================= evaluation phase
def run_eval(args, model_dir, device):
    """Evaluate the model in model_dir; results go to model_dir/<run name>_<n>/.

    Returns that output folder.
    """
    # --use-best: the checkpoint with the highest validation PSNR during training
    ckpt_path = model_dir / ("checkpoint_best.pt" if args.use_best else "checkpoint.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No trained model at {ckpt_path}; run the train phase first.")
    ck = torch.load(ckpt_path, map_location=device)
    # Name the evaluation folder after the model's training steps and the fitting steps
    fit_steps = args.test_steps or ck["config"]["inner_steps"]
    # e.g. w128_d256_15k_steps/w128_d256_15k_steps_10/  (run name + latent fitting steps)
    out = model_dir / (f"{model_dir.name}_{fit_steps}" + ("_best" if args.use_best else ""))
    out.mkdir(parents=True, exist_ok=True)
    print(f"Evaluation results will be saved in {out}")
    cfg = ck["config"]
    model = ModulatedSiren(cfg["width"], cfg["depth"], cfg["latent_dim"]).to(device)
    model.load_state_dict(ck["model"])
    d, size = cfg["latent_dim"], args.size
    # Fitting steps at compression time: the training value unless --test-steps is given
    inner_steps = args.test_steps or cfg["inner_steps"]
    pixels = size * size

    # ---- the same test images as Step 4
    all_imgs, all_labels, all_idx = eval_subset(size, args.per_class)
    sel = first_k_per_class(all_labels, args.images_per_class)
    images, labels, test_idx = all_imgs[sel], all_labels[sel], all_idx[sel]
    print(f"Evaluating on {len(images)} test images (trained {ck['step']} steps, "
          f"{inner_steps} latent fitting steps)")

    # ---- encoder part 1: fit the latent of every test image
    latents = fit_latents(model, images, inner_steps, device)

    # ---- calibration latents (validation split) -> statistics for the quantiser
    val_imgs, _ = load_split("val", size)
    rng = np.random.default_rng(0)
    calib_idx = rng.choice(len(val_imgs), min(args.calib, len(val_imgs)), replace=False)
    calib = fit_latents(model, val_imgs[calib_idx], inner_steps, device)

    # Reference point: latents stored as full 32-bit floats (no quantisation)
    rec_float = decode(model, latents, size, device)
    float_psnr = psnr(images, rec_float).mean()
    print(f"Unquantised latents: {d * 32 / pixels:.2f} bpp, PSNR {float_psnr:.2f} dB")

    rows, recons, curve = [], {}, {k: [] for k in
                                   ("bits", "bpp", "bpp_fixed", "psnr", "ms_ssim")}
    for b in args.bits:
        q = LatentQuantizer(calib, b)
        symbols = q.quantize(latents)                       # what goes into the file
        rec = decode(model, q.dequantize(symbols), size, device)
        recons[b] = rec
        bpp = q.bits_per_image(symbols) / pixels             # entropy-coded rate, per image
        p, m = psnr(images, rec), ms_ssim(images, rec)
        for i in range(len(images)):
            rows.append([test_idx[i], labels[i], SHORT_NAMES[labels[i]], b,
                         f"{bpp[i]:.6g}", f"{d * b / pixels:.6g}", f"{p[i]:.6g}", f"{m[i]:.6g}"])
        for k, v in zip(curve, (b, bpp.mean(), d * b / pixels, p.mean(), m.mean())):
            curve[k].append(v)
        print(f"  {b} bits: {bpp.mean():.3f} bpp (fixed-length {d * b / pixels:.3f}), "
              f"PSNR {p.mean():.2f} dB, MS-SSIM {m.mean():.4f}")
    curve = {k: np.array(v) for k, v in curve.items()}

    # ---- save numbers
    with open(out / "coinpp_per_image.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["test_index", "label", "class", "bits", "bpp", "bpp_fixed_length",
                     "psnr", "ms_ssim"])
        wr.writerows(rows)
    with open(out / "coinpp_rd_curve.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["bits", "bpp", "bpp_fixed_length", "psnr", "ms_ssim"])
        for i in range(len(curve["bits"])):
            wr.writerow([curve["bits"][i]] + [f"{curve[k][i]:.4f}" for k in
                                               ("bpp", "bpp_fixed", "psnr", "ms_ssim")])
    np.savez_compressed(out / "recons.npz", test_index=test_idx,
                        **{f"bits{b}": r for b, r in recons.items()})

    # ---- comparison with JPEG and COIN on the same images
    jpeg = load_jpeg_curve(test_idx)
    coin = load_coin_curve(test_idx)
    lines = [f"Checkpoint: {ckpt_path.name} (saved at step {ck['step']})",
             f"COIN++ (latent {d}, width {cfg['width']}, depth {cfg['depth']}, "
             f"{ck['step']} meta-steps, {inner_steps} fitting steps) "
             f"on {len(images)} test images", "",
             f"Unquantised latents: {d * 32 / pixels:.2f} bpp, PSNR {float_psnr:.2f} dB", "",
             "JPEG = payload only, interpolated to the same bpp on the same images.",
             "COIN = interpolated between its network sizes (blank = outside COIN's range).", "",
             f"{'bits':>4} {'bpp':>6} {'COIN++ PSNR':>12} {'JPEG PSNR':>10} {'COIN PSNR':>10} "
             f"{'COIN++ MS-SSIM':>15} {'JPEG MS-SSIM':>13}"]
    for i, b in enumerate(curve["bits"]):
        x = curve["bpp"][i]
        jp = np.interp(x, jpeg["bpp_payload"], jpeg["psnr"])
        jm = np.interp(x, jpeg["bpp_payload"], jpeg["ms_ssim"])
        cp = "" if coin is None or x < coin["bpp"][0] or x > coin["bpp"][-1] \
            else f"{np.interp(x, coin['bpp'], coin['psnr']):.2f}"
        lines.append(f"{b:>4} {x:>6.3f} {curve['psnr'][i]:>12.2f} {jp:>10.2f} {cp:>10} "
                     f"{curve['ms_ssim'][i]:>15.4f} {jm:>13.4f}")
    text = "\n".join(lines)
    print("\n" + text)
    (out / "summary.txt").write_text(text + "\n")

    # ---- figures
    for metric, ylabel, fname in [("psnr", "PSNR (dB)", "rd_psnr_all.png"),
                                  ("ms_ssim", "MS-SSIM", "rd_msssim_all.png")]:
        plot_rd_all(curve, jpeg, coin, metric, ylabel, d, out / fname)
    show = [b for b in args.show_bits if b in recons]
    if len(show) == 2:
        plot_visual(images, labels, recons, curve, show, size, out)
    return out


def plot_rd_all(curve, jpeg, coin, metric, ylabel, d, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.plot(jpeg["bpp_payload"], jpeg[metric], "-o", color=METHOD_COLORS["jpeg_payload"],
            lw=2, ms=3, label="JPEG, payload only")
    ax.plot(jpeg["bpp_file"], jpeg[metric], "-o", color=METHOD_COLORS["jpeg_file"],
            lw=2, ms=3, label="JPEG, full file")
    if coin is not None:
        ax.plot(coin["bpp"], coin[metric], "-s", color=METHOD_COLORS["coin"], lw=2, ms=5,
                label="COIN")
    ax.plot(curve["bpp"], curve[metric], "-D", color=METHOD_COLORS["coinpp"], lw=2, ms=6,
            label=f"COIN++ (latent {d})")
    # Label only the first and last point: the middle ones sit too close together
    for k in (0, len(curve["bits"]) - 1):
        ax.annotate(f"{curve['bits'][k]} bit", (curve["bpp"][k], curve[metric][k]),
                    textcoords="offset points", xytext=(5, -12), fontsize=8, color=MUTED)
    ax.set_xlim(0, 2.0)  # zoom on the low-rate region where the methods differ most
    ax.set_xlabel("rate (bits per pixel)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"COIN++ vs JPEG vs COIN: {ylabel} (low-rate region)")
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def plot_visual(images, labels, recons, curve, show_bits, size, out,
                show_classes=("ADI", "LYM", "NORM", "TUM")):
    """Original | COIN++ (b1) | JPEG same bpp | COIN++ (b2) | JPEG same bpp."""
    pixels = size * size
    per_img_bpp = {}
    # Re-read per-image rates from the CSV we just wrote (keeps this function independent)
    with open(out / "coinpp_per_image.csv") as f:
        for row in csv.DictReader(f):
            per_img_bpp[(int(row["test_index"]), int(row["bits"]))] = float(row["bpp"])
    test_idx = np.load(out / "recons.npz")["test_index"]

    cols = 1 + 2 * len(show_bits)
    fig, axes = plt.subplots(len(show_classes), cols, figsize=(1.95 * cols, 2.2 * len(show_classes)))
    for r, cname in enumerate(show_classes):
        i = np.flatnonzero(labels == SHORT_NAMES.index(cname))[0]
        img = images[i]
        axes[r, 0].imshow(img, interpolation="nearest")
        axes[r, 0].set_title(f"{cname} original\n24 bpp", fontsize=8)
        for j, b in enumerate(show_bits):
            rec = recons[b][i]
            rate = per_img_bpp[(int(test_idx[i]), b)]
            ax = axes[r, 1 + 2 * j]
            ax.imshow(rec, interpolation="nearest")
            ax.set_title(f"COIN++ {b} bit: {rate:.2f} bpp\n"
                         f"{psnr(img, rec)[0]:.1f} dB, MS-SSIM {ms_ssim(img, rec)[0]:.3f}",
                         fontsize=8)
            # JPEG quality whose payload is closest to this image's COIN++ rate
            q = min(range(1, 96), key=lambda qq: abs(
                bits_per_pixel(jpeg_roundtrip(img, qq)[2], size, size) - rate))
            jrec, _, n_payload = jpeg_roundtrip(img, q)
            ax = axes[r, 2 + 2 * j]
            ax.imshow(jrec, interpolation="nearest")
            ax.set_title(f"JPEG q={q}: {8 * n_payload / pixels:.2f} bpp\n"
                         f"{psnr(img, jrec)[0]:.1f} dB, MS-SSIM {ms_ssim(img, jrec)[0]:.3f}",
                         fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("COIN++ vs JPEG at matched rate (per image; JPEG = payload only)",
                 color=INK, y=1.0)
    fig.tight_layout()
    fig.savefig(out / "visual_examples.png")
    plt.close(fig)


# ======================================================================= main
def main():
    t_start = time.time()
    args = parse_args()
    apply_style()
    device = get_device(args.device)
    # Run folder, e.g. results/step5_coinpp/w128_d128_15k_steps/
    tag = args.run_name or f"w{args.width}_d{args.latent_dim}_{args.steps / 1000:g}k_steps"
    if args.quick and not args.run_name:
        tag += "_quick"
    out = results_dir(f"step5_coinpp/{tag}")
    print(f"Device: {device}. Results in {out}\n")

    if args.phase in ("all", "train"):
        run_training(args, out, device)
    time_file = out / "training_summary.txt"  # where the run time goes if we only train
    if args.phase in ("all", "eval"):
        eval_out = run_eval(args, out, device)
        time_file = eval_out / "summary.txt"

    total = time.time() - t_start
    msg = f"Total run time: {total / 60:.1f} min"
    print("\n" + msg)
    with open(time_file, "a") as f:  # keep the time with the results
        f.write(f"\n{msg} (phase: {args.phase})\n")


if __name__ == "__main__":
    main()
