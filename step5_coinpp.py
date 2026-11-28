"""Step 5 - COIN++: shared meta-learned network + short per-image latent codes.

Two phases (run both by default):
  train : meta-learn the shared base network on PathMNIST training images (slow, once)
  eval  : compress the same 180 test images as Step 4:
            fit latent (3 steps) -> quantise at several bit-widths -> entropy-code
          and compare with JPEG and COIN at the same rate.

Each bit-width gives one point on the COIN++ rate-distortion curve.
A different --latent-dim gives a different model and a whole new curve.
Use --patch-size to train on non-overlapping square patches and fit one latent
per patch. Evaluation stitches and scores whole images. The bit count includes
all patches in each image. Without --patch-size, a new run uses whole images.

Folder layout (matches the naming used in the project):
    results/step5_coinpp/<run name>/                e.g. d256_15k_steps/
        checkpoint.pt                               trained model (git-ignored)
        training_history.csv / training_curve.png
        <run name>_<n>/                             one evaluation, e.g. d256_15k_steps_10/
                                                    (<n> = latent fitting steps at test time)
The default run name is d<latent>_<k>k_steps (e.g. d128_15k_steps); --run-name overrides it.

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
    python step5_coinpp.py --device cpu --phase eval --run-name d256_15k_steps --test-steps 10
                                       # re-evaluate an existing model with 10 fitting steps
"""
import argparse
import csv
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from histocomp.coin import get_device
from histocomp.coinpp import (LatentQuantizer, ModulatedSiren, decode, fit_latents, meta_train,
                             split_patches, stitch_patches)
from histocomp.compare import fmt_score, jpeg_at_rate, load_coin_curve, load_jpeg_curve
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
    p.add_argument("--patch-size", type=int,
                   help="square patch width in pixels (must divide --size; defaults to the whole image for new runs)")
    # --- evaluation images (must match Steps 3-4)
    p.add_argument("--per-class", type=int, default=50, help="Step 3 subset size per class")
    p.add_argument("--images-per-class", type=int, default=20, help="as in Step 4")
    p.add_argument("--tissue-class", type=str.upper, choices=SHORT_NAMES,
                   help="train and evaluate one PathMNIST tissue class, or select it for evaluation")
    # --- model
    p.add_argument("--latent-dim", type=int, default=128, help="numbers stored per patch or whole image")
    p.add_argument("--width", type=int, default=128, help="base network width")
    p.add_argument("--depth", type=int, default=4, help="base network hidden layers")
    # --- meta-training
    p.add_argument("--steps", type=int, default=3000, help="outer (meta) training steps")
    p.add_argument("--batch", type=int,
                   help="patches or whole images per batch (1 at 224px, 16 otherwise)")
    p.add_argument("--inner-steps", type=int, default=3, help="gradient steps on the latent")
    p.add_argument("--outer-lr", type=float, default=1e-4, help="Adam lr for shared weights")
    p.add_argument("--first-order", action="store_true",
                   help="cheaper approximation: don't backprop through the inner gradients")
    p.add_argument("--resume", action="store_true", help="continue from checkpoint.pt")
    p.add_argument("--run-name", default=None,
                   help="folder under results/step5_coinpp/ (default d<latent>_<k>k_steps)")
    # --- quantisation / evaluation
    p.add_argument("--bits", type=int, nargs="+", default=[3, 4, 5, 6, 8])
    p.add_argument("--calib", type=int, default=1000,
                   help="validation images used to measure latent statistics for coding")
    p.add_argument("--show-bits", type=int, nargs=2, default=[4, 6])
    p.add_argument("--test-steps", type=int, default=None,
                   help="latent fitting steps at compression time (default: same as training).\n"
                        "Results go to a subfolder <run name>_<n>/.")
    p.add_argument("--quick", action="store_true", help="tiny smoke test")
    args = p.parse_args()
    args.log_every, args.val_every = 100, 500
    if args.quick:
        args.steps, args.calib, args.images_per_class = 200, 200, 2
        args.log_every, args.val_every = 20, 100
    if args.batch is None:
        args.batch = 1 if args.size >= 224 else (8 if args.quick else 16)
    if args.batch < 1:
        p.error("--batch must be positive")
    if args.patch_size is not None and (args.patch_size < 1 or args.size % args.patch_size):
        p.error("--patch-size must be positive and divide --size exactly")
    return args


# ======================================================================= training phase
def check_checkpoint_size(checkpoint, size):
    trained_size = checkpoint["config"].get("size", 64)
    if trained_size != size:
        raise ValueError(f"Checkpoint was trained at {trained_size}px. Requested size is {size}px.")


def checkpoint_patch_size(checkpoint, size, requested):
    check_checkpoint_size(checkpoint, size)
    patch_size = checkpoint["config"].get("patch_size") or size
    if requested is not None and requested != patch_size:
        raise ValueError(f"Checkpoint uses {patch_size}px patches. Requested patch size is {requested}px.")
    return patch_size


def load_images(split, size, tissue_class):
    images, labels = load_split(split, size)
    if tissue_class is not None:
        images = images[labels == SHORT_NAMES.index(tissue_class)]
        if not len(images):
            raise ValueError(f"No {tissue_class} images in the {split} split at {size}px.")
    return images


def run_training(args, out, device):
    ckpt_path = out / "checkpoint.pt"
    model = ModulatedSiren(args.width, args.depth, args.latent_dim).to(device)
    n_shared = sum(p.numel() for p in model.parameters())
    print(f"Shared network: {n_shared:,} parameters (stored once, never sent per image)")

    start_step, history, opt_state = 0, [], None
    patch_size = args.patch_size or args.size
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        patch_size = checkpoint_patch_size(ck, args.size, args.patch_size)
        trained_class = ck["config"].get("tissue_class")
        if args.tissue_class is not None and args.tissue_class != trained_class:
            raise ValueError("The requested training class differs from the checkpoint. Use a new run name.")
        args.tissue_class = trained_class
        model.load_state_dict(ck["model"])
        start_step, history, opt_state = ck["step"], ck["history"], ck["opt"]
        print(f"Resuming from step {start_step}")
    args.patch_size = patch_size
    patches_per_image = (args.size // patch_size)**2
    print(f"Per image: {patches_per_image} × {patch_size}px patches, {args.latent_dim} latent values each\n")

    def save_checkpoint(step, opt_state_now, hist):
        # Called every --val-every steps so a crash or Ctrl-C loses little work
        torch.save({"model": model.state_dict(), "opt": opt_state_now, "step": step,
                    "history": hist, "config": vars(args)}, ckpt_path)

    print("Loading training images...")
    train_imgs = load_images("train", args.size, args.tissue_class)
    val_imgs = load_images("val", args.size, args.tissue_class)
    monitor = val_imgs[:64]  # fixed small validation set, printed during training
    if args.tissue_class:
        print(f"Using {len(train_imgs)} training and {len(val_imgs)} validation images of {args.tissue_class}.")

    print(f"Meta-training for {args.steps} steps ({args.batch} patches per batch, "
          f"{args.inner_steps} inner steps, {'first' if args.first_order else 'second'}-order)")
    history = meta_train(model, train_imgs, monitor, args.steps, args.batch, args.inner_steps,
                         args.outer_lr, device, first_order=args.first_order,
                         log_every=args.log_every, val_every=args.val_every,
                         checkpoint_fn=save_checkpoint, start_step=start_step,
                         history=history, opt_state=opt_state, patch_size=patch_size)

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
    ax.set_title(f"COIN++ meta-training with {inner_steps} latent fitting steps")
    ax.legend(fontsize=9)
    fig.savefig(out / "training_curve.png")
    plt.close(fig)


# ======================================================================= evaluation phase
def run_eval(args, model_dir, device):
    """Evaluate the model in model_dir; results go to model_dir/<run name>_<n>/.

    Returns that output folder.
    """
    ckpt_path = model_dir / "checkpoint.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No trained model at {ckpt_path}; run the train phase first.")
    ck = torch.load(ckpt_path, map_location=device)
    patch_size = checkpoint_patch_size(ck, args.size, args.patch_size)
    cfg = ck["config"]
    trained_class = cfg.get("tissue_class")
    if trained_class is not None and args.tissue_class not in (None, trained_class):
        raise ValueError(f"This checkpoint was trained for {trained_class}. Choose its tissue class for evaluation.")
    eval_class = args.tissue_class or trained_class
    # Name the evaluation folder after the model's training steps and the fitting steps
    inner_steps = args.test_steps or cfg["inner_steps"]
    # e.g. d256_15k_steps/d256_15k_steps_10/  (run name + latent fitting steps)
    suffix = f"_{eval_class.lower()}" if eval_class and trained_class is None else ""
    out = model_dir / f"{model_dir.name}_{inner_steps}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Evaluation results will be saved in {out}")
    model = ModulatedSiren(cfg["width"], cfg["depth"], cfg["latent_dim"]).to(device)
    model.load_state_dict(ck["model"])
    d, size = cfg["latent_dim"], args.size
    pixels = size * size
    patches_per_image = (size // patch_size)**2
    values_per_image = d * patches_per_image

    # ---- the same test images as Step 4
    all_imgs, all_labels, all_idx = eval_subset(size, args.per_class)
    sel = first_k_per_class(all_labels, args.images_per_class)
    if eval_class is not None:
        sel = sel[all_labels[sel] == SHORT_NAMES.index(eval_class)]
        if not len(sel):
            raise ValueError(f"No {eval_class} images in the selected test subset.")
    images, labels, test_idx = all_imgs[sel], all_labels[sel], all_idx[sel]
    jpeg = load_jpeg_curve(test_idx, size)
    coin = load_coin_curve(test_idx, size)
    print(f"Evaluating on {len(images)} test images (trained {ck['step']} steps, "
          f"{inner_steps} latent fitting steps)")

    # ---- encoder part 1: fit one latent for each test patch
    latents = fit_latents(model, split_patches(images, patch_size), inner_steps, device, batch=args.batch)

    # Calibrate each model on the validation data from its training cohort.
    val_imgs = load_images("val", size, trained_class)
    rng = np.random.default_rng(0)
    calib_idx = rng.choice(len(val_imgs), min(args.calib, len(val_imgs)), replace=False)
    calib = fit_latents(model, split_patches(val_imgs[calib_idx], patch_size), inner_steps, device,
                       batch=args.batch)

    # Reference point: latents stored as full 32-bit floats (no quantisation)
    float_patches = decode(model, latents, patch_size, device, batch=args.batch)
    rec_float = stitch_patches(float_patches, images.shape)
    float_psnr = psnr(images, rec_float).mean()
    float_bpp = values_per_image * 32 / pixels
    print(f"Unquantised latents: {float_bpp:.3f} bpp, PSNR {float_psnr:.2f} dB")

    rows, recons, curve = [], {}, {k: [] for k in
                                   ("bits", "bpp", "bpp_fixed", "psnr", "ms_ssim")}
    for b in args.bits:
        q = LatentQuantizer(calib, b)
        symbols = q.quantize(latents)                       # what goes into the file
        rec_patches = decode(model, q.dequantize(symbols), patch_size, device, batch=args.batch)
        rec = stitch_patches(rec_patches, images.shape)
        recons[b] = rec
        patch_bits = q.bits_per_image(symbols)
        bpp = patch_bits.reshape(len(images), patches_per_image).sum(axis=1) / pixels
        fixed_bpp = values_per_image * b / pixels
        p, m = psnr(images, rec), ms_ssim(images, rec)
        for i in range(len(images)):
            rows.append([test_idx[i], labels[i], SHORT_NAMES[labels[i]], b,
                         f"{bpp[i]:.6g}", f"{fixed_bpp:.6g}", f"{p[i]:.6g}", f"{m[i]:.6g}", size, patch_size])
        for k, v in zip(curve, (b, bpp.mean(), fixed_bpp, p.mean(), m.mean())):
            curve[k].append(v)
        print(f"  {b} bits: {bpp.mean():.3f} bpp (fixed-length {fixed_bpp:.3f}), "
              f"PSNR {p.mean():.2f} dB, MS-SSIM {m.mean():.4f}")
    curve = {k: np.array(v) for k, v in curve.items()}

    # ---- save numbers
    with open(out / "coinpp_per_image.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["test_index", "label", "class", "bits", "bpp", "bpp_fixed_length",
                     "psnr", "ms_ssim", "image_size", "patch_size"])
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
    test_description = f"{len(images)} test images"
    if eval_class is not None:
        test_description += f" ({eval_class}, trained on {trained_class or 'all classes'})"
    lines = [f"COIN++ (latent {d}, width {cfg['width']}, depth {cfg['depth']}, "
             f"{ck['step']} meta-steps, {inner_steps} fitting steps) "
             f"on {test_description}", "",
             f"Patch layout: {patches_per_image} patches of {patch_size}x{patch_size} per image",
             f"Unquantised latents: {float_bpp:.3f} bpp, PSNR {float_psnr:.2f} dB", "",
             "JPEG scan payload on the same images. -- = outside the tested JPEG rate range.",
             "COIN = interpolated between its network sizes (blank = outside COIN's range).", "",
             f"{'bits':>4} {'bpp':>6} {'COIN++ PSNR':>12} {'JPEG PSNR':>10} {'COIN PSNR':>10} "
             f"{'COIN++ MS-SSIM':>15} {'JPEG MS-SSIM':>13}"]
    for i, b in enumerate(curve["bits"]):
        x = curve["bpp"][i]
        jp = jpeg_at_rate(jpeg, x, "psnr")
        jm = jpeg_at_rate(jpeg, x, "ms_ssim")
        cp = "" if coin is None or x < coin["bpp"][0] or x > coin["bpp"][-1] \
            else f"{np.interp(x, coin['bpp'], coin['psnr']):.2f}"
        lines.append(f"{b:>4} {x:>6.3f} {curve['psnr'][i]:>12.2f} {fmt_score(jp):>10} {cp:>10} "
                     f"{curve['ms_ssim'][i]:>15.4f} {fmt_score(jm, 4):>13}")
    text = "\n".join(lines)
    print("\n" + text)
    (out / "summary.txt").write_text(text + "\n")

    # ---- figures
    for metric, ylabel, fname in [("psnr", "PSNR (dB)", "rd_psnr_all.png"),
                                  ("ms_ssim", "MS-SSIM", "rd_msssim_all.png")]:
        plot_rd_all(curve, jpeg, coin, metric, ylabel, d, out / fname)
    show = [b for b in args.show_bits if b in recons]
    visual_options = {"show_classes": (eval_class,)} if eval_class is not None else {}
    plot_visual(images, labels, recons, curve, show or args.bits[:1], size, out, **visual_options)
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
    fig, axes = plt.subplots(len(show_classes), cols, squeeze=False,
                             figsize=(1.95 * cols, 2.2 * len(show_classes)))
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
            ax.set_title(f"COIN++ {b} bit: {rate:.3f} bpp\n"
                         f"{psnr(img, rec)[0]:.1f} dB, MS-SSIM {ms_ssim(img, rec)[0]:.3f}",
                         fontsize=8)
            # JPEG quality whose payload is closest to this image's COIN++ rate
            q = min(range(1, 96), key=lambda qq: abs(
                bits_per_pixel(jpeg_roundtrip(img, qq)[2], size, size) - rate))
            jrec, _, n_payload = jpeg_roundtrip(img, q)
            ax = axes[r, 2 + 2 * j]
            ax.imshow(jrec, interpolation="nearest")
            ax.set_title(f"JPEG q={q}: {8 * n_payload / pixels:.3f} bpp\n"
                         f"{psnr(img, jrec)[0]:.1f} dB, MS-SSIM {ms_ssim(img, jrec)[0]:.3f}",
                         fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("COIN++ vs JPEG at the nearest available JPEG scan rate",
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
    # Run folder, e.g. results/step5_coinpp/d128_15k_steps/
    tag = args.run_name or f"d{args.latent_dim}_{args.steps / 1000:g}k_steps"
    if args.patch_size not in (None, args.size) and not args.run_name:
        tag += f"_p{args.patch_size}"
    if args.tissue_class and not args.run_name:
        tag += f"_{args.tissue_class.lower()}"
    if args.quick and not args.run_name:
        tag += "_quick"
    out = results_dir(f"step5_coinpp/{tag}", args.size)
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
