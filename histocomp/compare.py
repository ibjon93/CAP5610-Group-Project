"""Load earlier steps' results so new methods can be compared on the SAME images."""
import csv
from collections import defaultdict

import numpy as np

from histocomp.data import RESULTS_DIR


def load_jpeg_curve(test_indices):
    """Step 3 JPEG results averaged over exactly `test_indices` (one point per quality)."""
    path = RESULTS_DIR / "step3_jpeg" / "jpeg_per_image.csv"
    if not path.exists():
        raise FileNotFoundError("Run step3_jpeg_baseline.py first.")
    wanted = set(int(i) for i in test_indices)
    by_q = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            if int(row["test_index"]) in wanted:   # keep only the images we evaluate here
                by_q[int(row["quality"])].append(row)
    keys = ("bpp_payload", "bpp_file", "psnr", "ms_ssim")
    curve = {"quality": np.array(sorted(by_q))}
    for k in keys:
        curve[k] = np.array([np.mean([float(r[k]) for r in by_q[q]]) for q in sorted(by_q)])
    return curve


def load_coin_curve(test_indices):
    """Step 4 COIN results averaged over `test_indices` (one point per network size).

    Returns None if Step 4 has not been run or used different images.
    """
    path = RESULTS_DIR / "step4_coin" / "coin_per_image.csv"
    if not path.exists():
        return None
    wanted = set(int(i) for i in test_indices)
    by_cfg = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            if int(row["test_index"]) in wanted:
                by_cfg[row["config"]].append(row)
    # Only use configs that cover every requested image (otherwise not comparable)
    cfgs = [c for c, rows in by_cfg.items() if len(rows) == len(wanted)]
    if not cfgs:
        return None
    cfgs.sort(key=lambda c: float(by_cfg[c][0]["bpp"]))
    return {
        "config": cfgs,
        "bpp": np.array([float(by_cfg[c][0]["bpp"]) for c in cfgs]),
        "psnr": np.array([np.mean([float(r["psnr"]) for r in by_cfg[c]]) for c in cfgs]),
        "ms_ssim": np.array([np.mean([float(r["ms_ssim"]) for r in by_cfg[c]]) for c in cfgs]),
    }
