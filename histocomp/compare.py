"""Load earlier steps' results so new methods can be compared on the SAME images."""
import csv
import math
from collections import defaultdict

import numpy as np

from histocomp.coin import BITS_PER_WEIGHT
from histocomp.data import results_root


def same_image_ids(rows, test_indices):
    expected = {int(index) for index in test_indices}
    actual = [int(row["test_index"]) for row in rows]
    return len(actual) == len(expected) and set(actual) == expected


def jpeg_at_rate(jpeg, bpp, metric):
    order = np.argsort(jpeg["bpp_payload"])
    return np.interp(
        bpp, jpeg["bpp_payload"][order], jpeg[metric][order],
        left=np.nan, right=np.nan,
    )


def fmt_score(value, digits=2):
    return f"{value:.{digits}f}" if np.isfinite(value) else "--"


def load_jpeg_curve(test_indices, size):
    """Step 3 JPEG results averaged over exactly `test_indices` (one point per quality)."""
    path = results_root(size) / "step3_jpeg" / "jpeg_per_image.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run step3_jpeg_baseline.py --size {size} first.")
    wanted = set(int(i) for i in test_indices)
    by_q = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            quality_rows = by_q[int(row["quality"])]
            if int(row["test_index"]) in wanted:
                file_rate = 8 * float(row["bytes_file"]) / size**2
                if not math.isclose(float(row["bpp_file"]), file_rate, rel_tol=1e-5):
                    raise ValueError(f"JPEG rates in {path} do not match {size}px images. Rerun Step 3.")
                quality_rows.append(row)
    if not by_q or any(not same_image_ids(rows, wanted) for rows in by_q.values()):
        raise ValueError(
            f"JPEG results in {path} do not cover the requested image IDs once at every quality. "
            "Rerun Step 3 with the same --size and --per-class as the COIN/COIN++ evaluation."
        )
    keys = ("bpp_payload", "bpp_file", "psnr", "ms_ssim")
    curve = {"quality": np.array(sorted(by_q))}
    for k in keys:
        curve[k] = np.array([np.mean([float(r[k]) for r in by_q[q]]) for q in sorted(by_q)])
    return curve


def load_coin_curve(test_indices, size):
    """Step 4 COIN results averaged over `test_indices` (one point per network size).

    Returns None if Step 4 has not been run or used different images.
    """
    path = results_root(size) / "step4_coin" / "coin_per_image.csv"
    if not path.exists():
        return None
    wanted = set(int(i) for i in test_indices)
    by_cfg = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            if int(row["test_index"]) in wanted:
                weight_rate = int(row["params"]) * BITS_PER_WEIGHT / size**2
                if not math.isclose(float(row["bpp"]), weight_rate, rel_tol=1e-5):
                    raise ValueError(f"COIN rates in {path} do not match {size}px images. Rerun Step 4.")
                by_cfg[row["config"]].append(row)
    # Only use configs that cover every requested image (otherwise not comparable)
    cfgs = [c for c, rows in by_cfg.items() if same_image_ids(rows, wanted)]
    if not cfgs:
        return None
    cfgs.sort(key=lambda c: float(by_cfg[c][0]["bpp"]))
    return {
        "config": cfgs,
        "bpp": np.array([float(by_cfg[c][0]["bpp"]) for c in cfgs]),
        "psnr": np.array([np.mean([float(r["psnr"]) for r in by_cfg[c]]) for c in cfgs]),
        "ms_ssim": np.array([np.mean([float(r["ms_ssim"]) for r in by_cfg[c]]) for c in cfgs]),
    }
