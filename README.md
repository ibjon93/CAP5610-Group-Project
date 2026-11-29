# Neural compression of histopathology images

Group B project: compress PathMNIST histopathology images with an implicit neural
representation (COIN / COIN++) and compare rate–distortion against JPEG.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Steps

| Step | Script | Output |
|------|--------|--------|
| 1. Explore the data | `python step1_explore_data.py` | `results/step1_data/` |
| 2. Metrics + JPEG baseline | `python step2_jpeg_baseline.py` | `results/step2_jpeg/` |
| 3. COIN (one network per image) | `python step3_coin.py` | `results/step3_coin/` |
| 4. COIN++ | `python step4_coinpp.py --device cpu` | `results/step4_coinpp/w128_d128_3k_steps/` |
| 5. Final comparison (figures + LaTeX tables) | `python step5_final_comparison.py` | `results/step5_final/` |

All scripts are run from the project root. The dataset downloads into `data/`
(git-ignored) on first use.
