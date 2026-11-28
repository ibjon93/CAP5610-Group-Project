# Neural compression of histopathology images

Group project: compress PathMNIST histopathology images with an implicit neural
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
| 2. Explore the data | `python step2_explore_data.py` | `results/step2_data/` |
| 3. Metrics + JPEG baseline | `python step3_jpeg_baseline.py` | `results/step3_jpeg/` |
| 4. COIN (one network per image) | `python step4_coin.py` | `results/step4_coin/` |
| 5. COIN++ | `python step5_coinpp.py --device cpu` | `results/step5_coinpp/w128_d128_3k_steps/` |
| 6. Final comparison (figures + LaTeX tables) | `python step6_final_comparison.py` | `results/step6_final/` |

All scripts are run from the project root. The dataset downloads into `data/`
(git-ignored) on first use.
