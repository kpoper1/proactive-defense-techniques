# Does the Perturbation Technique Matter?

Code and per-image results for the paper *Does the Perturbation Technique Matter? A Controlled White-Box and Black-Box Comparison of Proactive Defenses against Face Swappers and Attribute Editors*.

Seven perturbation techniques (`lab`, `lab3`, `rgb`, `dct`, `dct_p`, `pv_rgb`, `pv_rgb_p`) are compared in one pipeline with a fixed face mask, loss, optimizer and visibility limit, against three face swappers (SimSwap, InSwapper, GHOST) and three attribute editors (StarGAN, AttentionGAN, Fixed-Point GAN), each in a white-box and a black-box row and against a random `noise` control of the same technique.

## Contents

| Folder | What it holds |
|---|---|
| `src/deepfake_defense/` | Face localization and parsing, the techniques and the attack, model wrappers |
| `notebooks/*_batch.ipynb` | One batch notebook per target: trial, smoke, pilot and main stages |
| `notebooks/*_step9_ssim_jpeg.ipynb` | SSIM and JPEG re-encoding (q = 90, 75, 50) on the saved protected images |
| `notebooks/inswapper_pad_step9_ssim_jpeg.ipynb` | InSwapper re-scoring with the border fallback for its detector |
| `notebooks/*_inswctl_step9_ssim_jpeg.ipynb` | InSwapper control columns of the SimSwap and GHOST batches |
| `notebooks/*_pvpredo.ipynb` | Re-run of `pv_rgb_p` in the editor batches |
| `analysis/` | Pooling, statistics, paper tables and charts from the result CSVs |
| `results/` | Per-image result CSVs of every batch (pilot and main), `merged/` editor files, `final/` pooled tables |
| `scripts/` | Model download (`setup_models.py`) and environment check |

## Setup

1. Python 3.11 and `pip install -r requirements.txt` (PyTorch with CUDA recommended).
2. `python scripts/setup_models.py` downloads the third-party repositories and weights into `external/`. The weights are not redistributed here; they keep their own licences.
3. CelebA and CelebA-HQ are not included. Obtain them under their terms of use and set the image folder in `src/deepfake_defense/config.py` or with the environment variables it reads.

## Reproducing the paper

- **Batches.** In each `notebooks/<target>_batch.ipynb`, run the setup cells, then the one-picture trial, then the stages `smoke`, `pilot` and `main`. Results go to `outputs/hq/<target>_batch_<stage>.csv`.
- **Robustness and SSIM.** Run the matching `*_step9_ssim_jpeg.ipynb` on the saved protected images.
- **Tables and statistics** (from `analysis/`, with `RESULTS_DIR` pointing at the result CSVs, default `../results/`):
  1. `python final.py`: pooled tables (uncompressed, JPEG, cross-swapper, valid pairs, transfer back to StarGAN)
  2. `python vs_lab.py`: every technique against `lab` (Holm over 12 per target)
  3. `python pairwise.py`: all 21 pairs per row (Holm over 42 per target)
  4. `python stages.py`: pilot vs main stage
  5. `python s2.py`: visibility of every row
  6. `python make_charts.py ../results/final`: the charts

`results/final/` holds the outputs of these scripts as used in the paper; running `final.py` on `results/` reproduces them exactly.

Settings: 120 steps, one fixed seed (0) for every optimization and noise draw, visibility limit face-region PSNR >= 33 dB and face-crop LPIPS <= 0.05 (see the paper for all hyperparameters).

## Not included

Face images, model weights, and the targeted objective (moving an embedding towards another identity), which is withheld for ethical reasons.

## Licence

PolyForm Noncommercial License 1.0.0, see `LICENSE`: free for research, teaching and other
noncommercial use with the required notice kept; commercial use needs the authors' permission.
Portions adapted from InsightFace remain under the MIT License (see `THIRD_PARTY_NOTICES.md`).
Third-party models and datasets keep their own licences.
