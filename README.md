# Novel View Synthesis with a Pose-Conditioned Diffusion Model

Given one photograph of a car and a target camera direction, this model
generates the view a camera would have captured from that direction. It is a
denoising diffusion model written from scratch — noise schedules, forward
process, DDPM and DDIM samplers, classifier-free guidance, the U-Net, EMA,
training loop and metrics — with no diffusion library and no pretrained
weights in the model. The only pretrained networks loaded anywhere are the
AlexNet inside LPIPS and the Inception-v3 inside FID, both used only to score
results.

The model is geometry-free. The source view is concatenated onto the noisy
target along the channel dimension and the camera move enters as two unit
direction vectors through FiLM conditioning, so no 3D representation and no
projection operator appear anywhere in the pipeline.

39.9M parameters, trained for 150,000 steps at 64x64 on a single 16 GB
consumer GPU (NVIDIA RTX 5060 Ti).

Final project for MSML/DATA 612, University of Maryland.
Aaryadev Chandra, Ilhami Ulugturkkan, Renae Ricketts.

## Results

ShapeNet-SRN cars, held-out test split, 24 source-target pairs separated by
7 to 43 degrees, guidance scale w = 1.0, 50 DDIM steps, seed 0.
Standard error of the mean was recorded for PSNR only.

| Prediction | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| **Ours, 150k steps** | **17.65 ± 0.66** | **0.776** | **0.131** |
| That car's mean view | 15.61 ± 0.48 | 0.651 | 0.373 |
| Test-set mean image | 14.78 ± 0.44 | 0.629 | 0.529 |
| Blurred source (3×3) | 14.55 ± 0.62 | 0.674 | 0.300 |
| Copy of the source view | 13.91 ± 0.58 | 0.665 | 0.223 |
| All-white image | 12.74 ± 0.73 | 0.705 | 0.651 |

The model beats every trivial baseline on all three metrics. A larger run of
the same checkpoint on 2,500 pairs from 100 held-out cars gives 16.96 dB PSNR,
0.758 SSIM and 0.154 LPIPS; the ordering is unchanged but the margin narrows,
so the table above is the optimistic end of a range. Both runs ship in
`results/`.

FID, measured separately on 5,000 generated images, is 16.38 for the model.
An unmodified copy of the source view scores 4.89 — better than the model and
better than the 9.34 real-versus-real floor — despite being the wrong camera
angle on every pair. FID never compares an output with its own ground truth,
so it cannot see pose, which is why four metrics are reported rather than one.

## Layout

```
configs/            training configuration for the shipped checkpoint
results/            recorded metrics, loss curves and SHA256SUMS
report/             paper source (main.tex) and the figures it includes
tests/              test suite; runs on synthetic data, no GPU or dataset
weights/            final EMA weights, half precision, 80 MB
reproduce.py        re-runs the checks and compares against results/

unet.py             the pose-conditioned U-Net
diffusion.py        schedules, forward process, DDPM and DDIM samplers
ema.py              exponential moving average of the weights
srn_views.py        dataset and pair sampling
pack_dataset.py     converts the raw renders into packed arrays
train.py            training loop
sample.py           generate views from a checkpoint
demo.py             interactive demo; redraws the estimate at every DDIM step
eval_metrics.py     PSNR / SSIM / LPIPS against the trivial baselines
eval_metrics_large.py   the same on a larger pair set, with standard errors
fid_eval.py         FID, including the real-versus-real floor
val_curve.py        train vs held-out noise-prediction loss per checkpoint
guidance_vs_budget.py   guidance-scale sweep across checkpoints
consistency.py      multi-view spread measurements
make_report.py      regenerates the figures in report/figures
```

## Setup

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

PyTorch must match your CUDA version; see https://pytorch.org for the right
wheel. The shipped checkpoint loads and runs on CPU, slowly.

## Reproduce

Everything that does not need the dataset:

```bash
python reproduce.py
```

This verifies the checksums in `results/SHA256SUMS`, loads the shipped
weights, checks the parameter count and a deterministic forward pass against a
recorded fingerprint, and runs the test suite. It exits 0 when every check
matches and 1 otherwise, printing the size of any numeric difference.

The full metric reproduction needs the ShapeNet-SRN car renders, which are
about 6.9 GB and are not distributed here. Obtain them from the
[pixelNeRF repository](https://github.com/sxyu/pixel-nerf), pack them once, and
point the script at the result:

```bash
python pack_dataset.py --split test --out packed
python reproduce.py --packed packed
```

That re-runs the 24-pair evaluation on the shipped weights and compares every
number against `results/metrics_24pair.csv`.

To generate views yourself:

```bash
python sample.py --ckpt weights/nvs_diffusion_ema_fp16.pt --packed packed
python demo.py   --ckpt weights/nvs_diffusion_ema_fp16.pt --packed packed
```

## Reproducing the published numbers

Every number in the paper and the slides comes from a CSV in `results/`. The
table below maps each one to the file that holds it and the command that
regenerates it. `PACKED` is the directory produced by `pack_dataset.py`.

| Paper / slide number | Recorded in | Regenerate with |
|---|---|---|
| Main results table: 17.65 / 0.776 / 0.131 and the five baselines | `results/metrics_24pair.csv` | `python eval_metrics.py --ckpt weights/nvs_diffusion_ema_fp16.pt --packed PACKED --split test --max-angle 45 --n 24 --guidance 1.0 --steps 50 --seed 0 --out out24` |
| Larger check: 16.96 / 0.758 / 0.154 | `results/metrics_2500pair.csv` | `python eval_metrics_large.py --ckpt weights/nvs_diffusion_ema_fp16.pt --packed PACKED --split test --pairs-per-object 25 --max-angle 45 --guidance 1.0 --steps 50 --seed 0` |
| FID table: 16.38 for the model, 4.89 for copy-source, 9.34 floor | `results/fid.csv` | `python fid_eval.py --ckpt weights/nvs_diffusion_ema_fp16.pt --packed PACKED --split test --n 5000 --max-angle 45 --guidance 1.0 --steps 50 --seed 0` |
| Sampler exactness: max error 0.000000 across 12 settings | `results/sampler_verification.csv` | `python -m pytest tests/test_model.py -q` |
| Guidance sweep, steps 2,000 to 55,000 | `results/guidance_vs_budget.csv` | needs every training checkpoint; see below |
| Guidance sweep, the 150,000 row | `results/metrics_24pair.csv` (rows for w = 1.0, 1.25, 1.5) | the main-results command above |
| Train vs held-out loss per checkpoint | `results/val_curve.csv` | needs every training checkpoint; see below |

The fastest way to confirm all of this at once:

```bash
python reproduce.py --packed PACKED
```

It re-runs the 24-pair evaluation on the shipped weights and compares every
value against `results/metrics_24pair.csv`, tolerance 0.01 dB on PSNR and
0.0005 on SSIM and LPIPS. It exits 0 only if every comparison matches, and
prints the size of any difference that does not.

### What cannot be reproduced from this repository alone

Two results are swept across training checkpoints rather than computed from
the final model: the guidance table for steps 2,000 to 55,000, and the
train-versus-held-out loss curve. Both need all 31 intermediate checkpoints,
which are roughly 640 MB each and are not distributed. Their recorded output
ships in `results/` so the numbers can be checked, and
`guidance_vs_budget.py` and `val_curve.py` will regenerate them if you train
from scratch and keep the checkpoints.

The `loss_curve.png` figure likewise comes from the training log of the
original run, which is not distributed either.

## Training

```bash
python pack_dataset.py --split train --out packed
python train.py --packed packed --out runs/cars64 --steps 150000 --max-angle 45
```

Roughly 20 hours on one RTX 5060 Ti at batch size 32. `configs/train_config.json`
records the exact settings behind the shipped weights. Resume with the same
`--steps` value you intend to finish at: the learning-rate schedule is a
function of the absolute step, so resuming with a different total reshapes the
decay curve.

## Report

`report/main.tex` is the paper source. Build it with any LaTeX distribution
that provides the ACM `acmart` class:

```bash
cd report && pdflatex main.tex && pdflatex main.tex
```

## Data

ShapeNet-SRN cars, from the renders released with Scene Representation
Networks and redistributed by pixelNeRF. 2,150 training cars at 250 views
each; 352 validation and 704 test cars at 251 views each, none of which appear
in training. Images are composited onto white, reduced from 128×128 to 64×64
by 2×2 box averaging, and stored as 8-bit integers.

## Credits

Aaryadev Chandra — model, training, sampling, evaluation and the model-side
tests.
Ilhami Ulugturkkan — data pipeline: loader, packing script and the data test
suite; extended training run and the larger evaluation.
Renae Ricketts — cluster deployment investigation; limitations and future work.
