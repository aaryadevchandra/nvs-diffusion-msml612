"""
Train vs held-out loss across every checkpoint, plus a slim weights file.

    python val_curve.py

PART A -- THE CURVE
-------------------
`loss.csv` records the training loss of ONE batch at each logged step, under
whatever noise levels and view pairs that batch happened to draw. Two such
numbers from different steps are not strictly comparable, and there is no
held-out number in it at all, so it cannot answer the question a train/val
plot is for: is this model fitting the training objects rather than learning
view synthesis?

This measures both curves the same way instead. For every checkpoint:

  * the SAME 32 view pairs per split, drawn deterministically (seeded), so the
    task is identical at every step;
  * the SAME timesteps and the SAME Gaussian noise at every checkpoint, drawn
    once from a fixed generator, so differences between checkpoints come from
    the weights and nothing else;
  * the EMA weights, which is what every reported number uses;
  * the 45-degree cap on both splits, which is the task the final model trains
    on -- so early checkpoints from the uncapped run are being graded on a task
    they were not trained for, and should look worse.

Train pairs come from the 2,150 training objects, held-out pairs from the 100
test objects, which no gradient has ever touched. Neither curve was used to
pick a checkpoint or a hyperparameter -- training ran to a fixed step count --
so the held-out curve is a diagnostic, not a selection signal.

PART B -- SLIM WEIGHTS
----------------------
A training checkpoint is 610 MB: live weights, EMA weights and two Adam moment
buffers, all fp32. Inference needs only the EMA weights, so this writes those
alone in fp16 (~76 MB, under GitHub's 100 MB file limit). `load_model` in
sample.py reads it unchanged, because `load_state_dict` casts on copy.
"""

import csv
import json
import os
import time

import torch

from diffusion import GaussianDiffusion
from sample import load_model
from srn_views import AnglePairs
from unet import CONFIGS, PoseConditionedUNet

RUNS = [("runs/cars64", "uncapped"), ("runs/cars64_capped", "capped-45")]
BATCHES = 32
BATCH = 32
MAX_ANGLE = 45.0
OUT_DIR = "report"
WEIGHTS_OUT = "weights/nvs_diffusion_ema_fp16.pt"


def fixed_batches(split, seed, n_batches, batch):
    """Deterministic (src, tgt, pose) batches -- identical for every checkpoint."""
    ds = AnglePairs("packed", split=split, max_angle=MAX_ANGLE, seed=seed)
    n = len(ds)
    out = []
    for b in range(n_batches):
        idx = [((b * batch + i) * 7919) % n for i in range(batch)]
        s = torch.stack([ds[i][0] for i in idx])
        t = torch.stack([ds[i][1] for i in idx])
        p = torch.stack([ds[i][2] for i in idx])
        out.append((s, t, p))
    return out


@torch.no_grad()
def eps_mse(model, diffusion, batches, noise, steps, device):
    """Mean epsilon-prediction MSE over the fixed batches, fixed noise, fixed t."""
    total, count = 0.0, 0
    for (s, t_img, p), eps, tt in zip(batches, noise, steps):
        s, t_img, p = s.to(device), t_img.to(device), p.to(device)
        eps, tt = eps.to(device), tt.to(device)
        x_t = diffusion.q_sample(t_img, tt, eps)
        pred = model(x_t, tt, src=s, pose=p)
        total += ((pred - eps) ** 2).mean().item()
        count += 1
    return total / count


def checkpoints():
    found = []
    for run, tag in RUNS:
        if not os.path.isdir(run):
            continue
        for name in sorted(os.listdir(run)):
            if not (name.startswith("ckpt_") and name.endswith(".pt")):
                continue
            path = os.path.join(run, name)
            # the step lives INSIDE the file; ckpt_final.pt is not the newest
            try:
                step = int(torch.load(path, map_location="cpu",
                                      weights_only=False)["step"])
            except Exception as exc:
                print(f"  skip {path}: {exc}")
                continue
            found.append((step, path, tag))
    # one entry per step, preferring the numbered file over ckpt_final.pt
    best = {}
    for step, path, tag in found:
        if step not in best or "final" in best[step][0]:
            best[step] = (path, tag)
    return sorted((s, p, t) for s, (p, t) in best.items())


def part_a(device):
    print("=" * 70)
    print("PART A  train vs held-out loss, measured identically at every step")
    print("=" * 70)
    cks = checkpoints()
    print(f"{len(cks)} checkpoints, steps {cks[0][0]:,} to {cks[-1][0]:,}\n")

    print(f"building {BATCHES} fixed batches of {BATCH} per split "
          f"(cap {MAX_ANGLE:.0f} deg) ...")
    tr = fixed_batches("train", seed=1000, n_batches=BATCHES, batch=BATCH)
    ho = fixed_batches("test", seed=2000, n_batches=BATCHES, batch=BATCH)

    # one noise draw and one timestep draw, reused for every checkpoint
    g = torch.Generator().manual_seed(12345)
    T = 1000
    noise = [torch.randn(BATCH, 3, 64, 64, generator=g) for _ in range(BATCHES)]
    steps = [torch.randint(0, T, (BATCH,), generator=g) for _ in range(BATCHES)]

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "val_curve.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "phase", "train_eps_mse", "heldout_eps_mse", "gap"])
        print(f"\n{'step':>8}  {'phase':<10} {'train':>9} {'held-out':>9} {'gap':>8}")
        for step, ckpt, tag in cks:
            model, diffusion, _ = load_model(ckpt, device)
            a = eps_mse(model, diffusion, tr, noise, steps, device)
            b = eps_mse(model, diffusion, ho, noise, steps, device)
            w.writerow([step, tag, f"{a:.6f}", f"{b:.6f}", f"{b - a:.6f}"])
            fh.flush()
            print(f"{step:>8,}  {tag:<10} {a:>9.5f} {b:>9.5f} {b - a:>+8.5f}")
            del model, diffusion
            torch.cuda.empty_cache()
    print(f"\nwrote {path}")
    print("A held-out curve that tracks the training curve means the model is")
    print("learning the mapping, not memorising 2,150 cars. A widening gap is")
    print("overfitting. Read the gap column, not the absolute values.")


def part_b(device):
    print()
    print("=" * 70)
    print("PART B  slim weights file for the repository")
    print("=" * 70)
    src = None
    for cand in ("runs/cars64_capped/ckpt_0150000.pt",
                 "runs/cars64_capped/ckpt_final.pt"):
        if os.path.exists(cand):
            src = cand
            break
    if src is None:
        print("no final checkpoint found, skipping")
        return

    ck = torch.load(src, map_location="cpu", weights_only=False)
    step, targs = int(ck["step"]), ck["args"]
    half = {k: (v.half() if v.is_floating_point() else v)
            for k, v in ck["ema"]["model"].items()}
    n_params = sum(v.numel() for v in half.values())

    os.makedirs(os.path.dirname(WEIGHTS_OUT), exist_ok=True)
    torch.save({"ema": {"model": half}, "args": targs, "step": step,
                "note": "EMA weights only, fp16. Inference-ready; "
                        "cannot resume training from this file."},
               WEIGHTS_OUT)
    mb = os.path.getsize(WEIGHTS_OUT) / 1e6
    print(f"source      {src}  ({os.path.getsize(src) / 1e6:.0f} MB)")
    print(f"wrote       {WEIGHTS_OUT}  ({mb:.1f} MB)")
    print(f"step        {step:,}   params {n_params:,}   config {targs['config']}")

    # prove it loads and gives the same predictions as the fat checkpoint
    print("\nverifying the slim file reproduces the full checkpoint ...")
    full, diffusion, _ = load_model(src, device)
    slim, _, _ = load_model(WEIGHTS_OUT, device)
    g = torch.Generator(device=device).manual_seed(7)
    x = torch.randn(4, 3, 64, 64, device=device, generator=g)
    s = torch.randn(4, 3, 64, 64, device=device, generator=g)
    p = torch.randn(4, 6, device=device, generator=g)
    t = torch.full((4,), 500, device=device, dtype=torch.long)
    with torch.no_grad():
        d = (full(x, t, src=s, pose=p) - slim(x, t, src=s, pose=p))
    print(f"  max |difference| in predicted noise: {d.abs().max().item():.2e}")
    print("  (nonzero only because fp16 rounds the weights; ~1e-3 is expected)")

    with open(os.path.join("weights", "README.md"), "w") as fh:
        fh.write(f"""# Trained weights

`nvs_diffusion_ema_fp16.pt` -- the model reported in the results, step
{step:,} of the 45-degree capped run, {n_params:,} parameters, {mb:.0f} MB.

It holds the EMA weights only, in fp16. A full training checkpoint is 610 MB
(live weights + EMA weights + two Adam moment buffers, all fp32); the extra
534 MB are only needed to resume training, and GitHub rejects files over
100 MB. Predictions match the full checkpoint to fp16 rounding.

## Use it

```
python sample.py --ckpt weights/nvs_diffusion_ema_fp16.pt --guidance 1.0 --steps 50
python eval_metrics.py --ckpt weights/nvs_diffusion_ema_fp16.pt --max-angle 45
python demo.py --ckpt weights/nvs_diffusion_ema_fp16.pt
```

`load_model` in `sample.py` reads it with no changes, because
`load_state_dict` casts fp16 back to fp32 as it copies.

## Not included

The Adam state, so training cannot be resumed from this file. Re-run
`train.py` from scratch to reproduce it; `config.json` in each `runs/` folder
records the exact flags used.
""")
    print(f"wrote weights/README.md")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {device}  torch {torch.__version__}")
    if device == "cuda":
        print(f"gpu    {torch.cuda.get_device_name(0)}\n")
    t0 = time.time()
    part_a(device)
    part_b(device)
    print(f"\ntotal {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
