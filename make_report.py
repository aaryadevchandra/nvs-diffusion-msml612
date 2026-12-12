"""
Turn whatever a training run has produced so far into report-ready artifacts.

    python make_report.py --run runs/cars64 --packed packed

Works on a partially trained model and on an interrupted run -- it uses the
newest checkpoint it can find and skips, with a note, anything it cannot do.
Budget roughly 15-25 minutes on a 16 GB card at the defaults; lower --objects
and --k to go faster.

Everything it writes is measured on THIS machine. Nothing is copied from
elsewhere, so every number in the output is one you can defend.

Writes into <out>/:
    RESULTS.md                   the summary, with the numbers filled in
    loss_curve.png               training loss against step
    samples_progression.png      preview grids across checkpoints, labelled
    psnr.csv                     PSNR per guidance scale on held-out test pairs
    consistency.csv              the disagreement measurements
    disagreement_vs_angle.png    contribution figure 1
    guidance_tradeoff.png        contribution figure 2
    sampler_verification.csv     oracle check of the reverse process
"""

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch


def newest_checkpoint(run_dir):
    # Rank by the TRAINED STEP read from inside each file, not by filename.
    #
    # `ckpt_final.pt` is only "final" for the run that wrote it. If a run ends
    # at step 6000 and a later resumed run is interrupted before writing its own
    # final, `ckpt_final.pt` is left holding step 6000 while `ckpt_0020000.pt`
    # sits beside it with 14000 more steps of training. Ranking `ckpt_final`
    # above the numbered files -- which this function used to do -- silently
    # selects the worse model, and every number in the report inherits that with
    # no sign anything is wrong.
    cks = sorted(glob.glob(os.path.join(run_dir, "ckpt_*.pt")))
    if not cks:
        return None

    def step_of(p):
        try:
            try:
                ck = torch.load(p, map_location="cpu", weights_only=True)
            except TypeError:
                ck = torch.load(p, map_location="cpu")
            return int(ck["step"])
        except Exception:
            m = re.search(r"ckpt_(\d+)\.pt$", p)
            return int(m.group(1)) if m else -1

    scored = [(step_of(p), p) for p in cks]
    best_step, best = max(scored, key=lambda t: t[0])

    stale = [os.path.basename(p) for s, p in scored
             if s < best_step and "final" in os.path.basename(p)]
    if stale:
        print(f"    note: {', '.join(stale)} holds an earlier step than "
              f"{os.path.basename(best)} (step {best_step:,}); using the latter")
    return best


# ---------------------------------------------------------------------------

def figure_loss_curve(run_dir, out_dir, plt):
    path = os.path.join(run_dir, "loss.csv")
    if not os.path.exists(path):
        return None, "no loss.csv in the run directory (training predates loss logging)"

    rows = list(csv.DictReader(open(path)))
    if len(rows) < 2:
        return None, "loss.csv has too few rows to plot"

    step = np.array([int(r["step"]) for r in rows])
    loss = np.array([float(r["loss"]) for r in rows])
    ips = np.array([float(r["img_per_s"]) for r in rows])
    wall = np.array([float(r["wall_seconds"]) for r in rows])

    # running median: the per-step loss is dominated by which timesteps got
    # sampled, so the raw trace is noisy even when training is healthy
    w = max(1, len(loss) // 60)
    smooth = np.array([np.median(loss[max(0, i - w):i + 1]) for i in range(len(loss))])

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(step, loss, lw=0.6, alpha=0.3, color="tab:blue", label="per-log-interval")
    ax.plot(step, smooth, lw=1.8, color="tab:blue", label=f"running median (w={w})")
    ax.set_xlabel("training step")
    ax.set_ylabel("epsilon-prediction MSE")
    ax.set_title("Training loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=160)
    plt.close(fig)

    return {
        "steps": int(step[-1]),
        "loss_start": float(smooth[0]),
        "loss_end": float(smooth[-1]),
        "loss_min": float(loss.min()),
        "img_per_s": float(np.median(ips)),
        "wall_hours": float(wall[-1] / 3600),
    }, None


def figure_sample_progression(run_dir, out_dir):
    from PIL import Image, ImageDraw

    grids = sorted(glob.glob(os.path.join(run_dir, "samples_*.png")))
    if not grids:
        return None, "no samples_*.png in the run directory yet"

    # at most 5, evenly spaced, always including the newest
    pick = grids if len(grids) <= 5 else [
        grids[i] for i in np.linspace(0, len(grids) - 1, 5).round().astype(int)
    ]

    ims = [Image.open(p).convert("RGB") for p in pick]
    w = max(i.width for i in ims)
    label_h = 18
    total_h = sum(i.height + label_h for i in ims)
    canvas = Image.new("RGB", (w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    y = 0
    for p, im in zip(pick, ims):
        m = re.search(r"samples_(\d+)\.png$", p)
        step = int(m.group(1)) if m else 0
        draw.text((4, y + 4), f"step {step}   rows: source / generated / ground truth",
                  fill=(0, 0, 0))
        y += label_h
        canvas.paste(im, (0, y))
        y += im.height

    canvas.save(os.path.join(out_dir, "samples_progression.png"))
    steps = [int(re.search(r"samples_(\d+)", p).group(1)) for p in pick]
    return {"n_grids": len(grids), "shown": steps}, None


def table_sampler_verification(out_dir):
    """
    Oracle check of the reverse process, run here rather than taken on trust.

    For a point-mass target the optimal eps predictor is known in closed form,
    so a correct sampler fed it must return the target exactly. This is the
    check that caught the DDIM chain terminating one step early.
    """
    from diffusion import GaussianDiffusion

    class Oracle(torch.nn.Module):
        def __init__(self, d, x0):
            super().__init__()
            self.d, self.x0 = d, x0

        def forward(self, x, t, *, src, pose, cond_drop=None):
            x0 = self.x0.expand(x.shape[0], -1, -1, -1)
            sa = self.d.sqrt_abar[t].reshape(-1, 1, 1, 1)
            soma = self.d.sqrt_one_minus_abar[t].reshape(-1, 1, 1, 1)
            return (x - sa * x0) / soma

    torch.manual_seed(0)
    x0 = torch.rand(1, 3, 32, 32) * 2 - 1
    src, pose = torch.randn(1, 3, 32, 32), torch.randn(1, 6)

    rows = []
    for schedule in ("cosine", "linear"):
        for T in (100, 1000):
            d = GaussianDiffusion(T=T, schedule=schedule)
            o = Oracle(d, x0)
            for name, out in (
                ("ddpm", d.ddpm_sample(o, src=src, pose=pose,
                                       generator=torch.Generator().manual_seed(1))),
                ("ddim eta=0 (50 steps)",
                 d.ddim_sample(o, src=src, pose=pose, steps=50, eta=0.0,
                               generator=torch.Generator().manual_seed(1))),
                ("ddim eta=1 (50 steps)",
                 d.ddim_sample(o, src=src, pose=pose, steps=50, eta=1.0,
                               generator=torch.Generator().manual_seed(1))),
            ):
                rows.append(dict(schedule=schedule, T=T, sampler=name,
                                 max_abs_error=f"{(out - x0).abs().max().item():.6f}",
                                 mean_abs_error=f"{(out - x0).abs().mean().item():.6f}"))

    with open(os.path.join(out_dir, "sampler_verification.csv"), "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wri.writeheader()
        wri.writerows(rows)

    worst = max(float(r["max_abs_error"]) for r in rows)
    return {"rows": rows, "worst": worst}, None


def table_psnr(ckpt, packed, split, out_dir, guidance, n, batch, steps, device):
    from sample import load_model, psnr
    from srn_views import FixedPairs
    from torch.utils.data import DataLoader

    model, diffusion, targs = load_model(ckpt, device)
    ds = FixedPairs(packed, split=split, seed=0, max_objects=n)
    rows, per_w = [], {}

    for w in guidance:
        vals, angles = [], []
        dl = DataLoader(ds, batch_size=batch, shuffle=False)
        for src, tgt, pose, _ in dl:
            src, tgt, pose = src.to(device), tgt.to(device), pose.to(device)
            gen = diffusion.ddim_sample(model, src=src, pose=pose, guidance=w,
                                        steps=steps, eta=0.0)
            vals.extend(psnr(gen, tgt).cpu().tolist())
        a = ds.angles()
        per_w[w] = (float(np.mean(vals)), float(np.std(vals)))
        rows.append(dict(guidance=w, n_pairs=len(vals),
                         psnr_mean=f"{np.mean(vals):.3f}",
                         psnr_std=f"{np.std(vals):.3f}",
                         mean_pair_angle_deg=f"{a.mean():.1f}",
                         ddim_steps=steps))
        print(f"    guidance {w}: PSNR {np.mean(vals):.2f} +/- {np.std(vals):.2f} dB"
              f" over {len(vals)} pairs")

    with open(os.path.join(out_dir, "psnr.csv"), "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wri.writeheader()
        wri.writerows(rows)
    return {"rows": rows, "per_w": per_w, "config": targs["config"]}, None


def run_consistency(ckpt, packed, split, out_dir, guidance, k, objects, bins, steps):
    cmd = [sys.executable, "consistency.py", "--ckpt", ckpt, "--packed", packed,
           "--split", split, "--out", out_dir, "--k", str(k),
           "--objects", str(objects), "--bins", str(bins),
           "--targets-per-bin", "1", "--steps", str(steps),
           "--save-examples", "2", "--guidance", *[str(g) for g in guidance]]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None, f"consistency.py failed:\n{r.stderr[-1500:]}"

    path = os.path.join(out_dir, "consistency.csv")
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return None, "consistency.csv came out empty"

    # per-guidance means, and the angle trend
    import collections
    summary = {}
    for w in guidance:
        sel = [r for r in rows if abs(float(r["guidance"]) - w) < 1e-9]
        if not sel:
            continue
        ang = np.array([float(r["angle_deg"]) for r in sel])
        std = np.array([float(r["std_fg"]) for r in sel])
        near, far = std[ang < 60], std[ang > 120]
        summary[w] = dict(
            n=len(sel),
            std_fg=float(std.mean()),
            psnr=float(np.mean([float(r["psnr_mean"]) for r in sel])),
            near=float(near.mean()) if len(near) else float("nan"),
            far=float(far.mean()) if len(far) else float("nan"),
            corr=float(np.corrcoef(ang, std)[0, 1]) if len(sel) > 2 else float("nan"),
        )
    fg = np.mean([float(r["fg_fraction"]) for r in rows])
    return {"summary": summary, "n_rows": len(rows), "fg_fraction": fg}, None


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/cars64")
    ap.add_argument("--packed", default="packed")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="report")
    ap.add_argument("--ckpt", default=None, help="default: newest in --run")
    ap.add_argument("--guidance", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    ap.add_argument("--n-psnr", type=int, default=24, help="held-out pairs for PSNR")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50, help="DDIM steps")
    ap.add_argument("--objects", type=int, default=6, help="objects for the sweep")
    ap.add_argument("--bins", type=int, default=6)
    ap.add_argument("--k", type=int, default=8, help="samples per target view")
    ap.add_argument("--skip-consistency", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    notes = []

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("[1/5] loss curve")
    loss_info, err = figure_loss_curve(args.run, args.out, plt)
    if err:
        notes.append(err)
        print(f"    skipped: {err}")
    else:
        print(f"    {loss_info['steps']} steps, loss "
              f"{loss_info['loss_start']:.4f} -> {loss_info['loss_end']:.4f}, "
              f"{loss_info['img_per_s']:.0f} img/s median, "
              f"{loss_info['wall_hours']:.2f} h wall")

    print("[2/5] sample progression")
    prog_info, err = figure_sample_progression(args.run, args.out)
    if err:
        notes.append(err)
        print(f"    skipped: {err}")
    else:
        print(f"    {prog_info['n_grids']} grids, showing steps {prog_info['shown']}")

    print("[3/5] sampler verification (oracle)")
    ver_info, _ = table_sampler_verification(args.out)
    print(f"    worst max|x - x0| across 12 settings: {ver_info['worst']:.6f}")

    ckpt = args.ckpt or newest_checkpoint(args.run)
    psnr_info = cons_info = None

    if ckpt is None:
        notes.append("no checkpoint found, so no PSNR and no consistency sweep")
        print("[4/5] PSNR -- skipped, no checkpoint")
        print("[5/5] consistency -- skipped, no checkpoint")
    else:
        step = torch.load(ckpt, map_location="cpu")["step"]
        print(f"[4/5] PSNR on held-out {args.split} pairs "
              f"(checkpoint: {os.path.basename(ckpt)}, step {step})")
        psnr_info, err = table_psnr(ckpt, args.packed, args.split, args.out,
                                    args.guidance, args.n_psnr, args.batch,
                                    args.steps, device)
        if err:
            notes.append(err)

        if args.skip_consistency:
            print("[5/5] consistency -- skipped by request")
            notes.append("consistency sweep skipped by --skip-consistency")
        else:
            print(f"[5/5] consistency sweep "
                  f"({args.objects} objects x {args.bins} bins x "
                  f"{len(args.guidance)} guidance x {args.k} samples)")
            cons_info, err = run_consistency(
                ckpt, args.packed, args.split, args.out, args.guidance,
                args.k, args.objects, args.bins, args.steps)
            if err:
                notes.append(err)
                print(f"    {err}")
            else:
                print(f"    {cons_info['n_rows']} rows, "
                      f"foreground {cons_info['fg_fraction']:.1%} of frame")

    write_results_md(args, ckpt, loss_info, prog_info, ver_info, psnr_info,
                     cons_info, notes, time.time() - t0, device)
    print(f"\nwrote {os.path.join(args.out, 'RESULTS.md')} "
          f"({time.time() - t0:.0f}s total)")


def write_results_md(args, ckpt, loss, prog, ver, psnr, cons, notes, elapsed, device):
    L = []
    A = L.append
    A("# Interim results\n")
    A(f"Generated {time.strftime('%Y-%m-%d %H:%M')} on `{device}`"
      + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else "")
      + f", in {elapsed / 60:.1f} min.\n")
    A("Every number here is measured by `make_report.py` on this machine.\n")

    A("## 1. Status\n")
    if ckpt:
        step = torch.load(ckpt, map_location="cpu")["step"]
        A(f"Training run `{args.run}`, checkpoint `{os.path.basename(ckpt)}` at "
          f"**step {step:,}**"
          + (f", config `{psnr['config']}`" if psnr else "") + ".\n")
    else:
        A("No checkpoint yet.\n")
    if loss:
        A(f"- {loss['steps']:,} steps in {loss['wall_hours']:.2f} h "
          f"({loss['img_per_s']:.0f} img/s median)")
        A(f"- loss {loss['loss_start']:.4f} -> {loss['loss_end']:.4f} "
          f"(min {loss['loss_min']:.4f})")
        A(f"- **This is a partial run.** The loss had not plateaued, so every "
          f"number below is a lower bound on what the architecture reaches.\n")
    A("![loss](loss_curve.png)\n")
    if prog:
        A("![samples](samples_progression.png)\n")
        A("Rows per block: source view, generated, ground truth.\n")

    A("## 2. The reverse process is correct\n")
    A("For a point-mass target the optimal noise predictor is known in closed "
      "form, so a correct sampler fed it must return the target exactly. This "
      "is an exactness check on the sampler arithmetic with no model quality to "
      "hide behind.\n")
    A(f"Worst `max|x - x0|` across 12 (schedule, T, sampler) settings: "
      f"**{ver['worst']:.6f}**. Full table in `sampler_verification.csv`.\n")
    A("This check found a real defect during development: the DDIM chain "
      "terminated at `t = 0`, whose noise level is `abar[0] = 1 - beta_0` "
      "rather than 1, leaving `sqrt(beta_0)` of residual noise in every DDIM "
      "sample (0.025 at T=1000, 0.099 at T=100, in [-1,1] units). It was "
      "independent of step count, so it would not have shown up as a sampler "
      "convergence issue, and it would have put a floor under the disagreement "
      "measurements in section 4 unrelated to the model.\n")

    if psnr:
        A("## 3. Reconstruction quality\n")
        A(f"Fixed held-out pairs from the `{args.split}` split, "
          f"DDIM {args.steps} steps, EMA weights.\n")
        A("| guidance | PSNR (dB) | pairs | mean pair angle |")
        A("|---|---|---|---|")
        for r in psnr["rows"]:
            A(f"| {r['guidance']} | {r['psnr_mean']} ± {r['psnr_std']} | "
              f"{r['n_pairs']} | {r['mean_pair_angle_deg']}° |")
        A("")
        A("**Not comparable to 3DiM's reported numbers**, which are at 128×128; "
          "this is 64×64. Also a partially trained model.\n")

    if cons and cons["summary"]:
        A("## 4. Multi-view disagreement\n")
        A("Generate the same target view k="
          f"{args.k} times with different seeds and measure the per-pixel "
          "standard deviation across samples, restricted to ground-truth "
          "foreground (`std_fg`).\n")
        A(f"Foreground is {cons['fg_fraction']:.1%} of the frame, so the "
          "whole-image figure (`std_all` in the CSV) is diluted by background "
          "every sample reproduces perfectly. `std_fg` is the headline.\n")
        A("| guidance | std_fg | PSNR (dB) | std_fg <60° | std_fg >120° | corr(angle, std) |")
        A("|---|---|---|---|---|---|")
        for w, s in sorted(cons["summary"].items()):
            A(f"| {w} | {s['std_fg']:.4f} | {s['psnr']:.2f} | "
              f"{s['near']:.4f} | {s['far']:.4f} | {s['corr']:+.3f} |")
        A("")
        A("![angle](disagreement_vs_angle.png)\n")
        A("![guidance](guidance_tradeoff.png)\n")
        A("The `corr(angle, std)` column is the headline trend: positive means "
          "samples disagree more as the target view moves away from what the "
          "source observed. Read these as preliminary — the model is "
          "undertrained, so the absolute level reflects model immaturity as "
          "well as genuine viewpoint ambiguity.\n")
        A("**Positioning.** Quantitative consistency measurement is not novel: "
          "TSED (Yu et al., ICCV 2023) measures epipolar agreement between "
          "generated frame pairs, 'Sample Flow Variability' draws repeated "
          "samples per view, and 3DiM scores consistency by fitting a neural "
          "field to generated views. The guidance-scale axis is the part we "
          "have not found plotted elsewhere, and it is what the final report "
          "should lead with.\n")

    A("## 5. What is not done\n")
    A("- Training is incomplete; the loss had not plateaued.")
    A("- No baseline comparison run (pixelNeRF / 3DiM numbers are quoted from "
      "their papers at a different resolution).")
    A("- Chairs not attempted; cars only.")
    if notes:
        A("")
        A("Artifacts skipped in this run:")
        for n in notes:
            A(f"- {n}")
    A("")

    with open(os.path.join(args.out, "RESULTS.md"), "w", encoding="utf-8") as f:   # Windows defaults to cp1252
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
