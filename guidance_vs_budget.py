"""
How does the optimal classifier-free guidance scale change over training?

    python guidance_vs_budget.py --run runs/cars64 --packed packed --out gvb

Published CFG ablations sweep the guidance scale on a CONVERGED model. The
scale is then reported as a property of the method. This script asks whether it
is instead a property of the training budget.

The mechanism under test: with cond_drop_prob = p, the unconditional branch
receives only a fraction p of the training signal that the conditional branch
gets. Early in training eps_uncond is therefore a poor estimate, and

    eps = eps_uncond + w * (eps_cond - eps_uncond)

extrapolates AWAY from a bad prediction. If that is right, the optimal w should
start at 1.0 (no guidance) and rise only once the unconditional branch catches
up.

'Bridging the Gap' (arXiv 2311.00938, Sec 3.2) raises this possibility -- it
says a w=2 failure "could be due to" poor unconditional performance -- but does
not measure it. This measures it.

Two quantities per checkpoint:

  QUALITY   PSNR against the true target view, over a sweep of w, on FIXED test
            pairs with a FIXED initial latent so the only variable is w.

  MECHANISM eps-prediction MSE of the unconditional branch (condition dropped)
            against the conditional branch, on real data. This is what the
            argument above actually rests on, so it is measured rather than
            assumed.

Outputs guidance_vs_budget.csv and two figures.
"""

import argparse
import csv
import glob
import os
import re

import numpy as np
import torch

from sample import load_model, psnr
from srn_views import FixedPairs


@torch.no_grad()
def ddim_fixed_latent(diffusion, model, x, src, pose, guidance, steps):
    """DDIM from a GIVEN latent, so w is the only thing that varies."""
    B = x.shape[0]
    times = torch.linspace(diffusion.T - 1, 0, steps + 1).round().long().tolist() + [-1]
    for t_cur, t_next in zip(times[:-1], times[1:]):
        t = torch.full((B,), t_cur, device=x.device, dtype=torch.long)
        eps = diffusion._eps_with_guidance(model, x, t, src, pose, guidance)
        x0 = diffusion.predict_x0(x, t, eps).clamp(-1, 1)
        a = (diffusion.abar[t_next] if t_next >= 0
             else torch.tensor(1.0, device=x.device))
        x = a.sqrt() * x0 + (1 - a).clamp(min=0).sqrt() * eps
    return x.clamp(-1, 1)


@torch.no_grad()
def branch_quality(diffusion, model, src, tgt, pose, device, n_t=12, seed=0):
    """
    eps-MSE of the conditional and unconditional branches on real data.

    Same noise and same timesteps for both, so the gap is attributable to the
    condition rather than to sampling luck.
    """
    B = src.shape[0]
    cond_mse, uncond_mse = [], []
    for i in range(n_t):
        t_val = int((i + 0.5) / n_t * diffusion.T)
        t = torch.full((B,), t_val, device=device, dtype=torch.long)
        g = torch.Generator(device=device).manual_seed(seed + i)
        eps = torch.randn(tgt.shape, device=device, generator=g)
        xt = diffusion.q_sample(tgt, t, eps)
        no_drop = torch.zeros(B, dtype=torch.bool, device=device)
        drop = torch.ones(B, dtype=torch.bool, device=device)
        cond_mse.append(((model(xt, t, src=src, pose=pose, cond_drop=no_drop)
                          - eps) ** 2).mean().item())
        uncond_mse.append(((model(xt, t, src=src, pose=pose, cond_drop=drop)
                            - eps) ** 2).mean().item())
    return float(np.mean(cond_mse)), float(np.mean(uncond_mse))


def checkpoints(run_dir, max_n):
    cks = sorted(glob.glob(os.path.join(run_dir, "ckpt_*.pt")))
    out = []
    for p in cks:
        m = re.search(r"ckpt_(\d+)\.pt$", p)
        if m:
            out.append((int(m.group(1)), p))
    out.sort()
    if len(out) > max_n:                      # keep the ends, thin the middle
        idx = np.linspace(0, len(out) - 1, max_n).round().astype(int)
        out = [out[i] for i in sorted(set(idx))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/cars64")
    ap.add_argument("--packed", default="packed")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="gvb")
    ap.add_argument("--guidance", type=float, nargs="+",
                    default=[1.0, 1.25, 1.5, 2.0, 3.0, 5.0])
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--max-ckpts", type=int, default=9)
    ap.add_argument("--max-angle", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    cks = checkpoints(args.run, args.max_ckpts)
    if not cks:
        raise SystemExit(f"no checkpoints in {args.run}")
    print(f"{len(cks)} checkpoints: {[s for s, _ in cks]}")

    ds = FixedPairs(args.packed, split=args.split, seed=args.seed,
                    max_objects=args.pairs, max_angle=args.max_angle)
    src = torch.stack([ds[i][0] for i in range(len(ds))]).to(device)
    tgt = torch.stack([ds[i][1] for i in range(len(ds))]).to(device)
    pose = torch.stack([ds[i][2] for i in range(len(ds))]).to(device)
    base = psnr(src, tgt).mean().item()
    print(f"{len(ds)} fixed pairs, copy-source baseline {base:.2f} dB\n")

    g = torch.Generator(device=device).manual_seed(args.seed)
    latent = torch.randn(src.shape[0], 3, 64, 64, device=device, generator=g)

    rows = []
    for step, path in cks:
        model, diffusion, _ = load_model(path, device)
        c_mse, u_mse = branch_quality(diffusion, model, src, tgt, pose, device)
        line = f"step {step:>6,}  uncond/cond eps-MSE {u_mse / c_mse:5.2f}x  "
        best_w, best_p = None, -1e9
        for w in args.guidance:
            out = ddim_fixed_latent(diffusion, model, latent.clone(), src, pose,
                                    w, args.steps)
            p = psnr(out, tgt).mean().item()
            rows.append(dict(step=step, guidance=w, psnr=round(p, 4),
                             cond_eps_mse=round(c_mse, 6),
                             uncond_eps_mse=round(u_mse, 6),
                             uncond_over_cond=round(u_mse / c_mse, 4),
                             copy_source_psnr=round(base, 4)))
            if p > best_p:
                best_w, best_p = w, p
            line += f"w{w}={p:.2f} "
        print(line + f" -> best w={best_w}")
        del model
        torch.cuda.empty_cache() if device == "cuda" else None

    path = os.path.join(args.out, "guidance_vs_budget.csv")
    with open(path, "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wri.writeheader()
        wri.writerows(rows)
    print(f"\nwrote {path}")
    plot(rows, args.out, base)


def plot(rows, out_dir, base):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing; CSV written, plots skipped")
        return

    steps = sorted({r["step"] for r in rows})
    ws = sorted({r["guidance"] for r in rows})

    # --- figure 1: PSNR vs guidance, one curve per checkpoint ---
    fig, ax = plt.subplots(figsize=(7, 4.4))
    cmap = plt.get_cmap("viridis")
    for i, s in enumerate(steps):
        ys = [next(r["psnr"] for r in rows if r["step"] == s and r["guidance"] == w)
              for w in ws]
        ax.plot(ws, ys, marker="o", color=cmap(i / max(1, len(steps) - 1)),
                label=f"{s // 1000}k")
    ax.axhline(base, ls="--", c="0.4", lw=1)
    ax.annotate("copy the source view", (ws[-1], base), fontsize=8,
                va="bottom", ha="right", color="0.35")
    ax.set_xlabel("classifier-free guidance scale w")
    ax.set_ylabel("PSNR vs true target view (dB)")
    ax.set_title("Guidance helps only once the unconditional branch is trained")
    ax.legend(title="training step", fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "psnr_vs_guidance_by_step.png"), dpi=160)
    plt.close(fig)

    # --- figure 2: optimal w and the mechanism, against training step ---
    best_w, uoc = [], []
    for s in steps:
        sub = [r for r in rows if r["step"] == s]
        best_w.append(max(sub, key=lambda r: r["psnr"])["guidance"])
        uoc.append(sub[0]["uncond_over_cond"])

    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(steps, best_w, marker="o", color="tab:blue")
    ax.set_xlabel("training step")
    ax.set_ylabel("guidance scale with best PSNR", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(steps, uoc, marker="s", color="tab:red")
    ax2.set_ylabel("unconditional / conditional eps-MSE", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax.set_title("Optimal guidance tracks the unconditional branch's quality")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "optimal_guidance_vs_step.png"), dpi=160)
    plt.close(fig)
    print("wrote psnr_vs_guidance_by_step.png and optimal_guidance_vs_step.png")


if __name__ == "__main__":
    main()
