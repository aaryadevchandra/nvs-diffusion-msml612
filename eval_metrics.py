"""
PSNR, SSIM and LPIPS for the model and every trivial baseline, on one fixed set
of held-out pairs.

    python eval_metrics.py --ckpt runs/cars64_capped/ckpt_final.pt --max-angle 45

Why all three: PSNR rewards blur. On this data "that car's mean view" -- the
per-pixel average of all 251 views of the target car, a featureless blob --
scores within 0.2 dB of the model. Any metric that cannot separate those two is
not measuring view synthesis. SSIM is partly structural; LPIPS is a learned
perceptual distance and is the one that separates sharp-and-roughly-right from
blurry-and-average.

This is also the fairer metric for a diffusion model, which samples from
p(x|cond) rather than returning the conditional mean. 3DiM makes the same
argument: it reports a LOWER PSNR than pixelNeRF (21.01 vs 23.17) while arguing
better perceptual quality.

Baselines are computed on exactly the same pairs with exactly the same code
path, so the comparison is internally valid even though the absolute numbers
are not comparable to published 128x128 results.
"""

import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from sample import load_model
from srn_views import FixedPairs, PackedViews


# ---------------------------------------------------------------- metrics

def psnr(a, b):
    """a, b in [-1, 1], NCHW. Per-item dB."""
    a01, b01 = (a + 1) / 2, (b + 1) / 2
    mse = ((a01 - b01) ** 2).flatten(1).mean(1).clamp(min=1e-10)
    return -10 * torch.log10(mse)


def _gauss(win, sigma, device):
    c = torch.arange(win, dtype=torch.float32, device=device) - (win - 1) / 2
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2))
    return (g / g.sum())


def ssim(a, b, win=11, sigma=1.5):
    """Standard Gaussian-window SSIM on [-1,1] images, averaged over channels."""
    a01, b01 = (a + 1) / 2, (b + 1) / 2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    C = a01.shape[1]
    g = _gauss(win, sigma, a01.device)
    k = (g[:, None] @ g[None, :]).expand(C, 1, win, win).contiguous()
    p = win // 2

    def f(x):
        return F.conv2d(F.pad(x, (p,) * 4, mode="reflect"), k, groups=C)

    mu_a, mu_b = f(a01), f(b01)
    mu_a2, mu_b2, mu_ab = mu_a ** 2, mu_b ** 2, mu_a * mu_b
    sa = f(a01 * a01) - mu_a2
    sb = f(b01 * b01) - mu_b2
    sab = f(a01 * b01) - mu_ab
    s = ((2 * mu_ab + C1) * (2 * sab + C2)) / ((mu_a2 + mu_b2 + C1) * (sa + sb + C2))
    return s.flatten(1).mean(1)


# ---------------------------------------------------------------- sampling

@torch.no_grad()
def ddim(diffusion, model, x, src, pose, guidance, steps):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--packed", default="packed")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-angle", type=float, default=None)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--guidance", type=float, nargs="+", default=[1.0, 1.25, 1.5])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="metrics")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    model, diffusion, targs = load_model(args.ckpt, device)
    step = torch.load(args.ckpt, map_location="cpu")["step"]

    ds = FixedPairs(args.packed, split=args.split, seed=args.seed,
                    max_objects=args.n, max_angle=args.max_angle)
    src = torch.stack([ds[i][0] for i in range(len(ds))]).to(device)
    tgt = torch.stack([ds[i][1] for i in range(len(ds))]).to(device)
    pose = torch.stack([ds[i][2] for i in range(len(ds))]).to(device)
    ang = ds.angles()
    print(f"checkpoint step {step:,}   {len(ds)} pairs   "
          f"{ang.min():.0f}-{ang.max():.0f} deg (median {np.median(ang):.0f})")

    # LPIPS is optional: report it when installed, say so when not
    lp = None
    try:
        import lpips as _l
        lp = _l.LPIPS(net="alex").to(device).eval()
        print("LPIPS: alexnet backbone\n")
    except Exception as e:
        print(f"LPIPS unavailable ({type(e).__name__}); "
              f"install with: pip install lpips\n")

    @torch.no_grad()
    def lpips_of(a, b):
        if lp is None:
            return None
        return lp(a, b).flatten()

    # ---- baselines, on the same pairs ----
    views = PackedViews(args.packed, split=args.split)
    obj_mean = torch.stack([
        torch.from_numpy(
            (np.asarray(views.images[ds.pairs[i][0]], dtype=np.float32) / 127.5 - 1.0
             ).mean(0).transpose(2, 0, 1))
        for i in range(len(ds))
    ]).to(device)

    flat = np.stack([views.image(o, v).numpy()
                     for o in range(0, views.n_objects, 4)
                     for v in range(0, views.n_views, 25)])
    test_mean = torch.from_numpy(flat.mean(0))[None].expand_as(tgt).to(device)
    white = torch.ones_like(tgt)
    blur = F.avg_pool2d(F.pad(src, (1, 1, 1, 1), mode="replicate"), 3, stride=1)

    preds = {
        "copy source view": src,
        "that car's mean view": obj_mean,
        "test-set mean image": test_mean,
        "blurred source (3x3)": blur,
        "all-white image": white,
    }

    g = torch.Generator(device=device).manual_seed(args.seed)
    latent = torch.randn(src.shape[0], 3, 64, 64, device=device, generator=g)
    for w in args.guidance:
        preds[f"MODEL (step {step//1000}k, w={w})"] = ddim(
            diffusion, model, latent.clone(), src, pose, w, args.steps)

    # ---- table ----
    rows = []
    for name, p in preds.items():
        pv = psnr(p, tgt)
        sv = ssim(p, tgt)
        lv = lpips_of(p, tgt)
        rows.append(dict(
            prediction=name,
            psnr=round(pv.mean().item(), 3), psnr_std=round(pv.std().item(), 3),
            ssim=round(sv.mean().item(), 4),
            lpips=(round(lv.mean().item(), 4) if lv is not None else ""),
            n=len(ds)))

    hdr = f"{'prediction':30s} {'PSNR':>7s} {'SSIM':>7s} {'LPIPS':>8s}"
    print(hdr); print("-" * len(hdr))
    for r in sorted(rows, key=lambda r: -r["psnr"]):
        lp_s = f"{r['lpips']:>8}" if r["lpips"] != "" else f"{'n/a':>8}"
        print(f"{r['prediction']:30s} {r['psnr']:7.2f} {r['ssim']:7.4f} {lp_s}")
    print("-" * len(hdr))
    print("PSNR/SSIM: higher is better.  LPIPS: LOWER is better.")

    path = os.path.join(args.out, "metrics.csv")
    with open(path, "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wri.writeheader(); wri.writerows(rows)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
