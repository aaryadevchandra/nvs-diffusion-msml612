"""
PSNR, SSIM and LPIPS on thousands of held-out pairs, not 24.

    python eval_metrics_large.py --pairs-per-object 25

eval_metrics.py draws ONE pair per object and caps at 24 objects, which was
enough to establish the ordering but leaves every mean with a wide error bar.
This draws `pairs_per_object` pairs from each of the 100 held-out cars and
batches the sampling, so 2,500 pairs cost about ten minutes instead of
overflowing GPU memory.

Same metric code, same baselines, same angle cap. The only thing that changes
is how many pairs the means are taken over -- and a standard error, so the
margins can be read as real or not.
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from eval_metrics import ddim, psnr, ssim
from sample import load_model
from srn_views import FixedPairs, PackedViews


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="weights/nvs_diffusion_ema_fp16.pt")
    ap.add_argument("--packed", default="packed")
    ap.add_argument("--split", default="test")
    ap.add_argument("--pairs-per-object", type=int, default=25)
    ap.add_argument("--max-angle", type=float, default=45.0)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=125)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="report/metrics_large.csv")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, diffusion, _ = load_model(args.ckpt, device)
    step = torch.load(args.ckpt, map_location="cpu", weights_only=False)["step"]

    ds = FixedPairs(args.packed, split=args.split, seed=args.seed,
                    pairs_per_object=args.pairs_per_object,
                    max_angle=args.max_angle)
    ang = ds.angles()
    print(f"checkpoint step {step:,}   {len(ds):,} pairs from "
          f"{len({o for o, _, _ in ds.pairs})} held-out cars")
    print(f"{ang.min():.0f}-{ang.max():.0f} deg, median {np.median(ang):.0f}   "
          f"DDIM {args.steps}, guidance {args.guidance}\n", flush=True)

    try:
        import lpips as _l
        lp = _l.LPIPS(net="alex").to(device).eval()
        print("LPIPS: alexnet backbone\n", flush=True)
    except Exception as e:
        lp = None
        print(f"LPIPS unavailable ({type(e).__name__})\n", flush=True)

    views = PackedViews(args.packed, split=args.split)
    # one mean view per object, reused by every pair of that object
    obj_mean = {}
    for o in sorted({p[0] for p in ds.pairs}):
        obj_mean[o] = torch.stack([views.image(o, v)
                                   for v in range(views.n_views)]).mean(0)
    test_mean = torch.stack(list(obj_mean.values())).mean(0)

    names = ["MODEL", "copy source view", "that car's mean view",
             "test-set mean image", "blurred source (3x3)", "all-white image"]
    acc = {n: {"psnr": [], "ssim": [], "lpips": []} for n in names}

    g = torch.Generator(device=device).manual_seed(args.seed)
    t0 = time.time()
    for i in range(0, len(ds), args.batch):
        idx = range(i, min(i + args.batch, len(ds)))
        src = torch.stack([ds[j][0] for j in idx]).to(device)
        tgt = torch.stack([ds[j][1] for j in idx]).to(device)
        pose = torch.stack([ds[j][2] for j in idx]).to(device)
        B = src.shape[0]

        x = torch.randn(B, 3, 64, 64, device=device, generator=g)
        out = ddim(diffusion, model, x, src, pose, args.guidance, args.steps)

        preds = {
            "MODEL": out,
            "copy source view": src,
            "that car's mean view": torch.stack(
                [obj_mean[ds.pairs[j][0]] for j in idx]).to(device),
            "test-set mean image": test_mean[None].expand_as(tgt).to(device),
            "blurred source (3x3)": F.avg_pool2d(
                F.pad(src, (1, 1, 1, 1), mode="replicate"), 3, stride=1),
            "all-white image": torch.ones_like(tgt),
        }
        for n, p in preds.items():
            acc[n]["psnr"].append(psnr(p, tgt).cpu())
            acc[n]["ssim"].append(ssim(p, tgt).cpu())
            if lp is not None:
                with torch.no_grad():
                    acc[n]["lpips"].append(lp(p, tgt).flatten().cpu())

        done = i + B
        rate = done / (time.time() - t0)
        print(f"  {done:>5,}/{len(ds):,}   {rate:5.1f} pairs/s   "
              f"eta {(len(ds) - done) / max(rate, 1e-9) / 60:5.1f} min", flush=True)

    def stat(v):
        v = torch.cat(v).double()
        return v.mean().item(), (v.std() / np.sqrt(len(v))).item()

    rows = []
    for n in names:
        label = f"ours ({step // 1000}k, w={args.guidance})" if n == "MODEL" else n
        pm, pe = stat(acc[n]["psnr"])
        sm, se = stat(acc[n]["ssim"])
        if lp is not None:
            lm, le = stat(acc[n]["lpips"])
        else:
            lm = le = float("nan")
        rows.append((label, pm, pe, sm, se, lm, le))

    print(f"\n{'prediction':<26}{'PSNR':>16}{'SSIM':>16}{'LPIPS':>16}")
    print("-" * 74)
    for label, pm, pe, sm, se, lm, le in rows:
        print(f"{label:<26}{pm:8.2f} ±{pe:<6.2f}{sm:8.3f} ±{se:<6.3f}"
              f"{lm:8.3f} ±{le:<6.3f}")
    print("-" * 74)
    print(f"{len(ds):,} pairs from {len(obj_mean)} held-out cars  ·  "
          f"± is the standard error of the mean")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        fh.write("prediction,psnr,psnr_se,ssim,ssim_se,lpips,lpips_se,n_pairs\n")
        for label, pm, pe, sm, se, lm, le in rows:
            fh.write(f'"{label}",{pm:.4f},{pe:.4f},{sm:.5f},{se:.5f},'
                     f'{lm:.5f},{le:.5f},{len(ds)}\n')
    print(f"\nwrote {args.out}")
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
