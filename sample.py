"""
Generate novel views from a trained checkpoint.

    python sample.py --ckpt runs/cars64/ckpt_final.pt --packed packed \
        --split test --out samples/ --guidance 2.0

Uses fixed view pairs, so re-running on a later checkpoint produces the same
cars and the same target views and the grids are directly comparable.
Sampling always uses the EMA weights.
"""

import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from diffusion import GaussianDiffusion
from srn_views import FixedPairs, verify_batch
from train import save_grid
from unet import CONFIGS, PoseConditionedUNet

IMAGE_SIZE = 64   # fixed by the packing format


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device)
    targs = ck["args"]
    model = PoseConditionedUNet(
        **CONFIGS[targs["config"]], image_size=IMAGE_SIZE, dropout=0.0
    ).to(device)
    # the EMA copy, not the live weights -- see ema.py
    model.load_state_dict(ck["ema"]["model"])
    model.eval()
    diffusion = GaussianDiffusion(
        T=targs["timesteps"], schedule=targs["schedule"]
    ).to(device)
    return model, diffusion, targs


def psnr(a, b):
    """a, b in [-1, 1]. Returns dB per item."""
    a01, b01 = (a + 1) / 2, (b + 1) / 2
    mse = ((a01 - b01) ** 2).flatten(1).mean(1).clamp(min=1e-10)
    return -10 * torch.log10(mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--packed", default="packed")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="samples")
    ap.add_argument("--n", type=int, default=32, help="how many view pairs")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--guidance", type=float, default=1.0,
                    help="1.0 means no guidance. Higher only helps once the "
                         "unconditional branch is well trained; measured at "
                         "step 55k, w=2.0 cost 2.6 dB against w=1.0.")
    ap.add_argument("--sampler", default="ddim", choices=["ddim", "ddpm"])
    ap.add_argument("--steps", type=int, default=100, help="DDIM steps")
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-angle", type=float, default=None,
                    help="cap evaluation-pair separation; pass the same cap "
                         "the model was trained with")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    model, diffusion, targs = load_model(args.ckpt, device)
    print(f"checkpoint step {torch.load(args.ckpt, map_location='cpu')['step']}, "
          f"config '{targs['config']}'")

    ds = FixedPairs(args.packed, split=args.split, seed=args.seed,
                    max_objects=args.n, max_angle=args.max_angle)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False)
    a = ds.angles()
    print(f"{len(ds)} fixed pairs, separation {a.min():.0f}-{a.max():.0f} deg "
          f"(median {np.median(a):.0f})"
          + (f", capped at {args.max_angle:.0f}" if args.max_angle else ""))

    all_psnr, done = [], 0
    for bi, (src, tgt, pose, obj) in enumerate(dl):
        if done >= args.n:
            break
        if bi == 0:
            verify_batch(src, tgt, pose)
        src, tgt, pose = src.to(device), tgt.to(device), pose.to(device)

        if args.sampler == "ddim":
            gen = diffusion.ddim_sample(
                model, src=src, pose=pose, guidance=args.guidance,
                steps=args.steps, eta=args.eta, progress=True,
            )
        else:
            gen = diffusion.ddpm_sample(
                model, src=src, pose=pose, guidance=args.guidance, progress=True,
            )

        p = psnr(gen, tgt)
        all_psnr.append(p.cpu())
        save_grid(os.path.join(args.out, f"grid_{bi:03d}_w{args.guidance}.png"),
                  [src, gen, tgt], nrow=src.shape[0])
        print(f"batch {bi}: PSNR {p.mean():.2f} dB")
        done += src.shape[0]

    allp = torch.cat(all_psnr)
    print(f"\n{done} views, guidance {args.guidance}: "
          f"PSNR {allp.mean():.2f} +/- {allp.std():.2f} dB")
    print("Note: not comparable to 3DiM's reported numbers, which are at 128x128.")


if __name__ == "__main__":
    main()
