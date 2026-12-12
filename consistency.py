"""
The measurement this project is actually about: how much do independent samples
of the SAME novel view disagree with each other, and how does that disagreement
grow with angular distance from the source view?

    python consistency.py --ckpt runs/cars64/ckpt_final.pt --packed packed \
        --split test --out results/ --guidance 1.0 2.0 3.0 5.0 --k 10 --objects 20

Needs fixed source and target views, which PackedDataset cannot give (it
redraws a pair every call), so it goes through PackedViews in srn_views.py.

Why this is not just another PSNR table: PSNR, SSIM and LPIPS each compare one
generated view against one reference, so none of them can say whether two
generated views of the same object could be placed on a single 3D surface.
This asks how much the model disagrees with ITSELF, which is the quantity that
decides whether the outputs are usable for downstream reconstruction.

Two numbers per (object, target view, guidance):
  * `std_all`  mean per-pixel standard deviation over k samples, whole image
  * `std_fg`   the same, restricted to foreground pixels of the ground truth

Report `std_fg` as the headline. SRN cars are composited on white, and every
sample reproduces that background perfectly, so `std_all` is diluted by a large
constant region and understates the effect -- roughly two thirds of a 64x64 car
frame is background, which flattens the curve by about that factor.

HONEST POSITIONING
------------------
Quantitative multi-view consistency measurement is NOT new, and the writeup
should not claim it is. TSED (Yu et al., ICCV 2023) measures epipolar agreement
between generated frame pairs; 'Sample Flow Variability' draws repeated samples
per view and measures variability, which is mechanically what the std columns
below compute; 3DiM introduced its own 3D consistency scoring by fitting a
neural field to generated views. Pose-stratified evaluation is also standard in
recent sparse-view work.

The part no prior work appears to plot is disagreement against GUIDANCE SCALE.
Lead the writeup with the --guidance sweep and present the angular axis as an
adaptation of existing practice, not an invention.
"""

import argparse
import csv
import os

import numpy as np
import torch

from sample import load_model, psnr
from srn_views import PackedViews


@torch.no_grad()
def draw_samples(model, diffusion, src, pose, k, guidance, sampler, steps, eta,
                 device, seed=0):
    """
    Generate k independent samples of one target view.

    All k go through the network in a single batch, each from its own initial
    latent. With DDIM at eta=0 the initial latent is the only source of
    randomness, which is the right notion of 'an independent sample' -- but it
    means numbers are not comparable across samplers, so keep the sampler fixed
    for a whole sweep.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    src_k = src.expand(k, -1, -1, -1).contiguous()
    pose_k = pose.expand(k, -1).contiguous()

    if sampler == "ddim":
        return diffusion.ddim_sample(model, src=src_k, pose=pose_k,
                                     guidance=guidance, steps=steps, eta=eta,
                                     generator=gen)
    return diffusion.ddpm_sample(model, src=src_k, pose=pose_k,
                                 guidance=guidance, generator=gen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--packed", default="packed")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results")
    ap.add_argument("--guidance", type=float, nargs="+", default=[1.0, 2.0, 3.0, 5.0])
    ap.add_argument("--k", type=int, default=10, help="samples per target view")
    ap.add_argument("--objects", type=int, default=20)
    ap.add_argument("--src-view", type=int, default=0,
                    help="slot of the source view, held fixed for every object")
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--targets-per-bin", type=int, default=2)
    ap.add_argument("--sampler", default="ddim", choices=["ddim", "ddpm"])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--fg-threshold", type=float, default=0.95,
                    help="pixels with every channel above this (in [-1,1]) are background")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-examples", type=int, default=3,
                    help="write sample strips for this many objects")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    model, diffusion, _ = load_model(args.ckpt, device)

    views = PackedViews(args.packed, split=args.split)
    print(f"{views.n_objects} cars, {views.n_views} views each in '{args.split}'")
    n_obj = min(args.objects, views.n_objects)
    rng = np.random.default_rng(args.seed)

    total = n_obj * args.bins * args.targets_per_bin * len(args.guidance)
    print(f"up to {total} measurements of {args.k} samples each "
          f"= {total * args.k} generations")

    rows = []
    csv_path = os.path.join(args.out, "consistency.csv")

    for oi in range(n_obj):
        sv = min(args.src_view, views.n_views - 1)
        src = views.image(oi, sv)[None].to(device)

        for lo, hi, idx in views.bin_by_angle(oi, sv, args.bins):
            if len(idx) == 0:
                continue
            chosen = rng.choice(idx, size=min(args.targets_per_bin, len(idx)),
                                replace=False)

            for tv in chosen:
                tv = int(tv)
                tgt = views.image(oi, tv)[None].to(device)
                pose = views.pose_cond(oi, sv, tv)[None].to(device)
                angle = views.angle_deg(oi, sv, tv)

                # foreground mask from the ground truth
                fg = (tgt < args.fg_threshold).any(dim=1, keepdim=True)
                fg_frac = fg.float().mean().item()

                for w in args.guidance:
                    samples = draw_samples(
                        model, diffusion, src, pose, args.k, w, args.sampler,
                        args.steps, args.eta, device,
                        seed=args.seed + 1000 * oi + tv,
                    )                                      # (k,3,64,64)

                    std_map = samples.std(dim=0, unbiased=True)
                    std_all = std_map.mean().item()
                    std_fg = (
                        (std_map * fg[0]).sum() / (fg[0].sum() * 3 + 1e-8)
                    ).item()

                    p = psnr(samples, tgt.expand(args.k, -1, -1, -1))

                    rows.append(dict(
                        object=views.object_ids[oi], obj_index=oi,
                        src_view=views.view_name(oi, sv),
                        tgt_view=views.view_name(oi, tv),
                        src_slot=sv, tgt_slot=tv,
                        angle_deg=round(angle, 3), bin_lo=lo, bin_hi=hi,
                        guidance=w, k=args.k,
                        sampler=args.sampler, steps=args.steps, eta=args.eta,
                        std_all=std_all, std_fg=std_fg, fg_fraction=fg_frac,
                        psnr_mean=p.mean().item(), psnr_best=p.max().item(),
                        psnr_of_mean_sample=psnr(samples.mean(0, keepdim=True),
                                                 tgt).item(),
                    ))

                    if oi < args.save_examples and w == args.guidance[0]:
                        from train import save_grid
                        save_grid(
                            os.path.join(
                                args.out,
                                f"spread_obj{oi}_tgt{tv}_a{angle:.0f}_w{w}.png",
                            ),
                            [samples, tgt.expand(args.k, -1, -1, -1)],
                            nrow=args.k,
                        )

        print(f"car {oi + 1}/{n_obj} done ({len(rows)} rows)")
        with open(csv_path, "w", newline="") as f:
            wri = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wri.writeheader()
            wri.writerows(rows)

    print(f"\nwrote {csv_path} ({len(rows)} rows)")
    summarise(rows, args.out)


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

def summarise(rows, out_dir):
    """Two figures: disagreement vs angle (per guidance), and the guidance trade-off."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; CSV written, plots skipped")
        return

    import collections

    by_w = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        key = (r["bin_lo"] + r["bin_hi"]) / 2
        by_w[r["guidance"]][key].append((r["std_fg"], r["psnr_mean"]))

    # --- figure 1: disagreement against angular distance ---
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for w in sorted(by_w):
        xs = sorted(by_w[w])
        ys = [np.mean([v[0] for v in by_w[w][x]]) for x in xs]
        es = [np.std([v[0] for v in by_w[w][x]]) for x in xs]
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=f"w = {w}")
    ax.set_xlabel("angular distance from source view (degrees)")
    ax.set_ylabel("mean per-pixel std over samples (foreground)")
    ax.set_title("Sample disagreement vs. angular distance from source")
    ax.legend(title="guidance")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "disagreement_vs_angle.png"), dpi=160)

    # --- figure 2: the guidance trade-off ---
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ws = sorted(by_w)
    cons = [np.mean([v[0] for xs in by_w[w].values() for v in xs]) for w in ws]
    qual = [np.mean([v[1] for xs in by_w[w].values() for v in xs]) for w in ws]
    ax.plot(ws, cons, marker="o", color="tab:blue", label="disagreement (std, fg)")
    ax.set_xlabel("classifier-free guidance scale")
    ax.set_ylabel("disagreement", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax2 = ax.twinx()
    ax2.plot(ws, qual, marker="s", color="tab:red", label="PSNR (dB)")
    ax2.set_ylabel("PSNR (dB)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax.set_title("Disagreement and PSNR vs. guidance scale")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "guidance_tradeoff.png"), dpi=160)

    print("wrote disagreement_vs_angle.png and guidance_tradeoff.png")
    print("\npixelNeRF's line on figure 1 is identically zero by construction -- "
          "it renders every view from one radiance field, so repeated sampling "
          "cannot disagree. That bounds the axis; it is not a measurement.")


if __name__ == "__main__":
    main()
