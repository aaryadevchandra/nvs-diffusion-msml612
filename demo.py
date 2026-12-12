"""
Live demo: generate a novel view of an unseen car, on screen, step by step.

    python demo.py --ckpt weights/nvs_diffusion_ema_fp16.pt

Press ENTER for the next car, 'q' to quit. Nothing is trained here -- these are
the shipped weights running inference on the held-out test split, 100 cars no
gradient has ever touched.

WHAT THE WINDOW SHOWS

    [ source view ]   [ generating ... ]   [ ground truth ]

The middle panel is the model's current estimate of the finished image, redrawn
at every denoising step. It starts as pure noise and resolves into a car seen
from a camera angle the model was never given a picture of. That is the whole
claim of the project, happening in about three seconds.

The bar underneath is the denoising schedule: 50 DDIM steps from t=999 (pure
noise) down to t=0 (image). Under the panels, PSNR against the true view,
next to what you would score by just handing back the source view unchanged --
the baseline the model has to beat to be doing anything at all.

FOR A PRESENTATION

    --record out.gif     also write an animated gif of each case, in case the
                         projector and the live window disagree
    --cases 5            how many cars to run
    --angle 30           target separation in degrees (7-45 is the trained range)
    --steps 50           denoising steps; 25 is visibly faster, slightly worse
    --warmup             run one throwaway sample first so the first live one
                         is not slowed by CUDA kernel compilation (on by default)
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

from sample import load_model, psnr
from srn_views import PackedViews


def to_img(t):
    """[-1,1] CHW tensor -> [0,1] HWC numpy, for imshow."""
    return ((t.detach().float().cpu().clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy()


@torch.no_grad()
def ddim_steps(diffusion, model, x, src, pose, guidance, steps):
    """DDIM, yielding the current x0 estimate at every step so it can be drawn."""
    B = x.shape[0]
    times = torch.linspace(diffusion.T - 1, 0, steps + 1).round().long().tolist()
    times = times + [-1]          # the chain has to END at abar = 1
    for i, (t_cur, t_next) in enumerate(zip(times[:-1], times[1:])):
        t = torch.full((B,), t_cur, device=x.device, dtype=torch.long)
        eps = diffusion._eps_with_guidance(model, x, t, src, pose, guidance)
        x0 = diffusion.predict_x0(x, t, eps).clamp(-1, 1)
        a = (diffusion.abar[t_next] if t_next >= 0
             else torch.tensor(1.0, device=x.device))
        x = a.sqrt() * x0 + (1 - a).clamp(min=0).sqrt() * eps
        yield i + 1, int(t_cur), x0[0], x[0]


def pick_case(views, rng, want_angle, tol=8.0):
    """An unseen car, a source view, and a target that far away from it."""
    for _ in range(400):
        o = int(rng.integers(views.n_objects))
        s = int(rng.integers(views.n_views))
        ang = views.angles_from(o, s)
        ok = np.where(np.abs(ang - want_angle) <= tol)[0]
        ok = ok[ok != s]
        if len(ok):
            t = int(ok[rng.integers(len(ok))])
            return o, s, t, float(ang[t])
    raise SystemExit(f"no view pair near {want_angle} deg; try --angle 20")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="weights/nvs_diffusion_ema_fp16.pt")
    ap.add_argument("--packed", default="packed")
    ap.add_argument("--split", default="test")
    ap.add_argument("--cases", type=int, default=6)
    ap.add_argument("--angle", type=float, default=30.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--record", default=None, metavar="PREFIX",
                    help="also write PREFIX_1.gif etc.")
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    if not os.path.exists(args.ckpt):
        sys.exit(f"no weights at {args.ckpt}\n"
                 f"run val_curve.py to write them, or pass "
                 f"--ckpt runs/cars64_capped/ckpt_0150000.pt")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {args.ckpt} on {device} ...")
    model, diffusion, targs = load_model(args.ckpt, device)
    nparams = sum(p.numel() for p in model.parameters())
    ck_step = torch.load(args.ckpt, map_location="cpu", weights_only=False)["step"]
    views = PackedViews(args.packed, split=args.split)
    print(f"{nparams / 1e6:.1f}M parameters, step {ck_step:,}, "
          f"{views.n_objects} unseen cars x {views.n_views} views")

    if not args.no_warmup:
        print("warming up the GPU ...", end="", flush=True)
        z = torch.randn(1, 3, 64, 64, device=device)
        for _ in ddim_steps(diffusion, model, z.clone(), z, torch.zeros(1, 6, device=device),
                            args.guidance, 4):
            pass
        print(" ready\n")

    rng = np.random.default_rng(args.seed)

    plt.rcParams.update({"figure.facecolor": "#101014", "text.color": "#EDEDF0",
                         "axes.facecolor": "#101014", "axes.titlecolor": "#EDEDF0"})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.6))
    fig.canvas.manager.set_window_title("Pose-conditioned diffusion -- novel view synthesis")
    bar = fig.add_axes([0.12, 0.10, 0.76, 0.022])
    status = fig.text(0.5, 0.035, "", ha="center", fontsize=11, family="monospace")
    head = fig.text(0.5, 0.95, "", ha="center", fontsize=13)

    state = {"next": False, "quit": False}

    def on_key(ev):
        if ev.key in ("q", "escape"):
            state["quit"] = True
        else:
            state["next"] = True

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show(block=False)

    for case in range(1, args.cases + 1):
        if state["quit"]:
            break
        o, sv, tv, ang = pick_case(views, rng, args.angle)
        src = views.image(o, sv)[None].to(device)
        tgt = views.image(o, tv)[None].to(device)
        pose = views.pose_cond(o, sv, tv)[None].to(device)

        for ax in axes:
            ax.clear()
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#2A2A32")
        axes[0].imshow(to_img(src[0])); axes[0].set_title("source view (given)")
        axes[1].set_title(f"generating a view {ang:.0f}° away")
        axes[2].imshow(to_img(tgt[0])); axes[2].set_title("ground truth (hidden from the model)")
        head.set_text(f"car {case} of {args.cases}   —   held-out test split, "
                      f"object {views.object_ids[o][:8]}, never seen in training")
        bar.clear(); bar.set_xticks([]); bar.set_yticks([])
        bar.set_xlim(0, args.steps); bar.set_ylim(0, 1)
        im = axes[1].imshow(np.zeros((64, 64, 3)))
        fig.canvas.draw(); fig.canvas.flush_events()

        g = (torch.Generator(device=device).manual_seed(int(rng.integers(1 << 30))))
        x = torch.randn(1, 3, 64, 64, device=device, generator=g)
        frames = []
        t0 = time.time()
        for i, t_cur, x0, _ in ddim_steps(diffusion, model, x, src, pose,
                                          args.guidance, args.steps):
            frame = to_img(x0)
            im.set_data(frame)
            bar.barh(0.5, i, height=1.0, color="#6EA8FE")
            status.set_text(f"step {i:>3}/{args.steps}   noise level t = {t_cur:>4}"
                            f"   guidance {args.guidance}")
            fig.canvas.draw(); fig.canvas.flush_events()
            if args.record:
                frames.append((frame * 255).astype(np.uint8))
        dt = time.time() - t0

        pred = (torch.from_numpy(to_img(x0)).permute(2, 0, 1)[None] * 2 - 1).to(device)
        p_model = psnr(pred, tgt).item()
        p_copy = psnr(src, tgt).item()
        axes[1].set_title(f"generated view, {ang:.0f}° away")
        status.set_text(f"{args.steps} steps in {dt:.1f}s      "
                        f"PSNR  model {p_model:5.2f} dB   vs   "
                        f"copy the source view {p_copy:5.2f} dB"
                        f"   ({p_model - p_copy:+.2f} dB)")
        fig.canvas.draw(); fig.canvas.flush_events()
        print(f"car {case}: {ang:4.1f} deg   model {p_model:5.2f} dB   "
              f"copy-source {p_copy:5.2f} dB   ({dt:.1f}s)")

        if args.record:
            try:
                import imageio.v2 as imageio
                out = f"{args.record}_{case}.gif"
                big = [np.kron(f, np.ones((4, 4, 1), dtype=np.uint8)) for f in frames]
                imageio.mimsave(out, big + [big[-1]] * 12, duration=0.06, loop=0)
                print(f"        wrote {out}")
            except ImportError:
                print("        (pip install imageio for --record)")

        state["next"] = False
        print("        ENTER for the next car, q to quit")
        while not state["next"] and not state["quit"]:
            plt.pause(0.05)

    print("\ndone")
    plt.close(fig)


if __name__ == "__main__":
    main()
