"""
Training loop. Reads the packed arrays through Ilhami's PackedDataset.

    python pack_dataset.py --split train          # once, builds packed/
    python train.py --packed packed --out runs/cars64

Defaults target a single 16 GB consumer GPU: the 'base' UNet preset (39.9M),
64x64, batch 32, bf16 autocast. `--dry-run` reports parameter count and peak
memory for one step without starting a real run.

One epoch is one pass over the cars (2,150 of them), not over view pairs --
PackedDataset draws a fresh random pair per car per epoch, so at batch 32 an
epoch is 67 steps and the 62,250 ordered pairs per car are sampled, never
enumerated. `--steps` is what controls training length; epochs are incidental.
"""

import argparse
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader

from SRNDataset import PackedDataset
from diffusion import GaussianDiffusion
from ema import EMA
from srn_views import AnglePairs, FixedPairs, verify_batch
from unet import CONFIGS, PoseConditionedUNet


def save_grid(path, tensors, nrow):
    """tensors: list of (B,3,H,W) in [-1,1], stacked as rows."""
    import numpy as np
    from PIL import Image

    rows = []
    for t in tensors:
        imgs = ((t.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu().numpy()
        imgs = imgs.transpose(0, 2, 3, 1)[:nrow]
        rows.append(np.concatenate(list(imgs), axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packed", default="packed",
                    help="directory written by pack_dataset.py")
    ap.add_argument("--split", default="train")
    ap.add_argument("--preview-split", default=None,
                    help="split for the preview grids; defaults to --split")
    ap.add_argument("--max-angle", type=float, default=None,
                    help="cap the angular separation of training pairs, in "
                         "degrees. Unset reproduces PackedDataset's uniform "
                         "sampling over the sphere (median ~91 deg, only ~1.2%% "
                         "of pairs under 10 deg), which is the hard regime. A "
                         "cap of 45-60 makes the task learnable on one GPU. "
                         "Preview and evaluation use the same cap.")
    ap.add_argument("--min-angle", type=float, default=0.0,
                    help="floor on training-pair separation, in degrees")

    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--config", default="base", choices=list(CONFIGS))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--warmup", type=int, default=5_000)
    ap.add_argument("--lr-schedule", default="constant",
                    choices=["constant", "cosine"],
                    help="after warmup: hold lr, or cosine-decay it to "
                         "--lr-min-frac of --lr by --steps. Use cosine on the "
                         "final leg of a run; it usually sharpens samples even "
                         "when the loss curve looks flat.")
    ap.add_argument("--lr-min-frac", type=float, default=0.05,
                    help="floor for the cosine decay, as a fraction of --lr")
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "linear"])
    ap.add_argument("--cond-drop", type=float, default=0.1,
                    help="probability of dropping the condition (enables CFG)")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.9999)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--sample-every", type=int, default=5_000)
    ap.add_argument("--ckpt-every", type=int, default=10_000)
    ap.add_argument("--sample-steps", type=int, default=100,
                    help="DDIM steps for the periodic preview grids")
    ap.add_argument("--preview-guidance", type=float, default=1.0,
                    help="guidance scale for the preview grids. Default is 1.0 "
                         "(no guidance): the unconditional branch only trains "
                         "on --cond-drop of steps, so until it is well trained "
                         "guidance extrapolates away from a weak prediction and "
                         "makes samples WORSE. Measured at step 55k: 13.81 dB "
                         "at w=1.0 against 11.22 dB at w=2.0. Re-check with a "
                         "guidance sweep before trusting any w > 1.")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "off"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # ---- data ----
    if args.max_angle is None:
        ds = PackedDataset(args.packed, split=args.split)
        print(f"{len(ds)} cars in '{args.split}' -- pairs uniform over the "
              f"sphere (median separation ~91 deg)")
    else:
        ds = AnglePairs(args.packed, split=args.split,
                        max_angle=args.max_angle, min_angle=args.min_angle)
        st = ds.angle_stats()
        print(f"{len(ds)} cars in '{args.split}' -- pairs capped at "
              f"{args.max_angle:.0f} deg")
        print(f"  measured: median {st['median']:.1f} deg, mean "
              f"{st['mean']:.1f} deg, max {st['max']:.1f} deg, "
              f"{st['frac_under_10'] * 100:.1f}% under 10 deg")
    print(f"  {len(ds)} pairs per epoch, {len(ds) // args.batch} steps per epoch")

    dl = DataLoader(
        ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
        pin_memory=True, drop_last=True, persistent_workers=args.workers > 0,
    )

    # Fixed pairs for the preview grids, so successive grids show the SAME
    # cars and the SAME target views and progress is actually visible.
    # PackedDataset would redraw them every time. The cap matches training, so
    # the grids show the distribution the model is actually being taught.
    preview_ds = FixedPairs(
        args.packed, split=args.preview_split or args.split,
        pairs_per_object=1, seed=0, max_objects=8,
        max_angle=args.max_angle, min_angle=args.min_angle,
    )
    p_src, p_tgt, p_pose, _ = next(iter(DataLoader(preview_ds, batch_size=8)))
    p_src, p_tgt, p_pose = p_src.to(device), p_tgt.to(device), p_pose.to(device)
    print(f"preview: 8 fixed pairs, angles "
          f"{preview_ds.angles()[:8].round(0).tolist()} deg")

    # ---- model ----
    model = PoseConditionedUNet(
        **CONFIGS[args.config], image_size=64, dropout=args.dropout
    ).to(device)
    diffusion = GaussianDiffusion(T=args.timesteps, schedule=args.schedule).to(device)
    print(f"UNet: {model.n_params() / 1e6:.1f}M parameters ({args.config})")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay, betas=(0.9, 0.999))
    ema = EMA(model, decay=args.ema_decay)

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.amp)
    scaler = torch.amp.GradScaler(device, enabled=args.amp == "fp16")

    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        ema.load_state_dict(ck["ema"])
        start_step = ck["step"]
        print(f"resumed from {args.resume} at step {start_step}")

    def lr_at(step):
        """
        Linear warmup, then either hold or cosine-decay to lr_min_frac * lr.

        `step` is the absolute step, so a resumed run continues the same decay
        curve rather than restarting it -- resume with the same --steps you
        intend to finish at, or the schedule will not match.
        """
        warm = min(1.0, (step + 1) / max(1, args.warmup))
        if args.lr_schedule == "constant":
            return args.lr * warm
        span = max(1, args.steps - args.warmup)
        frac = min(1.0, max(0.0, (step - args.warmup) / span))
        cos = 0.5 * (1 + math.cos(math.pi * frac))          # 1 -> 0
        decayed = args.lr_min_frac + (1 - args.lr_min_frac) * cos
        return args.lr * warm * decayed

    # ---- verify the data contract on a real batch, once ----
    first = next(iter(dl))
    info = verify_batch(first[0], first[1], first[2])
    print(f"data contract ok: batch {info['batch']}, range "
          f"[{info['range'][0]:.3f}, {info['range'][1]:.3f}], "
          f"mean pair angle {info['mean_angle_deg']:.1f} deg")

    if args.dry_run:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        src_img, tgt_img, d_pose = (x.to(device) for x in first[:3])
        with torch.autocast(device, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss = diffusion.loss(model, tgt_img, src=src_img, pose=d_pose,
                                  cond_drop_prob=args.cond_drop)
        loss.backward()
        if device == "cuda":
            print(f"peak memory for one step at batch {args.batch}: "
                  f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        print(f"loss at init: {loss.item():.4f}  (should be near 1.0 -- the model "
              f"is zero-initialised, so it predicts zero noise, and MSE against "
              f"unit-variance noise is 1)")
        return

    # ---- loop ----
    # Loss goes to a CSV as well as stdout: a loss curve is a report figure, and
    # recovering one from scrollback afterwards is miserable. Appended, so a
    # --resume run extends the same file.
    log_path = os.path.join(args.out, "loss.csv")
    new_log = not os.path.exists(log_path)
    log_file = open(log_path, "a", buffering=1)
    if new_log:
        log_file.write("step,loss,lr,img_per_s,wall_seconds\n")

    step = start_step
    t_start = time.time()
    t_last = time.time()
    running, n_running = 0.0, 0
    model.train()

    # Ctrl-C stops training but still saves ckpt_final.pt, so nothing since the
    # last periodic checkpoint is lost
    try:
        while step < args.steps:
            for src_img, tgt_img, d_pose, _ in dl:
                if step >= args.steps:
                    break

                for g in opt.param_groups:
                    g["lr"] = lr_at(step)

                tgt_img = tgt_img.to(device, non_blocking=True)
                src_img = src_img.to(device, non_blocking=True)
                d_pose = d_pose.to(device, non_blocking=True)

                with torch.autocast(device, dtype=amp_dtype, enabled=amp_dtype is not None):
                    loss = diffusion.loss(model, tgt_img, src=src_img, pose=d_pose,
                                          cond_drop_prob=args.cond_drop)

                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if args.grad_clip:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
                ema.update(model)

                running += loss.item()
                n_running += 1
                step += 1

                if step % args.log_every == 0:
                    dt = time.time() - t_last
                    mean_loss = running / n_running
                    ips = args.log_every * args.batch / dt
                    print(f"step {step:>7d}  loss {mean_loss:.4f}  "
                          f"lr {lr_at(step):.2e}  {ips:.1f} img/s")
                    log_file.write(f"{step},{mean_loss:.6f},{lr_at(step):.3e},"
                                   f"{ips:.2f},{time.time() - t_start:.1f}\n")
                    running, n_running, t_last = 0.0, 0, time.time()

                if step % args.sample_every == 0:
                    model.eval()
                    with torch.no_grad():
                        gen = diffusion.ddim_sample(
                            ema.ema_model, src=p_src, pose=p_pose,
                            guidance=args.preview_guidance,
                            steps=args.sample_steps, eta=0.0,
                        )
                    save_grid(os.path.join(args.out, f"samples_{step:07d}.png"),
                              [p_src, gen, p_tgt], nrow=8)
                    print("  wrote preview grid "
                          "(rows: source / generated / ground truth)")
                    model.train()

                if step % args.ckpt_every == 0:
                    torch.save(
                        {"model": model.state_dict(), "opt": opt.state_dict(),
                         "ema": ema.state_dict(), "step": step, "args": vars(args)},
                        os.path.join(args.out, f"ckpt_{step:07d}.pt"),
                    )
                    print(f"  wrote checkpoint at step {step}")
    except KeyboardInterrupt:
        print()
        print(f"interrupted at step {step}, saving ckpt_final.pt (wait for 'done')")

    # write to a temp name first: a second Ctrl-C mid-save must not leave a broken ckpt_final.pt
    final_path = os.path.join(args.out, "ckpt_final.pt")
    torch.save(
        {"model": model.state_dict(), "opt": opt.state_dict(),
         "ema": ema.state_dict(), "step": step, "args": vars(args)},
        final_path + ".tmp",
    )
    os.replace(final_path + ".tmp", final_path)
    log_file.close()
    print("done")


if __name__ == "__main__":
    main()
