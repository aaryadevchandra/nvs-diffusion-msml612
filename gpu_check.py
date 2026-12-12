"""
What batch size fits on this GPU, and how fast is a step?

    python gpu_check.py                      # probes the 'small' and 'base' presets
    python gpu_check.py --configs base --batches 24 32 40 48

Runs the real UNet and the real loss, not a proxy, so the batch size it prints
is the one to actually use. Prints a command line at the end.
"""

import argparse
import sys
import time


def section(title):
    print(f"\n{'-' * 64}\n{title}\n{'-' * 64}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["small", "base"])
    ap.add_argument("--batches", type=int, nargs="+", default=[16, 32, 48, 64])
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "off"])
    ap.add_argument("--steps", type=int, default=10, help="timed steps per setting")
    ap.add_argument("--headroom", type=float, default=0.90,
                    help="treat a setting as usable below this fraction of VRAM")
    args = ap.parse_args()

    import torch
    try:
        from diffusion import GaussianDiffusion
        from unet import CONFIGS, PoseConditionedUNet
    except ImportError as e:
        sys.exit(f"could not import the model ({e}). Run this from the repo root.")

    section("device")
    if not torch.cuda.is_available():
        sys.exit("torch.cuda.is_available() is False -- this is a CPU-only build.")

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    total_gb = props.total_memory / 1e9
    print(f"{props.name}   sm_{major}{minor}   {total_gb:.1f} GB")
    print(f"torch {torch.__version__} (cuda {torch.version.cuda})")

    # one real kernel, because is_available() alone does not prove the build has
    # kernels for this arch
    a = torch.randn(1024, 1024, device=dev)
    assert torch.isfinite(a @ a).all()

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.amp)
    if args.amp == "bf16" and not torch.cuda.is_bf16_supported():
        print("bf16 unsupported here -- falling back to fp16 for this probe")
        amp_dtype = torch.float16
        args.amp = "fp16"

    section("throughput")
    diffusion = GaussianDiffusion(T=1000, schedule="cosine").to(dev)
    best = {}

    for cfg in args.configs:
        model = PoseConditionedUNet(**CONFIGS[cfg], image_size=64).to(dev)
        print(f"\n  {cfg}  ({model.n_params() / 1e6:.1f}M parameters)")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

        for bs in args.batches:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                x = torch.randn(bs, 3, 64, 64, device=dev)
                s = torch.randn(bs, 3, 64, 64, device=dev)
                p = torch.randn(bs, 6, device=dev)

                def step():
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=amp_dtype,
                                        enabled=amp_dtype is not None):
                        loss = diffusion.loss(model, x, src=s, pose=p)
                    loss.backward()
                    opt.step()

                for _ in range(3):      # warm up allocator and autotuning
                    step()
                torch.cuda.synchronize()

                t0 = time.perf_counter()
                for _ in range(args.steps):
                    step()
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / args.steps

                peak = torch.cuda.max_memory_allocated() / 1e9
                print(f"    batch {bs:>3d}   {peak:5.2f} GB   "
                      f"{dt * 1000:6.1f} ms/step   {bs / dt:6.1f} img/s")
                if peak < total_gb * args.headroom:
                    best[cfg] = (bs, peak, bs / dt)
            except torch.cuda.OutOfMemoryError:
                print(f"    batch {bs:>3d}   out of memory")
                torch.cuda.empty_cache()
                break

        del model, opt
        torch.cuda.empty_cache()

    section("verdict")
    if not best:
        sys.exit("nothing fit -- try --configs small --batches 4 8 16")

    for cfg, (bs, peak, ips) in best.items():
        print(f"  {cfg:6s} batch {bs:>3d}   peak {peak:5.2f} GB   {ips:6.0f} img/s"
              f"   300k steps ~ {300_000 * bs / ips / 3600:.0f} h")

    cfg = "base" if "base" in best else list(best)[0]
    bs = best[cfg][0]
    print(f"\n    python train.py --packed packed --config {cfg} --batch {bs} "
          f"--amp {args.amp} --out runs/cars64")
    print("\n300k is the full schedule, not a requirement. Watch")
    print("runs/cars64/samples_*.png and stop when it stops improving.")


if __name__ == "__main__":
    main()
