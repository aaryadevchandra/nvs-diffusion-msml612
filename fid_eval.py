"""
FID for the model and every trivial baseline, on held-out cars.

    python fid_eval.py --n 5000

WHY THIS IS SEPARATE FROM eval_metrics.py
-----------------------------------------
PSNR, SSIM and LPIPS are per-pair metrics: they compare one prediction to one
ground truth, so 24 pairs gives 24 measurements and an honest mean.

FID is not. It fits a 2048-dimensional Gaussian to the Inception features of
each set and measures the distance between the two Gaussians. Estimating a
2048x2048 covariance from 24 samples is impossible -- the matrix is rank 23 --
and FID is badly biased upward at small N, in a way that depends on N. So two
small-sample FIDs are not even comparable to each other. That is why the
reported results use LPIPS and this script exists on its own.

WHAT IT MEASURES
----------------
N generated views of held-out cars against the N true target views, plus the
same five trivial baselines eval_metrics.py uses, on the identical pairs.

It also reports a REAL-VS-REAL floor: the true targets split in half and scored
against themselves. At this N that number is not zero, and it is how much of
every other number is small-sample bias rather than real distance. Read every
FID relative to it.

NOT COMPARABLE TO PUBLISHED FID. Inception resizes its input to 299x299, so
64x64 upsampled 4.7x carries different high-frequency statistics than 128x128
upsampled 2.3x. Add the 45-degree cap and this number is ours alone. 3DiM's
8.99 on cars is a different measurement.
"""

import argparse
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
# pytorch_fid fetches its Inception weights with load_state_dict_from_url; point
# the hub cache at a folder inside the project, where the file is already placed
os.environ.setdefault("TORCH_HOME", os.path.join(HERE, ".torchcache"))

from sample import load_model                      # noqa: E402
from srn_views import PackedViews                  # noqa: E402


def get_inception(device):
    try:
        from pytorch_fid.inception import InceptionV3
    except ImportError:
        print("installing pytorch-fid ...", flush=True)
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytorch-fid"],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit("pip install pytorch-fid failed:\n" + (r.stderr or r.stdout)[-800:])
        from pytorch_fid.inception import InceptionV3
    want = os.path.join(os.environ["TORCH_HOME"], "hub", "checkpoints",
                        "pt_inception-2015-12-05-6726825d.pth")
    print(f"inception weights: {want}  present={os.path.exists(want)}", flush=True)
    block = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
    return InceptionV3([block]).to(device).eval()


@torch.no_grad()
def features(images, net, device, batch=50):
    """images: uint8 NHWC in [0,255] -> (N, 2048) Inception pool features."""
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).to(device)
        x = x.permute(0, 3, 1, 2).float() / 255.0          # pytorch_fid wants [0,1]
        out.append(net(x)[0].squeeze(-1).squeeze(-1).cpu())
    return torch.cat(out).double().numpy()


def fid(f1, f2):
    """Frechet distance. No scipy: tr((S1 S2)^1/2) from a symmetric eigendecomposition."""
    m1, m2 = f1.mean(0), f2.mean(0)
    s1 = np.cov(f1, rowvar=False)
    s2 = np.cov(f2, rowvar=False)
    # S1^1/2 via eigh (S1 is symmetric PSD), then eigh of S1^1/2 S2 S1^1/2
    w, v = np.linalg.eigh(s1)
    s1_half = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    m = s1_half @ s2 @ s1_half
    e = np.linalg.eigvalsh((m + m.T) / 2)
    tr_sqrt = np.sqrt(np.clip(e, 0, None)).sum()
    return float(((m1 - m2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_sqrt)


def to_u8(t):
    """[-1,1] NCHW tensor -> uint8 NHWC."""
    x = ((t.clamp(-1, 1) + 1) / 2 * 255).round().to(torch.uint8)
    return x.permute(0, 2, 3, 1).cpu().numpy()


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


def build_pairs(views, n, max_angle, seed):
    """n deterministic (object, source view, target view) triples, <= max_angle apart."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        o = int(rng.integers(views.n_objects))
        s = int(rng.integers(views.n_views))
        a = views.angles_from(o, s)
        ok = np.where((a <= max_angle) & (np.arange(views.n_views) != s))[0]
        if len(ok):
            out.append((o, s, int(ok[rng.integers(len(ok))])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="weights/nvs_diffusion_ema_fp16.pt")
    ap.add_argument("--packed", default="packed")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=125)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--max-angle", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="report/fid.csv")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {device}  torch {torch.__version__}", flush=True)
    model, diffusion, _ = load_model(args.ckpt, device)
    views = PackedViews(args.packed, split=args.split)
    step = torch.load(args.ckpt, map_location="cpu", weights_only=False)["step"]
    print(f"checkpoint step {step:,}  |  {views.n_objects} held-out cars "
          f"x {views.n_views} views", flush=True)
    print(f"{args.n} pairs, <= {args.max_angle:.0f} deg, DDIM {args.steps}, "
          f"guidance {args.guidance}"
          f"{'  (w=1 -> one network pass per step)' if args.guidance == 1.0 else ''}\n",
          flush=True)

    triples = build_pairs(views, args.n, args.max_angle, args.seed)

    # per-object mean view, for the strongest trivial baseline
    obj_mean = {}
    for o in {t[0] for t in triples}:
        obj_mean[o] = torch.stack([views.image(o, v)
                                   for v in range(0, views.n_views, 5)]).mean(0)
    split_mean = torch.stack(list(obj_mean.values())).mean(0)

    gen, real, src_u8, blur_u8, omean_u8 = [], [], [], [], []
    g = torch.Generator(device=device).manual_seed(args.seed)
    t0 = time.time()
    for i in range(0, len(triples), args.batch):
        chunk = triples[i:i + args.batch]
        s = torch.stack([views.image(o, sv) for o, sv, _ in chunk]).to(device)
        tg = torch.stack([views.image(o, tv) for o, _, tv in chunk]).to(device)
        p = torch.stack([views.pose_cond(o, sv, tv) for o, sv, tv in chunk]).to(device)
        x = torch.randn(len(chunk), 3, 64, 64, device=device, generator=g)

        out = ddim(diffusion, model, x, s, p, args.guidance, args.steps)
        gen.append(to_u8(out))
        real.append(to_u8(tg))
        src_u8.append(to_u8(s))
        k = torch.ones(3, 1, 3, 3, device=device) / 9.0
        blur_u8.append(to_u8(F.conv2d(s, k, padding=1, groups=3)))
        omean_u8.append(to_u8(torch.stack([obj_mean[o] for o, _, _ in chunk]).to(device)))

        done = i + len(chunk)
        rate = done / (time.time() - t0)
        print(f"  {done:>5}/{args.n}   {rate:5.1f} img/s   "
              f"eta {(args.n - done) / max(rate, 1e-9) / 60:5.1f} min", flush=True)

    cat = lambda xs: np.concatenate(xs)
    gen, real = cat(gen), cat(real)
    sets = {
        "ours (150k, w=1.0)": gen,
        "that car's mean view": cat(omean_u8),
        "blurred source (3x3)": cat(blur_u8),
        "copy the source view": cat(src_u8),
        "test-set mean image": np.repeat(to_u8(split_mean[None].to(device)),
                                         len(real), axis=0),
        "all-white image": np.full_like(real, 255),
    }

    print("\nextracting Inception features ...", flush=True)
    net = get_inception(device)
    f_real = features(real, net, device)
    half = len(f_real) // 2
    floor = fid(f_real[:half], f_real[half:])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows = []
    for name, imgs in sets.items():
        rows.append((name, fid(features(imgs, net, device), f_real)))
        print(f"  {name:<24} {rows[-1][1]:8.2f}", flush=True)

    rows.sort(key=lambda r: r[1])
    print(f"\n{'prediction':<26}{'FID':>9}")
    print("-" * 35)
    for name, v in rows:
        print(f"{name:<26}{v:9.2f}")
    print("-" * 35)
    print(f"{'real vs real (floor)':<26}{floor:9.2f}   <- small-sample bias at "
          f"N={half}, not real distance")

    with open(args.out, "w", newline="") as fh:
        fh.write("prediction,fid\n")
        for name, v in rows:
            fh.write(f'"{name}",{v:.4f}\n')
        fh.write(f'"real vs real (floor, N={half})",{floor:.4f}\n')
    print(f"\nwrote {args.out}")
    print(f"total {(time.time() - t0) / 60:.1f} min")
    print("\nNOT comparable to published FID: 64x64 upsampled to Inception's 299x299")
    print("carries different statistics than 128x128, and these pairs are capped at")
    print(f"{args.max_angle:.0f} deg. Read these against each other and against the floor.")


if __name__ == "__main__":
    main()
