#!/usr/bin/env python3
"""
Reproduce the published numbers from the shipped model.

    python reproduce.py --record            # write the baseline fingerprint (once)
    python reproduce.py                     # data-free checks only
    python reproduce.py --packed /path/to/packed   # full check, needs the dataset

Exit status is 0 when every check that could run matched its recorded value,
and 1 as soon as one did not. Numeric differences are printed with their size
so a near-miss can be told apart from a real regression.

The ShapeNet-SRN arrays are ~6.9 GB and are not part of this repository, so the
metric comparison runs only when --packed points at them. Everything else runs
from files that ship here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
WEIGHTS = ROOT / "weights" / "nvs_diffusion_ema_fp16.pt"
FINGERPRINT = RESULTS / "model_fingerprint.json"

PSNR_TOL = 0.01      # dB
UNIT_TOL = 0.0005    # SSIM / LPIPS
FP_TOL = 2e-3        # forward-pass fingerprint, fp16 weights in fp32 math

failures: list[str] = []
skipped: list[str] = []


def ok(msg: str) -> None:
    print(f"  PASS  {msg}")


def bad(msg: str) -> None:
    print(f"  FAIL  {msg}")
    failures.append(msg)


def skip(msg: str) -> None:
    print(f"  SKIP  {msg}")
    skipped.append(msg)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- checksums
def check_checksums() -> None:
    print("\n[1/4] checksums")
    manifest = RESULTS / "SHA256SUMS"
    if not manifest.exists():
        skip("results/SHA256SUMS not present")
        return
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, rel = line.partition("  ")
        target = ROOT / rel
        if not target.exists():
            bad(f"{rel}: missing")
        elif (actual := sha256(target)) != digest:
            bad(f"{rel}: sha256 {actual[:12]} != recorded {digest[:12]}")
        else:
            ok(f"{rel}")


# ------------------------------------------------------------------- model
def load_model():
    import torch
    sys.path.insert(0, str(ROOT))
    import unet  # noqa: E402

    cfg = json.loads((ROOT / "configs" / "train_config.json").read_text())
    model = unet.PoseConditionedUNet(**unet.CONFIGS[cfg["config"]])
    state = torch.load(WEIGHTS, map_location="cpu")
    if isinstance(state, dict) and "ema" in state:
        state = state["ema"]
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict({k: v.float() for k, v in state.items()})
    model.eval()
    return model


def check_model(record: bool) -> None:
    print("\n[2/4] model")
    if not WEIGHTS.exists():
        bad(f"{WEIGHTS.relative_to(ROOT)}: missing")
        return
    try:
        import torch
    except ImportError:
        skip("PyTorch not installed; model checks need it")
        return

    model = load_model()
    n = sum(p.numel() for p in model.parameters())

    # deterministic forward pass on synthetic input: no dataset needed
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 64, 64, generator=g)
    src = torch.randn(2, 3, 64, 64, generator=g)
    pose = torch.randn(2, 6, generator=g)
    pose = pose / pose.norm(dim=-1, keepdim=True)
    t = torch.tensor([137, 892])
    with torch.no_grad():
        eps = model(x, t, src=src, pose=pose)
    stats = {"params": n,
             "mean": float(eps.mean()), "std": float(eps.std()),
             "absmax": float(eps.abs().max())}

    if record:
        FINGERPRINT.write_text(json.dumps(stats, indent=2) + "\n")
        print(f"  WROTE results/{FINGERPRINT.name}: {stats}")
        return
    if not FINGERPRINT.exists():
        skip(f"results/{FINGERPRINT.name} not present; run --record once")
        return
    want = json.loads(FINGERPRINT.read_text())
    if n == want.get("params"):
        ok(f"parameter count {n:,}")
    else:
        bad(f"parameter count {n:,} != recorded {want.get('params'):,} "
            f"(difference {n - want.get('params', n):+,})")
    for key in ("mean", "std", "absmax"):
        got, wv = stats[key], want[key]
        delta = got - wv
        if abs(delta) <= FP_TOL:
            ok(f"forward {key} {got:+.6f}")
        else:
            bad(f"forward {key} {got:+.6f} != recorded {wv:+.6f} "
                f"(difference {delta:+.2e}, tolerance {FP_TOL:.0e})")


# ------------------------------------------------------------------- tests
def check_tests() -> None:
    print("\n[3/4] test suite")
    try:
        import pytest  # noqa: F401
    except ImportError:
        skip("pytest not installed")
        return
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")],
                       capture_output=True, text=True, cwd=ROOT)
    tail = (r.stdout or r.stderr).strip().splitlines()
    summary = tail[-1] if tail else "(no output)"
    if r.returncode == 0:
        ok(f"pytest: {summary}")
    else:
        bad(f"pytest exited {r.returncode}: {summary}")


# ----------------------------------------------------------------- metrics
def read_metrics(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            name = row["prediction"].strip()
            vals = {}
            for col in ("psnr", "ssim", "lpips"):
                if row.get(col) not in (None, ""):
                    vals[col] = float(row[col])
            out[name] = vals
    return out


def check_metrics(packed: Path | None) -> None:
    print("\n[4/4] metric reproduction")
    recorded_path = RESULTS / "metrics_24pair.csv"
    if not recorded_path.exists():
        skip("results/metrics_24pair.csv not present")
        return
    if packed is None:
        skip("no --packed given; the ShapeNet-SRN arrays are not shipped here")
        return
    if not packed.exists():
        bad(f"--packed {packed} does not exist")
        return

    recorded = read_metrics(recorded_path)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, str(ROOT / "eval_metrics.py"),
               "--ckpt", str(WEIGHTS), "--packed", str(packed),
               "--split", "test", "--max-angle", "45", "--n", "24",
               "--guidance", "1.0", "--steps", "50", "--seed", "0",
               "--out", tmp]
        print("  running: " + " ".join(cmd[1:]))
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        produced = Path(tmp) / "metrics.csv"
        if r.returncode != 0 or not produced.exists():
            bad(f"eval_metrics.py exited {r.returncode}: "
                f"{(r.stderr or r.stdout).strip()[-400:]}")
            return
        fresh = read_metrics(produced)

    for name, want in recorded.items():
        got = fresh.get(name)
        if got is None:
            bad(f"{name}: absent from the fresh run")
            continue
        for col, wv in want.items():
            gv = got.get(col)
            if gv is None:
                bad(f"{name} {col}: absent from the fresh run")
                continue
            tol = PSNR_TOL if col == "psnr" else UNIT_TOL
            delta = gv - wv
            if abs(delta) <= tol:
                ok(f"{name} {col} {gv:.4f}")
            else:
                bad(f"{name} {col} {gv:.4f} != recorded {wv:.4f} "
                    f"(difference {delta:+.4f}, tolerance {tol})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packed", type=Path, default=None,
                    help="directory holding the packed ShapeNet-SRN arrays")
    ap.add_argument("--record", action="store_true",
                    help="write the forward-pass fingerprint instead of checking it")
    args = ap.parse_args()

    print(f"reproduce.py  ::  {ROOT}")
    check_checksums()
    check_model(args.record)
    if not args.record:
        check_tests()
        check_metrics(args.packed)

    print("\n" + "=" * 62)
    if args.record:
        print("baseline recorded.")
        return 0
    if failures:
        print(f"FAILED: {len(failures)} check(s) did not match")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"OK: every check that ran matched ({len(skipped)} skipped)")
    for s in skipped:
        print(f"  skipped: {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
