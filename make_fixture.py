"""
Build a small synthetic split in the real on-disk format, so the whole pipeline
can be exercised on the GPU before the 3.3 GB dataset finishes downloading.

    python make_fixture.py --out fixture --objects 32 --views 24
    python train.py --packed fixture --split train --out runs/fixture \
        --config base --batch 32 --steps 2000 --sample-every 500

It writes raw RGBA pngs and pose txts in the layout pack_dataset.py expects,
then runs the real packer over them -- so it also verifies the packer, the
loader and the manifest on this machine, not just the model.

The "objects" are coloured discs that move and change colour with viewpoint --
deliberately view-dependent, so a model ignoring `d_pose` could not score well
by reproducing an average frame.

WHAT THIS DOES AND DOES NOT TELL YOU
------------------------------------
It proves the plumbing: the packer runs here, the loader returns what the model
expects, a training step executes, checkpoints save, and the samplers produce
images. That is worth confirming before committing a GPU to a long run.

It does NOT tell you the model works. How many steps this content needs before
samples visibly resemble the target is not something I have measured -- a short
CPU run (900 steps, a 1.2M model) was still losing to a dataset-mean baseline,
which is consistent with plain undertraining at 14k samples seen but is not
evidence either way. Do not read a step count off this file and treat a run
that has not reached it as broken.

What IS diagnostic: whether row 2 of the preview grids moves toward row 3
(ground truth) or toward row 1 (the source view). Converging on row 1 means the
pose conditioning is not reaching the network, and that is a real bug at any
step count.

Nothing measured on this fixture says anything about quality on real cars.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

RADIUS = 1.3      # pack_dataset.py checks this to 1e-5


def pose_text(direction):
    """Camera-to-world 4x4 as one row-major line, camera at RADIUS * direction looking at the origin."""
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    forward = -d
    up = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    P = np.eye(4)
    P[:3, :3] = np.stack([right, down, forward], axis=1)
    P[:3, 3] = RADIUS * d
    return " ".join(repr(float(x)) for x in P.flatten())


def sphere_directions(n):
    """n directions spread over the sphere, including near-polar ones."""
    v = np.arange(n)
    z = 1 - 2 * (v + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1 - z * z))
    phi = v * 2.399963229728653          # golden angle
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def render(direction, base_hue, size=128):
    """
    A disc whose colour and offset depend on the viewing direction.

    Deliberately view-dependent: if the model ignored d_pose entirely it could
    still match the average frame, so the fixture has to make the target depend
    on the pose for the check to mean anything.
    """
    img = np.full((size, size, 4), 255, dtype=np.uint8)
    yy, xx = np.mgrid[:size, :size]

    cx = size / 2 + direction[0] * size * 0.18
    cy = size / 2 - direction[2] * size * 0.18
    rad = size * (0.22 + 0.06 * (1 + direction[1]) / 2)

    disc = (xx - cx) ** 2 + (yy - cy) ** 2 < rad ** 2
    colour = (
        np.array([
            base_hue[0] + 70 * direction[0],
            base_hue[1] + 70 * direction[1],
            base_hue[2] + 70 * direction[2],
        ])
        .clip(20, 235)
        .astype(np.uint8)
    )
    img[disc, :3] = colour

    # a darker band, so there is some internal structure to get wrong
    band = disc & (np.abs(yy - cy) < rad * 0.22)
    img[band, :3] = (colour * 0.55).astype(np.uint8)
    return img


def build_split(root, split, n_objects, n_views, seed, size=128):
    rng = np.random.default_rng(seed)
    dirs = sphere_directions(n_views)
    raw = root / f"cars_{split}"
    if raw.exists():
        shutil.rmtree(raw)

    for o in range(n_objects):
        obj = raw / f"synth{o:04d}"
        (obj / "pose").mkdir(parents=True)
        (obj / "rgb").mkdir()
        base_hue = rng.integers(60, 190, 3).astype(float)
        for v in range(n_views):
            (obj / "pose" / f"{v:06d}.txt").write_text(pose_text(dirs[v]))
            Image.fromarray(render(dirs[v], base_hue, size), "RGBA").save(
                obj / "rgb" / f"{v:06d}.png"
            )
        if (o + 1) % 16 == 0:
            print(f"  {split}: {o + 1}/{n_objects} objects")
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fixture", help="where the packed arrays go")
    ap.add_argument("--raw", default=None,
                    help="where the raw pngs go (default: <out>_raw, deleted afterwards)")
    ap.add_argument("--objects", type=int, default=32)
    ap.add_argument("--views", type=int, default=24)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    try:
        from pack_dataset import pack
    except ImportError:
        sys.exit("run this from the repository root, next to pack_dataset.py")

    out = Path(args.out)
    raw_root = Path(args.raw) if args.raw else Path(str(out) + "_raw")
    raw_root.mkdir(parents=True, exist_ok=True)

    for i, split in enumerate(args.splits):
        # the test split gets more views so the angular bins in consistency.py fill
        n_views = args.views if split == "train" else args.views * 2
        n_obj = args.objects if split == "train" else max(4, args.objects // 4)
        print(f"\nbuilding {split}: {n_obj} objects x {n_views} views")
        raw = build_split(raw_root, split, n_obj, n_views, args.seed + i)
        files = pack(raw, out, split, workers=1)
        for name, path in files.items():
            print(f"  {name}: {path} ({path.stat().st_size / 1e6:.1f} MB)")

    if not args.keep_raw:
        shutil.rmtree(raw_root, ignore_errors=True)

    print(f"\nPacked fixture in {out}/. Next:\n")
    print(f"    python gpu_check.py")
    print(f"    python train.py --packed {out} --out runs/fixture \\")
    print(f"        --config base --batch 32 --steps 2000 \\")
    print(f"        --sample-every 500 --ckpt-every 1000 --warmup 200")
    print(f"\nIn runs/fixture/samples_*.png: row 1 is the source view, row 2 what the")
    print(f"model generated, row 3 the ground truth. Watch which way row 2 moves --")
    print(f"toward row 3 is right, toward row 1 means the pose conditioning is not")
    print(f"reaching the network. How many steps it takes is not calibrated, so do")
    print(f"not treat a slow start as a bug.")
    print(f"\nThis only proves the plumbing. Nothing measured on this fixture says")
    print(f"anything about quality on real cars.")


if __name__ == "__main__":
    main()
