"""Run Ilhami's raw-data and equivalence checks against a split OTHER than train.

    python tests/test_split_data.py --split test \
        --raw "C:\\Users\\Aaryadev\\Downloads\\srn_cars\\test128\\cars_test"

WHY THIS EXISTS
---------------
`tests/test_data.py` and `tests/equivalence.py` both hard-code the train split:

    test_data.py   ROOT = <repo>/cars_train
    equivalence.py ROOT = <repo>/cars_train ; SPLIT = "train"

So the test split only ever got `pack_dataset.py`'s own checks. Those are real
(RGBA 128x128, alpha 255 everywhere, radius 1.3 +/- 1e-5, unit directions,
matching pose/rgb names, no ragged objects, every output slot written) and the
existence of test_manifest.json proves they all passed, because the packer
writes the manifest last and only on success.

But they are INTERNAL checks: they ask whether the raw data matches our
assumptions. `equivalence.py` asks a different and stronger question -- whether
the packed array actually equals the original files, read back independently.
A packer bug that is self-consistent (wrong object ordering, an off-by-one on
the view axis) passes every internal check and fails equivalence. Since every
number in the report is measured on the test split, that gap is worth closing.

This file does not modify either test module. It imports them, repoints their
module-level constants, clears their lru_caches, and runs their test functions
unchanged, so what passes here is exactly what passes on train.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--raw", required=True,
                    help="raw split directory, e.g. ...\\srn_cars\\test128\\cars_test")
    ap.add_argument("--packed", default=None, help="default: <repo>/packed")
    args = ap.parse_args()

    raw = Path(args.raw)
    packed = Path(args.packed) if args.packed else HERE.parent / "packed"
    if not raw.is_dir():
        sys.exit(f"raw split not found: {raw}")
    if not (packed / f"{args.split}_manifest.json").exists():
        sys.exit(f"no {args.split}_manifest.json in {packed}")

    print(f"split  : {args.split}")
    print(f"raw    : {raw}")
    print(f"packed : {packed}\n")

    failed = 0

    # ---- raw-data sanity checks -------------------------------------------
    import test_data
    test_data.ROOT = raw
    test_data.all_poses.cache_clear()
    print("=" * 64)
    print(f"test_data.py against the {args.split} split")
    print("=" * 64)
    failed += run_all(test_data)

    # ---- packed vs original ------------------------------------------------
    import equivalence
    equivalence.ROOT = raw
    equivalence.PACKED = packed
    equivalence.SPLIT = args.split
    for fn in ("packed", "loader"):
        f = getattr(equivalence, fn, None)
        if f is not None and hasattr(f, "cache_clear"):
            f.cache_clear()
    print()
    print("=" * 64)
    print(f"equivalence.py against the {args.split} split")
    print("=" * 64)
    failed += run_all(equivalence)
    obs = getattr(equivalence, "OBSERVED", None)
    if obs:
        print(f"  largest observed difference: image {obs['image']:.6f}, "
              f"direction {obs['direction']:.2e}")

    print()
    print("ALL PASS" if failed == 0 else f"{failed} FAILURE(S)")
    sys.exit(1 if failed else 0)


def run_all(module):
    failed = 0
    for name in sorted(vars(module)):
        if not name.startswith("test_"):
            continue
        fn = getattr(module, name)
        if not callable(fn):
            continue
        try:
            fn()
            print("PASS", name)
        except AssertionError as e:
            failed += 1
            print("FAIL", name)
            print(f"      {e}")
        except Exception as e:
            failed += 1
            print("ERROR", name, f"{type(e).__name__}: {e}")
    return failed


if __name__ == "__main__":
    main()
