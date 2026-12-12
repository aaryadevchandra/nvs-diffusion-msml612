"""
Deterministic access to a packed split, on top of Ilhami's data pipeline.

`PackedDataset` draws a fresh random view pair on every `__getitem__`, which is
right for training and wrong for everything else. This module adds the two
things the model code needs and that one deliberately does not provide:

  PackedViews   any (object, view) by index -- what consistency.py needs, since
                it has to hold the source view fixed and step the target view
                through a sweep of angles.

  FixedPairs    a Dataset with the same four-tuple contract as PackedDataset,
                but whose pair for index i never changes. Preview grids and
                reported metrics are then comparable across checkpoints and
                across runs.

This closes the open item in the repo README ("Validation and test pairs are
still random. __getitem__ draws a new pair on every call, which is right for
training only. Evaluation needs fixed pairs.").

Nothing here re-implements the pixel or pose maths: it reuses `packed_to_tensor`
from SRNDataset so a tensor coming out of PackedViews is bit-identical to the
one PackedDataset would hand the training loop. Any change to the packing
format propagates automatically.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from SRNDataset import packed_to_tensor


class PackedViews:
    """
    Random access to <packed_dir>/<split>_{images,directions}.npy.

    Views are addressed by slot (0 .. n_views-1), which is the array index;
    `view_name(o, slot)` gives the original file stem for cross-referencing
    against the raw data.

    Images stay memory-mapped (the train split is 6.6 GB). Directions are
    loaded fully -- at [cars, views, 3] float32 they are only a few MB, and the
    angular binning touches all of them.
    """

    def __init__(self, packed_dir, split="train"):
        packed_dir = Path(packed_dir)
        manifest = json.loads((packed_dir / f"{split}_manifest.json").read_text())

        self.split = split
        self.manifest = manifest
        self.object_ids = list(manifest["object_ids"])
        self.images = np.load(packed_dir / manifest["images"]["file"], mmap_mode="r")
        self.directions = np.load(packed_dir / manifest["directions"]["file"])

        # the packer writes a shared list when every object has the same views,
        # and a per-object mapping otherwise
        if "view_names" in manifest:
            shared = list(manifest["view_names"])
            self._view_names = {oid: shared for oid in self.object_ids}
        else:
            self._view_names = {
                oid: list(v) for oid, v in manifest["view_names_per_object"].items()
            }

        self.n_objects = len(self.object_ids)
        self.n_views = self.images.shape[1]
        assert self.images.shape[0] == self.n_objects, "manifest and images disagree"
        assert self.directions.shape[:2] == self.images.shape[:2]

    # -- single views ------------------------------------------------------

    def view_name(self, o: int, slot: int) -> str:
        return self._view_names[self.object_ids[o]][slot]

    def image(self, o: int, slot: int) -> torch.Tensor:
        """[3, 64, 64] float32 in [-1, 1] -- identical to what PackedDataset returns."""
        return packed_to_tensor(self.images[o, slot])

    def direction(self, o: int, slot: int) -> np.ndarray:
        """[3] unit vector from the origin to the camera."""
        return np.asarray(self.directions[o, slot])

    # -- pairs -------------------------------------------------------------

    def pose_cond(self, o: int, src_slot: int, tgt_slot: int) -> torch.Tensor:
        """
        The model's 6-number conditioning vector: source direction then target
        direction. Same order and same construction as `PackedDataset`; getting
        this backwards would silently train on the wrong pairing, which is why
        the repo tests it.
        """
        return torch.from_numpy(
            np.concatenate([self.directions[o, src_slot], self.directions[o, tgt_slot]])
        )

    def angle_deg(self, o: int, src_slot: int, tgt_slot: int) -> float:
        """
        Angle between the two camera directions, in degrees.

        This is the x-axis of every consistency plot. It is exactly the angle
        between camera positions because the radius is constant at 1.3 (checked
        by the packer), so direction is the whole pose.
        """
        d = float(np.dot(self.directions[o, src_slot], self.directions[o, tgt_slot]))
        return float(np.degrees(np.arccos(np.clip(d, -1.0, 1.0))))

    def angles_from(self, o: int, src_slot: int) -> np.ndarray:
        """Angle from one source view to every view of the object, vectorised."""
        dots = self.directions[o] @ self.directions[o, src_slot]
        return np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))

    def bin_by_angle(self, o: int, src_slot: int, n_bins: int, max_angle: float = 180.0):
        """
        Group every other view into angular-distance bins.

        Returns [(lo, hi, slot_indices)]. With 250 views per car the bins fill
        densely, which is what makes the per-bin error bars meaningful.
        """
        angles = self.angles_from(o, src_slot)
        edges = np.linspace(0, max_angle, n_bins + 1)
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            idx = np.where((angles >= lo) & (angles < hi))[0]
            out.append((float(lo), float(hi), idx[idx != src_slot]))
        return out


class AnglePairs(Dataset):
    """
    Training pairs restricted to a maximum angular separation, with
    PackedDataset's exact item contract:

        (src_img [3,64,64], tgt_img [3,64,64], d_pose [6], obj_id str)

    WHY THIS EXISTS
    ---------------
    `PackedDataset` draws its two views with `random.sample(views, 2)`, i.e.
    uniformly over the sphere. Two uniform points on a sphere separate with
    density proportional to sin(theta): the median separation is ~91 degrees
    and only ~1.2% of pairs fall below 10 degrees (measured, see diagnose.py
    test 1b).

    That makes almost every training example the HARD version of the problem --
    predicting a view that shares little or no visible surface with the source,
    which requires inventing unseen geometry. It is the regime 3DiM targets with
    far more compute, and it means the model essentially never gets to learn the
    easy case where most of the answer is already in the source pixels.

    Capping the separation turns the task into one that is learnable on a single
    consumer GPU, and gives a curriculum: train with a tight cap, widen it later
    if there is budget. It is a scope reduction, not a trick -- state the cap in
    any reported result, because a number measured at 60 degrees is not
    comparable to one measured over the full sphere.

    `min_angle` is available too, to exclude near-duplicate pairs if the cap is
    set very low (with 250 views the smallest separation is already ~10 degrees,
    so it is rarely needed).
    """

    def __init__(self, packed_dir, split="train", max_angle=60.0,
                 min_angle=0.0, seed=None):
        self.views = PackedViews(packed_dir, split)
        self.max_angle = float(max_angle)
        self.min_angle = float(min_angle)
        self.seed = seed
        self.n_objects = self.views.n_objects

    def __len__(self):
        return self.n_objects

    def __getitem__(self, idx):
        rng = (np.random if self.seed is None
               else np.random.default_rng(self.seed + idx))
        v = self.views
        n = v.n_views

        src = int(rng.integers(n) if hasattr(rng, "integers") else rng.randint(n))
        angles = v.angles_from(idx, src)

        ok = np.where((angles <= self.max_angle) &
                      (angles >= self.min_angle) &
                      (np.arange(n) != src))[0]
        if len(ok) == 0:
            # cap tighter than this object's smallest separation: fall back to
            # the nearest other view rather than silently dropping the sample
            order = np.argsort(angles)
            ok = np.array([int(o) for o in order if o != src][:1])

        tgt = int(ok[rng.integers(len(ok))] if hasattr(rng, "integers")
                  else ok[rng.randint(len(ok))])

        return (
            v.image(idx, src),
            v.image(idx, tgt),
            v.pose_cond(idx, src, tgt),
            v.object_ids[idx],
        )

    def angle_stats(self, samples=2000, seed=0):
        """Measured separation of the pairs this dataset actually produces."""
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(samples):
            o = int(rng.integers(self.n_objects))
            src = int(rng.integers(self.views.n_views))
            angles = self.views.angles_from(o, src)
            ok = np.where((angles <= self.max_angle) &
                          (angles >= self.min_angle) &
                          (np.arange(self.views.n_views) != src))[0]
            if len(ok):
                out.append(float(angles[ok[rng.integers(len(ok))]]))
        a = np.array(out)
        return {"n": len(a), "median": float(np.median(a)),
                "mean": float(a.mean()), "max": float(a.max()),
                "frac_under_10": float((a < 10).mean())}


class FixedPairs(Dataset):
    """
    Deterministic view pairs, with PackedDataset's exact item contract:

        (src_img [3,64,64], tgt_img [3,64,64], d_pose [6], obj_id str)

    so it is a drop-in substitute anywhere that tuple is consumed.

    The pair for index i is decided once at construction from `seed`, not drawn
    in `__getitem__`, so it is stable across epochs, processes, checkpoints and
    runs. Use this for validation, for preview grids, and for any number that
    goes in the writeup.

    pairs_per_object > 1 gives several fixed pairs per object, which is how to
    get a validation set larger than the object count without reintroducing
    randomness.
    """

    def __init__(self, packed_dir, split="val", pairs_per_object=1, seed=0,
                 max_objects=None, views=None, max_angle=None, min_angle=0.0):
        """
        max_angle: cap the separation of the fixed pairs, in degrees.

        Pass the SAME cap the model trained with (see AnglePairs). Evaluating a
        model trained within 60 degrees on pairs drawn from the whole sphere
        measures out-of-distribution behaviour and understates it badly, and
        that comparison is the easiest one to get wrong by accident.
        """
        self.views_src = PackedViews(packed_dir, split)
        self.max_angle = max_angle
        n_obj = self.views_src.n_objects
        if max_objects:
            n_obj = min(n_obj, max_objects)

        rng = np.random.default_rng(seed)
        slot_pool = np.arange(self.views_src.n_views) if views is None else np.asarray(views)

        self.pairs = []
        for o in range(n_obj):
            for _ in range(pairs_per_object):
                if max_angle is None:
                    s, t = rng.choice(slot_pool, size=2, replace=False)
                else:
                    s = int(rng.choice(slot_pool))
                    angles = self.views_src.angles_from(o, s)
                    ok = np.array([c for c in slot_pool
                                   if c != s and min_angle <= angles[c] <= max_angle])
                    if len(ok) == 0:
                        order = np.argsort(angles)
                        ok = np.array([int(c) for c in order if c != s][:1])
                    t = int(rng.choice(ok))
                self.pairs.append((o, int(s), int(t)))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        o, s, t = self.pairs[idx]
        v = self.views_src
        return (
            v.image(o, s),
            v.image(o, t),
            v.pose_cond(o, s, t),
            v.object_ids[o],
        )

    def angles(self):
        return np.array([
            self.views_src.angle_deg(o, s, t) for o, s, t in self.pairs
        ])


# ---------------------------------------------------------------------------
# contract check, run once at the start of training
# ---------------------------------------------------------------------------

def verify_batch(src_img, tgt_img, d_pose, tol=1e-3):
    """
    Assert the data contract the model relies on, on a real batch.

    The packer already validates the raw data thoroughly (radius 1.3, unit
    directions, RGBA, alpha 255, no ragged splits). What is NOT checked
    anywhere upstream is that what arrives at the model still satisfies it --
    a wrong permute or a missed normalisation would pass every test in the data
    repo and produce a model that trains to nothing. Three cheap assertions
    close that gap.
    """
    assert src_img.shape == tgt_img.shape, (src_img.shape, tgt_img.shape)
    assert src_img.shape[1:] == (3, 64, 64), src_img.shape
    assert d_pose.shape == (src_img.shape[0], 6), d_pose.shape

    for name, x in (("src", src_img), ("tgt", tgt_img)):
        assert x.dtype == torch.float32, f"{name} dtype {x.dtype}"
        assert -1 - tol <= x.min() and x.max() <= 1 + tol, (
            f"{name} out of [-1, 1]: [{x.min():.4f}, {x.max():.4f}]"
        )

    # both halves of d_pose must be unit vectors; a non-unit half means the
    # pose went through a transform it should not have
    for half, sl in (("source", slice(0, 3)), ("target", slice(3, 6))):
        norms = d_pose[:, sl].norm(dim=1)
        assert (norms - 1).abs().max() < 1e-3, (
            f"{half} directions are not unit: max deviation "
            f"{(norms - 1).abs().max():.2e}"
        )

    return {
        "batch": int(src_img.shape[0]),
        "range": (float(src_img.min()), float(src_img.max())),
        "mean_angle_deg": float(
            torch.rad2deg(
                torch.acos(
                    (d_pose[:, :3] * d_pose[:, 3:]).sum(1).clamp(-1, 1)
                )
            ).mean()
        ),
    }
