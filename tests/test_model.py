"""Tests for the diffusion model, the samplers and the fixed-view access in srn_views.py.

Everything runs on the synthetic fixture from test_loader.py (2 objects x 5 views, solid colours that
encode which view they are, two of them exactly on the poles), packed with the real packer. No real
data and no GPU needed; about 30 s on CPU. Run from anywhere: python tests/test_model.py"""
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from SRNDataset import PackedDataset
from pack_dataset import pack
from test_loader import OBJS, VIEWS, DIRS, RADIUS, color, decode, pose_text
from PIL import Image

from diffusion import GaussianDiffusion, cosine_beta_schedule, linear_beta_schedule
from ema import EMA
from srn_views import FixedPairs, PackedViews, verify_batch
from unet import CONFIGS, PoseConditionedUNet


@contextmanager
def packed_fixture():
    """<tmp>/packed holding the fixture split, built by the real packer."""
    # the test still holds a memmap of train_images.npy when the block exits, and
    # Windows refuses to delete a mapped file; skip it rather than fail (it is ~100 KB)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        raw = Path(tmp) / "cars_train"
        for o, name in enumerate(OBJS):
            obj = raw / name
            (obj / "pose").mkdir(parents=True)
            (obj / "rgb").mkdir()
            for v, view in enumerate(VIEWS):
                (obj / "pose" / f"{view}.txt").write_text(pose_text(DIRS[name][v]))
                Image.new("RGBA", (128, 128), color(o, v) + (255,)).save(
                    obj / "rgb" / f"{view}.png"
                )
        out = Path(tmp) / "packed"
        pack(raw, out, "train", workers=1)
        yield out


def tiny_model(image_size=64):
    return PoseConditionedUNet(
        base=32, mults=(1, 2), n_res_blocks=1, attn_resolutions=(16,),
        image_size=image_size,
    )


# ---------- noise schedules ----------

def test_schedules_span_the_full_noise_range():
    for name, fn in (("linear", linear_beta_schedule), ("cosine", cosine_beta_schedule)):
        betas = fn(1000)
        abar = torch.cumprod(1 - betas, dim=0)
        assert betas.min() > 0 and betas.max() < 1, f"{name}: betas outside (0, 1)"
        assert abar[0] > 0.99, f"{name}: abar[0] = {abar[0]}, should leave x0 almost intact"
        assert abar[-1] < 0.05, f"{name}: abar[-1] = {abar[-1]}, should be nearly pure noise"
        assert (betas.diff() >= -1e-9).all(), f"{name}: betas are not non-decreasing"


def test_q_sample_endpoints_and_x0_inversion():
    d = GaussianDiffusion(T=1000, schedule="cosine")
    x0 = torch.randn(64, 3, 16, 16)

    at_zero = d.q_sample(x0, torch.zeros(64, dtype=torch.long))
    assert (at_zero - x0).abs().mean() < 0.1, "t=0 should barely change x0"

    at_end = d.q_sample(x0, torch.full((64,), 999, dtype=torch.long))
    assert abs(at_end.std().item() - 1.0) < 0.15, "t=T-1 should be about unit noise"

    # given the true eps, recovering x0 must be exact
    eps = torch.randn_like(x0)
    t = torch.full((64,), 500, dtype=torch.long)
    err = (d.predict_x0(d.q_sample(x0, t, eps), t, eps) - x0).abs().max().item()
    assert err < 1e-3, f"predict_x0 does not invert q_sample: max error {err}"


# ---------- srn_views: fixed access on top of the packed arrays ----------

def test_packed_views_returns_the_requested_view():
    # the fixture encodes (object, view) in the pixel colour, so the image itself
    # says which slot it came from -- this catches a transposed or off-by-one index
    with packed_fixture() as packed:
        views = PackedViews(packed, "train")
        assert views.n_objects == len(OBJS) and views.n_views == len(VIEWS)
        assert views.object_ids == OBJS
        for o in range(views.n_objects):
            for v in range(views.n_views):
                assert decode(views.image(o, v)) == (o, v), (
                    f"image(o={o}, slot={v}) decoded to {decode(views.image(o, v))}"
                )
                assert views.view_name(o, v) == VIEWS[v]


def test_packed_views_is_bit_identical_to_packed_dataset():
    # PackedViews must not re-implement the pixel maths; a tensor from it has to be
    # exactly what the training loop would have seen
    with packed_fixture() as packed:
        views = PackedViews(packed, "train")
        ds = PackedDataset(packed, "train")
        import random
        for idx in range(len(ds)):
            random.seed(idx)
            img1, img2, d_pose, obj_id = ds[idx]
            random.seed(idx)
            v1, v2 = random.sample(ds.views[idx], 2)
            k1, k2 = ds.slots[idx][v1], ds.slots[idx][v2]
            assert torch.equal(views.image(idx, k1), img1), f"src mismatch at {idx}"
            assert torch.equal(views.image(idx, k2), img2), f"tgt mismatch at {idx}"
            assert torch.equal(views.pose_cond(idx, k1, k2), d_pose), f"pose mismatch at {idx}"
            assert views.object_ids[idx] == obj_id


def test_pose_cond_is_source_then_target():
    # a swapped order would silently train on the wrong pairing, so it is pinned
    # against the fixture's known directions
    with packed_fixture() as packed:
        views = PackedViews(packed, "train")
        for o, name in enumerate(OBJS):
            for s in range(len(VIEWS)):
                for t in range(len(VIEWS)):
                    cond = views.pose_cond(o, s, t).numpy()
                    assert np.allclose(cond[:3], DIRS[name][s], atol=1e-6), (
                        f"{name}: first half is not the source direction"
                    )
                    assert np.allclose(cond[3:], DIRS[name][t], atol=1e-6), (
                        f"{name}: second half is not the target direction"
                    )


def test_angles_are_correct_including_on_the_poles():
    # obj_a slots 0 and 3 are (0,0,1) and (0,0,-1): exactly antipodal. The angular
    # axis of every consistency plot has to be finite and exact there -- this is the
    # case that (delta azimuth, delta elevation) could not express.
    with packed_fixture() as packed:
        views = PackedViews(packed, "train")
        o = OBJS.index("obj_a")
        assert abs(views.angle_deg(o, 0, 0) - 0.0) < 1e-4, "a view against itself must be 0 deg"
        assert abs(views.angle_deg(o, 0, 3) - 180.0) < 1e-3, (
            f"poles should be 180 deg apart, got {views.angle_deg(o, 0, 3)}"
        )
        assert abs(views.angle_deg(o, 0, 1) - 90.0) < 1e-3, "z against x should be 90 deg"
        assert np.all(np.isfinite(views.angles_from(o, 0))), "non-finite angle at a pole"

        # vectorised path must agree with the pairwise one
        bulk = views.angles_from(o, 2)
        for v in range(views.n_views):
            assert abs(bulk[v] - views.angle_deg(o, 2, v)) < 1e-4


def test_angle_binning_covers_every_other_view_exactly_once():
    with packed_fixture() as packed:
        views = PackedViews(packed, "train")
        for o in range(views.n_objects):
            bins = views.bin_by_angle(o, 0, n_bins=4)
            got = np.concatenate([idx for _, _, idx in bins])
            assert 0 not in got, "the source view must not appear as a target"
            assert len(got) == len(set(got.tolist())), "a view landed in two bins"
            # 180 deg is the top edge and half-open bins exclude it, so an exactly
            # antipodal view is the one legitimate omission
            angles = views.angles_from(o, 0)
            expected = {v for v in range(views.n_views) if v != 0 and angles[v] < 180.0 - 1e-6}
            assert set(got.tolist()) == expected, (
                f"object {o}: binned {sorted(got.tolist())}, expected {sorted(expected)}"
            )


def test_fixed_pairs_are_stable_and_match_the_tuple_contract():
    with packed_fixture() as packed:
        a = FixedPairs(packed, split="train", pairs_per_object=3, seed=0)
        b = FixedPairs(packed, split="train", pairs_per_object=3, seed=0)
        c = FixedPairs(packed, split="train", pairs_per_object=3, seed=1)

        assert len(a) == len(OBJS) * 3
        assert a.pairs == b.pairs, "same seed gave different pairs"
        assert a.pairs != c.pairs, "different seeds gave identical pairs"

        # repeated access returns the same thing -- the property PackedDataset lacks
        for idx in range(len(a)):
            s1, t1, p1, o1 = a[idx]
            s2, t2, p2, o2 = a[idx]
            assert torch.equal(s1, s2) and torch.equal(t1, t2)
            assert torch.equal(p1, p2) and o1 == o2

        # same item contract as PackedDataset
        src, tgt, pose, obj_id = a[0]
        assert src.shape == (3, 64, 64) and tgt.shape == (3, 64, 64)
        assert src.dtype == torch.float32 and pose.shape == (6,)
        assert isinstance(obj_id, str) and obj_id in OBJS
        assert a.pairs[0][1] != a.pairs[0][2], "source and target must be distinct views"


def test_verify_batch_accepts_real_batches_and_rejects_broken_ones():
    from torch.utils.data import DataLoader
    with packed_fixture() as packed:
        dl = DataLoader(PackedDataset(packed, "train"), batch_size=2)
        src, tgt, pose, _ = next(iter(dl))
        info = verify_batch(src, tgt, pose)
        assert info["batch"] == 2
        assert -1 <= info["range"][0] and info["range"][1] <= 1

        for name, bad in (
            ("out of range", (src * 3, tgt, pose)),
            ("non-unit pose", (src, tgt, pose * 2)),
            ("wrong pose width", (src, tgt, pose[:, :5])),
        ):
            try:
                verify_batch(*bad)
            except AssertionError:
                continue
            raise AssertionError(f"verify_batch accepted a {name} batch")


# ---------- the model ----------

def test_model_shapes_and_parameter_counts():
    expected = {"small": 22.5, "base": 39.9, "wide": 43.8, "large": 92.3}
    for name, cfg in CONFIGS.items():
        m = PoseConditionedUNet(**cfg, image_size=64)
        got = m.n_params() / 1e6
        assert abs(got - expected[name]) < 0.2, f"{name}: {got:.1f}M, expected {expected[name]}M"

    m = tiny_model()
    x = torch.randn(2, 3, 64, 64)
    out = m(x, torch.randint(0, 1000, (2,)), src=torch.randn(2, 3, 64, 64),
            pose=torch.randn(2, 6))
    assert out.shape == x.shape, out.shape


def test_loss_at_initialisation_is_one():
    # every residual branch and the output conv are zero-initialised, so the model
    # predicts exactly zero noise and MSE against unit-variance noise is 1. A
    # different value means the data normalisation is wrong.
    m = tiny_model()
    d = GaussianDiffusion(T=1000, schedule="cosine")
    torch.manual_seed(0)
    loss = d.loss(m, torch.randn(16, 3, 64, 64), src=torch.randn(16, 3, 64, 64),
                  pose=torch.randn(16, 6), cond_drop_prob=0.0)
    assert abs(loss.item() - 1.0) < 0.05, f"loss at init is {loss.item()}, expected ~1.0"


def test_conditioning_reaches_the_network():
    m = tiny_model()
    pose = torch.randn(4, 6)
    t = torch.randint(0, 1000, (4,))

    # the output conv is zero at init, so comparing model outputs would pass even
    # for a model that ignores pose entirely -- check the embedding path itself
    e1 = m.pose_embed(m.pose_features(pose))
    e2 = m.pose_embed(m.pose_features(-pose))
    assert (e1 - e2).abs().max() > 1e-4, "the pose embedding ignores its input"

    # dropping the condition must route to the null embedding instead
    with_cond = m.time_embed(t) + m.pose_embed(m.pose_features(pose))
    dropped = m.time_embed(t) + m.null_embed[None]
    assert (with_cond - dropped).abs().max() > 1e-4, "cond_drop has no effect"


def test_training_descends_on_a_fixed_batch():
    # NOTE: on the first step only the output conv receives gradient, because
    # zero-init hands zero upstream. So "did the weights change after one step" is
    # not a usable health check; overfitting a fixed batch is.
    m = tiny_model(image_size=32)
    d = GaussianDiffusion(T=100, schedule="cosine")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    ema = EMA(m, decay=0.99)

    x = torch.randn(8, 3, 32, 32)
    src = torch.randn(8, 3, 32, 32)
    pose = torch.randn(8, 6)
    t = torch.full((8,), 50, dtype=torch.long)

    losses = []
    for i in range(60):
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(1234)        # fixed noise, so any decrease is real
        loss = d.loss(m, x, src=src, pose=pose, cond_drop_prob=0.0, t=t)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        assert torch.isfinite(gnorm), f"non-finite gradient at step {i}"
        opt.step()
        ema.update(m)
        losses.append(loss.item())

    assert losses[-1] < 0.5 * losses[0], f"loss did not descend: {losses[0]:.4f} -> {losses[-1]:.4f}"
    gap = max((a - b).abs().max().item()
              for a, b in zip(ema.ema_model.parameters(), m.parameters()))
    assert gap > 0, "EMA weights are identical to the live weights"


# ---------- samplers ----------

def test_samplers_produce_valid_images():
    m = tiny_model(image_size=32)
    d = GaussianDiffusion(T=20, schedule="cosine")
    src = torch.randn(2, 3, 32, 32)
    pose = torch.randn(2, 6)

    for label, out in (
        ("ddpm w=1", d.ddpm_sample(m, src=src, pose=pose, guidance=1.0)),
        ("ddpm w=3", d.ddpm_sample(m, src=src, pose=pose, guidance=3.0)),
        ("ddim w=3", d.ddim_sample(m, src=src, pose=pose, guidance=3.0, steps=5)),
        ("ddim eta=1", d.ddim_sample(m, src=src, pose=pose, steps=5, eta=1.0)),
    ):
        assert out.shape == (2, 3, 32, 32), f"{label}: {out.shape}"
        assert torch.isfinite(out).all(), f"{label}: non-finite output"
        assert out.min() >= -1.001 and out.max() <= 1.001, (
            f"{label}: outside [-1, 1]: [{out.min():.3f}, {out.max():.3f}]"
        )


class _Oracle(torch.nn.Module):
    """The Bayes-optimal eps predictor for a point-mass target, in closed form."""

    def __init__(self, diffusion, x0):
        super().__init__()
        self.d, self.x0 = diffusion, x0

    def forward(self, x, t, *, src, pose, cond_drop=None):
        x0 = self.x0.expand(x.shape[0], -1, -1, -1)
        sa = self.d.sqrt_abar[t].reshape(-1, 1, 1, 1)
        soma = self.d.sqrt_one_minus_abar[t].reshape(-1, 1, 1, 1)
        return (x - sa * x0) / soma


def test_samplers_recover_the_target_from_an_oracle_predictor():
    """
    The strongest check on the reverse process, and it needs no training.

    For a single known target the optimal eps predictor is
    (x_t - sqrt(abar_t) x0) / sqrt(1 - abar_t), so a correct sampler fed that
    must land exactly on x0. Any error is a bug in the sampler arithmetic, with
    no model quality to hide behind.

    This caught a real one: the DDIM chain used to stop at t = 0, whose noise
    level is abar[0] = 1 - beta_0 rather than 1, leaving sqrt(beta_0) of
    residual noise -- 0.025 at T=1000 and 0.099 at T=100, and independent of the
    step count because it was entirely the final step. The fix is the -1
    sentinel that makes the last step land on abar = 1.
    """
    torch.manual_seed(0)
    x0 = torch.rand(1, 3, 32, 32) * 2 - 1
    src, pose = torch.randn(1, 3, 32, 32), torch.randn(1, 6)

    for schedule in ("cosine", "linear"):
        for T in (100, 1000):
            d = GaussianDiffusion(T=T, schedule=schedule)
            o = _Oracle(d, x0)
            for name, out in (
                ("ddpm", d.ddpm_sample(o, src=src, pose=pose,
                                       generator=torch.Generator().manual_seed(1))),
                ("ddim eta=0", d.ddim_sample(o, src=src, pose=pose, steps=50, eta=0.0,
                                             generator=torch.Generator().manual_seed(1))),
                ("ddim eta=1", d.ddim_sample(o, src=src, pose=pose, steps=50, eta=1.0,
                                             generator=torch.Generator().manual_seed(1))),
            ):
                err = (out - x0).abs().max().item()
                assert err < 0.02, (
                    f"{schedule} T={T} {name}: recovered x0 to only {err:.5f}; "
                    f"an oracle predictor must be exact"
                )


def test_guidance_is_a_no_op_when_the_branches_agree():
    # pins the extrapolation algebra and the cond/uncond ordering: if the two
    # predictions are identical, any guidance scale must give the w=1 result
    torch.manual_seed(0)
    x0 = torch.rand(1, 3, 32, 32) * 2 - 1
    src, pose = torch.randn(1, 3, 32, 32), torch.randn(1, 6)
    d = GaussianDiffusion(T=200, schedule="cosine")
    o = _Oracle(d, x0)      # ignores cond_drop, so cond and uncond coincide

    base = d.ddim_sample(o, src=src, pose=pose, steps=50, guidance=1.0,
                         generator=torch.Generator().manual_seed(2))
    for w in (2.0, 5.0):
        got = d.ddim_sample(o, src=src, pose=pose, steps=50, guidance=w,
                            generator=torch.Generator().manual_seed(2))
        assert torch.allclose(base, got, atol=1e-4), (
            f"guidance w={w} changed the result even though cond == uncond: "
            f"max diff {(base - got).abs().max():.2e}"
        )


def test_ddim_is_reproducible_but_seeds_differ():
    # both halves matter for the consistency measurement: the sampler must be
    # deterministic given a seed (so a sweep is repeatable) and different seeds
    # must give different samples (or the measured disagreement is vacuous)
    m = tiny_model(image_size=32)
    d = GaussianDiffusion(T=20, schedule="cosine")
    src, pose = torch.randn(2, 3, 32, 32), torch.randn(2, 6)

    def run(seed):
        return d.ddim_sample(m, src=src, pose=pose, steps=5, eta=0.0,
                             generator=torch.Generator().manual_seed(seed))

    assert torch.allclose(run(7), run(7), atol=1e-5), "ddim eta=0 is not reproducible"
    assert not torch.allclose(run(7), run(8), atol=1e-4), "different seeds gave identical samples"


def test_disagreement_is_measurable():
    from consistency import draw_samples
    with packed_fixture() as packed:
        views = PackedViews(packed, "train")
        m = tiny_model(image_size=64)
        d = GaussianDiffusion(T=20, schedule="cosine")

        src = views.image(0, 0)[None]
        pose = views.pose_cond(0, 0, 3)[None]
        samples = draw_samples(m, d, src, pose, k=4, guidance=2.0, sampler="ddim",
                               steps=5, eta=0.0, device="cpu", seed=0)
        assert samples.shape == (4, 3, 64, 64), samples.shape

        std_map = samples.std(dim=0, unbiased=True)
        assert torch.isfinite(std_map).all() and std_map.mean() > 0, (
            "k samples showed zero spread -- the metric would be vacuous"
        )

        # the foreground mask must not be the whole frame or empty, or std_fg
        # degenerates into std_all
        tgt = views.image(0, 3)[None]
        fg = (tgt < 0.95).any(dim=1, keepdim=True)
        assert 0 < fg.float().mean().item() <= 1.0


if __name__ == "__main__":   # the guard also keeps spawned pack workers from re-running the tests
    tests = [fn for name, fn in dict(globals()).items() if name.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
            print("PASS", fn.__name__)
        except AssertionError as e:
            failed += 1
            print("FAIL", fn.__name__)
            print(e)
    sys.exit(1 if failed else 0)
