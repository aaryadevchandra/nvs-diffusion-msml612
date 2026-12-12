"""
Gaussian diffusion: schedules, forward process, samplers.

Nothing here is learned. The schedule is three precomputed arrays, the forward
process is one line, and the samplers are fixed formulas that call a network.
The only trainable object in this project is the UNet in unet.py.

Convention: images live in [-1, 1]. Timesteps are integers in [0, T).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _maybe_progress(iterable, desc, enabled):
    """tqdm if it is installed, otherwise the bare iterable."""
    if not enabled:
        return iterable
    try:
        from tqdm import tqdm
        return tqdm(list(iterable), desc=desc, leave=False)
    except ImportError:
        return iterable


# ---------------------------------------------------------------------------
# Noise schedules
# ---------------------------------------------------------------------------

def linear_beta_schedule(T: int, beta_start: float = 1e-4, beta_end: float = 0.02):
    """The original DDPM schedule (Ho et al. 2020). Tuned for T=1000."""
    scale = 1000 / T  # keep the schedule's shape if T changes
    return torch.linspace(beta_start * scale, beta_end * scale, T, dtype=torch.float64)


def cosine_beta_schedule(T: int, s: float = 0.008):
    """
    Cosine schedule from Nichol & Dhariwal 2021 ('Improved DDPM').

    Destroys information more slowly at the start, which matters at low
    resolution: the linear schedule makes 64x64 images nearly pure noise well
    before t = T, so the last few hundred steps teach the model nothing.
    """
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    abar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    abar = abar / abar[0]
    betas = 1 - abar[1:] / abar[:-1]
    return betas.clamp(max=0.999)


SCHEDULES = {"linear": linear_beta_schedule, "cosine": cosine_beta_schedule}


def _extract(arr: torch.Tensor, t: torch.Tensor, ndim: int):
    """Gather arr[t] and reshape to (B, 1, 1, 1) so it broadcasts over an image."""
    out = arr.gather(0, t)
    return out.reshape(-1, *([1] * (ndim - 1)))


# ---------------------------------------------------------------------------
# Diffusion process
# ---------------------------------------------------------------------------

class GaussianDiffusion(nn.Module):
    """
    Holds the schedule and implements:
      - q_sample:    the closed-form forward process (training)
      - loss:        epsilon-prediction MSE (training)
      - ddpm_sample / ddim_sample: the reverse process (generation)

    Classifier-free guidance lives in the samplers, not in training. Training
    only needs to sometimes drop the condition; see `cond_drop_prob` in train.py.
    """

    def __init__(self, T: int = 1000, schedule: str = "cosine"):
        super().__init__()
        self.T = T

        betas = SCHEDULES[schedule](T)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        abar_prev = F.pad(abar[:-1], (1, 0), value=1.0)

        def reg(name, x):
            self.register_buffer(name, x.to(torch.float32))

        reg("betas", betas)
        reg("alphas", alphas)
        reg("abar", abar)
        reg("abar_prev", abar_prev)

        # forward process coefficients
        reg("sqrt_abar", abar.sqrt())
        reg("sqrt_one_minus_abar", (1.0 - abar).sqrt())

        # x0 reconstruction from (x_t, eps)
        reg("sqrt_recip_abar", (1.0 / abar).sqrt())
        reg("sqrt_recipm1_abar", (1.0 / abar - 1.0).sqrt())

        # true posterior q(x_{t-1} | x_t, x_0)
        post_var = betas * (1.0 - abar_prev) / (1.0 - abar)
        reg("posterior_variance", post_var)
        # clipped because the t=0 entry is 0 and we take a log
        reg("posterior_log_variance", post_var.clamp(min=1e-20).log())
        reg("posterior_mean_coef1", betas * abar_prev.sqrt() / (1.0 - abar))
        reg("posterior_mean_coef2", (1.0 - abar_prev) * alphas.sqrt() / (1.0 - abar))

    # -- forward process ---------------------------------------------------

    def q_sample(self, x0, t, noise=None):
        """
        Jump straight to noise level t in one step:

            x_t = sqrt(abar_t) * x_0  +  sqrt(1 - abar_t) * eps

        This closed form is what makes training cheap -- no need to simulate
        the chain step by step.
        """
        if noise is None:
            noise = torch.randn_like(x0)
        return (
            _extract(self.sqrt_abar, t, x0.ndim) * x0
            + _extract(self.sqrt_one_minus_abar, t, x0.ndim) * noise
        )

    def loss(self, model, x0, *, src, pose, cond_drop_prob=0.1, t=None):
        """
        The whole training objective. Sample a random noise level, corrupt the
        target, ask the network which noise was added, take MSE.

        `cond_drop_prob` is the only thing classifier-free guidance needs at
        training time: with some probability the conditioning is replaced by a
        learned null embedding, so the same network also learns p(x) with no
        condition at all.
        """
        B = x0.shape[0]
        if t is None:
            t = torch.randint(0, self.T, (B,), device=x0.device)

        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)

        drop = torch.rand(B, device=x0.device) < cond_drop_prob
        eps_pred = model(x_t, t, src=src, pose=pose, cond_drop=drop)

        return F.mse_loss(eps_pred, noise)

    # -- reverse process ---------------------------------------------------

    def predict_x0(self, x_t, t, eps):
        return (
            _extract(self.sqrt_recip_abar, t, x_t.ndim) * x_t
            - _extract(self.sqrt_recipm1_abar, t, x_t.ndim) * eps
        )

    def _eps_with_guidance(self, model, x_t, t, src, pose, guidance):
        """
        Classifier-free guidance. Run the network twice -- once conditioned,
        once with the condition dropped -- and extrapolate away from the
        unconditional prediction:

            eps = eps_uncond + w * (eps_cond - eps_uncond)

        w = 1 is plain conditional sampling (no guidance). Larger w sharpens
        samples and reduces diversity, which is exactly the trade-off the
        consistency sweep in consistency.py is built to measure.
        """
        B = x_t.shape[0]
        if guidance == 1.0:
            drop = torch.zeros(B, dtype=torch.bool, device=x_t.device)
            return model(x_t, t, src=src, pose=pose, cond_drop=drop)

        # one batched forward pass over [conditional; unconditional]
        x_in = torch.cat([x_t, x_t], 0)
        t_in = torch.cat([t, t], 0)
        src_in = torch.cat([src, src], 0)
        pose_in = torch.cat([pose, pose], 0)
        drop_in = torch.cat(
            [
                torch.zeros(B, dtype=torch.bool, device=x_t.device),
                torch.ones(B, dtype=torch.bool, device=x_t.device),
            ],
            0,
        )
        eps_cond, eps_uncond = model(
            x_in, t_in, src=src_in, pose=pose_in, cond_drop=drop_in
        ).chunk(2, dim=0)
        return eps_uncond + guidance * (eps_cond - eps_uncond)

    @torch.no_grad()
    def ddpm_sample(self, model, *, src, pose, guidance=1.0, shape=None,
                    generator=None, clip_x0=True, progress=False):
        """
        The ancestral sampler. T network calls, one per step.

        Works through x0: predict eps, convert to an x0 estimate, clamp it to
        the valid image range, then take the exact posterior mean. Clamping is
        worth the extra line -- without it, early steps produce wild x0
        estimates that push the trajectory off the data manifold.
        """
        device = src.device
        shape = shape or (src.shape[0], 3, src.shape[2], src.shape[3])
        x = torch.randn(shape, device=device, generator=generator)

        for i in _maybe_progress(reversed(range(self.T)), "ddpm", progress):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = self._eps_with_guidance(model, x, t, src, pose, guidance)

            x0 = self.predict_x0(x, t, eps)
            if clip_x0:
                x0 = x0.clamp(-1, 1)

            mean = (
                _extract(self.posterior_mean_coef1, t, x.ndim) * x0
                + _extract(self.posterior_mean_coef2, t, x.ndim) * x
            )
            if i == 0:
                x = mean
            else:
                log_var = _extract(self.posterior_log_variance, t, x.ndim)
                noise = torch.randn(shape, device=device, generator=generator)
                x = mean + (0.5 * log_var).exp() * noise

        return x.clamp(-1, 1)

    @torch.no_grad()
    def ddim_sample(self, model, *, src, pose, guidance=1.0, steps=50, eta=0.0,
                    shape=None, generator=None, clip_x0=True, progress=False):
        """
        DDIM (Song et al. 2021). Same trained network, different sampler --
        you can switch between this and ddpm_sample after training with no
        retraining at all.

        eta=0 is deterministic given the initial noise, which makes it the
        wrong choice for the consistency experiment (variance across seeds
        would then only reflect the initial latent, not the sampling process).
        Use ddpm_sample, or eta=1, when measuring disagreement.
        """
        device = src.device
        shape = shape or (src.shape[0], 3, src.shape[2], src.shape[3])
        x = torch.randn(shape, device=device, generator=generator)

        # The chain has to END at abar = 1, i.e. a fully clean image. Stopping at
        # t_next = 0 instead leaves noise of magnitude sqrt(beta_0), because
        # abar[0] = 1 - beta_0, not 1. That residual is independent of the number
        # of steps (it is entirely the last one) and grows as T shrinks: with an
        # oracle noise predictor it is 0.025 at T=1000 and 0.099 at T=100, in
        # [-1, 1] units. The sentinel -1 is what makes the final step land on x0.
        # ddpm_sample gets this for free from abar_prev, whose leading entry is 1.
        times = torch.linspace(self.T - 1, 0, steps + 1).round().long().tolist()
        times = times + [-1]
        pairs = list(zip(times[:-1], times[1:]))

        for t_cur, t_next in _maybe_progress(pairs, "ddim", progress):
            t = torch.full((shape[0],), t_cur, device=device, dtype=torch.long)
            eps = self._eps_with_guidance(model, x, t, src, pose, guidance)

            x0 = self.predict_x0(x, t, eps)
            if clip_x0:
                x0 = x0.clamp(-1, 1)

            a_next = self.abar[t_next] if t_next >= 0 else torch.tensor(1.0, device=device)
            a_cur = self.abar[t_cur]

            if eta > 0:
                sigma = eta * (
                    ((1 - a_next) / (1 - a_cur)) * (1 - a_cur / a_next)
                ).clamp(min=0).sqrt()
            else:
                sigma = torch.zeros((), device=device)

            dir_coef = (1 - a_next - sigma**2).clamp(min=0).sqrt()
            x = a_next.sqrt() * x0 + dir_coef * eps
            # every step but the final one into abar = 1 is stochastic when eta > 0;
            # on that last step sigma is 0 anyway, so this only avoids a wasted draw
            if eta > 0 and t_next >= 0:
                x = x + sigma * torch.randn(shape, device=device, generator=generator)

        return x.clamp(-1, 1)
