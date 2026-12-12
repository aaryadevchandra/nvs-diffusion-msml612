"""
Exponential moving average of the weights.

Diffusion sampling is unusually sensitive to this -- the EMA copy produces
visibly better samples than the live weights throughout training, not just at
the end, because sampling chains together 1000 predictions and the raw weights
jitter from step to step. Always sample and evaluate from the EMA copy.
"""

import copy

import torch


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.9999, warmup: int = 1000):
        self.decay = decay
        self.warmup = warmup
        self.step = 0
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    def _current_decay(self):
        # ramp in, otherwise the first thousand steps are dominated by the
        # random initialisation
        if self.step < self.warmup:
            return min(self.decay, (1 + self.step) / (10 + self.step))
        return self.decay

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self._current_decay()
        for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.mul_(d).add_(p.detach(), alpha=1 - d)
        for ema_b, b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.copy_(b)
        self.step += 1

    def state_dict(self):
        return {"decay": self.decay, "step": self.step,
                "model": self.ema_model.state_dict()}

    def load_state_dict(self, sd):
        self.decay = sd["decay"]
        self.step = sd["step"]
        self.ema_model.load_state_dict(sd["model"])
