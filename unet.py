"""
The only trained component: a UNet that predicts the noise added to a target
view, conditioned on a source view and a camera pose pair.

Conditioning enters by two routes, which is the design decision worth
defending in the writeup:

  1. The source image is CONCATENATED to the noisy target along channels
     (6 channels in, 3 out). Pixel-aligned, so the network can copy texture
     directly from the source wherever the two views overlap. No encoder is
     needed, which matters because nothing here is pretrained.

  2. The pose pair is embedded and ADDED to the timestep embedding, so it
     reaches every residual block through the existing FiLM path. Global
     information -- "where is the camera" is not a per-pixel fact -- and it
     reuses machinery the network already has rather than adding cross-attention.

Pose is represented as two unit direction vectors (6 numbers), not as
(delta_theta, delta_phi). Spherical angle differences are degenerate at the
poles and discontinuous across the 0/2pi wrap, and ShapeNet-SRN cameras cover
the whole sphere, so the angular parameterisation would feed the network a
discontinuous function of a continuous camera motion. See data.py.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

class SinusoidalPosEmb(nn.Module):
    """Standard transformer-style positional encoding, applied to timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class FourierFeatures(nn.Module):
    """
    Random Fourier features for the pose vector.

    A raw 6-vector fed through an MLP gives the network a very low-frequency
    view of camera motion, and small pose changes produce nearly identical
    embeddings. Lifting to sin/cos at several frequencies makes nearby poses
    distinguishable -- the same reason NeRF encodes its input coordinates.
    """

    def __init__(self, in_dim: int, n_freqs: int = 8):
        super().__init__()
        self.n_freqs = n_freqs
        self.out_dim = in_dim * (2 * n_freqs + 1)
        self.register_buffer(
            "freqs", 2.0 ** torch.arange(n_freqs, dtype=torch.float32) * math.pi
        )

    def forward(self, x):                      # (B, in_dim)
        proj = x[..., None] * self.freqs       # (B, in_dim, n_freqs)
        feats = torch.cat([proj.sin(), proj.cos()], dim=-1).flatten(1)
        return torch.cat([x, feats], dim=-1)


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------

def norm(ch: int, max_groups: int = 32):
    """
    GroupNorm with 32 groups where possible (the DDPM default).

    GroupNorm requires the group count to divide the channel count, so a base
    width like 104 would otherwise crash at construction. Fall back to the
    largest divisor at or below max_groups.
    """
    g = next((g for g in range(min(max_groups, ch), 0, -1) if ch % g == 0), 1)
    return nn.GroupNorm(g, ch)


class ResBlock(nn.Module):
    """
    Residual block with scale-shift (adaptive group norm) conditioning.

    The conditioning embedding produces a per-channel scale and shift applied
    after the second normalisation. This is the 'improved DDPM' variant and
    conditions more strongly than simply adding the embedding to the features.
    """

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        self.emb_proj = nn.Linear(emb_dim, out_ch * 2)

        self.norm2 = norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        # zero-init the output conv so the block starts as the identity
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))

        scale, shift = self.emb_proj(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift

        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """
    Multi-head self-attention over all spatial positions.

    Only used at 16x16 and below: attention is quadratic in pixel count, so at
    64x64 (4096 tokens) it would dominate both memory and time. Its job here is
    long-range coherence -- making the far side of a car agree with the near
    side -- which convolutions alone struggle with.
    """

    def __init__(self, ch: int, n_heads: int = 4):
        super().__init__()
        assert ch % n_heads == 0
        self.n_heads = n_heads
        self.norm = norm(ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)

        def heads(z):
            return z.reshape(B, self.n_heads, C // self.n_heads, H * W).transpose(-1, -2)

        out = F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
        out = out.transpose(-1, -2).reshape(B, C, H, W)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    """Nearest-neighbour then conv -- avoids the checkerboard artefacts of transposed conv."""

    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class PoseConditionedUNet(nn.Module):
    """
    Args:
        base:            channel width at full resolution
        mults:           channel multiplier per resolution level
        n_res_blocks:    residual blocks per level
        attn_resolutions: spatial sizes at which to insert self-attention
        pose_dim:        length of the pose conditioning vector (6 by default)
        image_size:      used only to work out which levels get attention

    Forward signature matches what diffusion.py expects:
        model(x_t, t, src=..., pose=..., cond_drop=...)
    """

    def __init__(
        self,
        base: int = 128,
        mults=(1, 2, 2, 4),
        n_res_blocks: int = 2,
        attn_resolutions=(16, 8),
        pose_dim: int = 6,
        image_size: int = 64,
        dropout: float = 0.0,
        n_heads: int = 4,
    ):
        super().__init__()
        self.image_size = image_size
        self.pose_dim = pose_dim
        emb_dim = base * 4

        # --- conditioning path ---
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(base),
            nn.Linear(base, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

        self.pose_features = FourierFeatures(pose_dim, n_freqs=8)
        self.pose_embed = nn.Sequential(
            nn.Linear(self.pose_features.out_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        # learned stand-in for "no condition", used by classifier-free guidance
        self.null_embed = nn.Parameter(torch.zeros(emb_dim))

        # --- input: noisy target (3) concatenated with source view (3) ---
        self.in_conv = nn.Conv2d(6, base, 3, padding=1)

        # --- encoder ---
        self.down_blocks = nn.ModuleList()
        skip_channels = [base]
        ch = base
        res = image_size
        for level, mult in enumerate(mults):
            out_ch = base * mult
            for _ in range(n_res_blocks):
                block = nn.ModuleList([ResBlock(ch, out_ch, emb_dim, dropout)])
                ch = out_ch
                if res in attn_resolutions:
                    block.append(AttentionBlock(ch, n_heads))
                self.down_blocks.append(block)
                skip_channels.append(ch)
            if level != len(mults) - 1:
                self.down_blocks.append(nn.ModuleList([Downsample(ch)]))
                skip_channels.append(ch)
                res //= 2

        # --- middle ---
        self.mid_block1 = ResBlock(ch, ch, emb_dim, dropout)
        self.mid_attn = AttentionBlock(ch, n_heads)
        self.mid_block2 = ResBlock(ch, ch, emb_dim, dropout)

        # --- decoder ---
        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(mults))):
            out_ch = base * mult
            for i in range(n_res_blocks + 1):
                block = nn.ModuleList(
                    [ResBlock(ch + skip_channels.pop(), out_ch, emb_dim, dropout)]
                )
                ch = out_ch
                if res in attn_resolutions:
                    block.append(AttentionBlock(ch, n_heads))
                if level != 0 and i == n_res_blocks:
                    block.append(Upsample(ch))
                    res *= 2
                self.up_blocks.append(block)

        # --- output ---
        self.out_norm = norm(ch)
        self.out_conv = nn.Conv2d(ch, 3, 3, padding=1)
        # zero-init so the model predicts zero noise at step 0 of training
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x, t, *, src, pose, cond_drop=None):
        """
        x:         (B, 3, H, W) noisy target view
        t:         (B,) integer timesteps
        src:       (B, 3, H, W) clean source view
        pose:      (B, pose_dim) camera conditioning
        cond_drop: (B,) bool -- True means replace the condition with the
                   learned null embedding (classifier-free guidance)
        """
        B = x.shape[0]
        if cond_drop is None:
            cond_drop = torch.zeros(B, dtype=torch.bool, device=x.device)
        mask = (~cond_drop).to(x.dtype)[:, None]          # (B, 1)

        emb = self.time_embed(t)
        pose_emb = self.pose_embed(self.pose_features(pose))

        # where the condition is dropped, substitute the null embedding and
        # blank the source image, so the unconditional branch really is
        # unconditional in both routes
        emb = emb + mask * pose_emb + (1 - mask) * self.null_embed[None, :]
        src = src * mask[:, :, None, None]

        h = self.in_conv(torch.cat([x, src], dim=1))
        skips = [h]

        for block in self.down_blocks:
            for layer in block:
                h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h)
            skips.append(h)

        h = self.mid_block1(h, emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, emb)

        for block in self.up_blocks:
            h = torch.cat([h, skips.pop()], dim=1)
            for layer in block:
                h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h)

        return self.out_conv(F.silu(self.out_norm(h)))


# Presets, ordered by parameter count. `base` is the default: it is the DDPM
# CIFAR-10 architecture widened to 64x64, and at 39.9M it matches the ~35M the
# proposal commits to. Drop to `small` if memory is tight; `large` will not fit
# 16 GB at batch 32.
CONFIGS = {
    "small": dict(base=96,  mults=(1, 2, 2, 2), n_res_blocks=2),   # 22.5M
    "base":  dict(base=128, mults=(1, 2, 2, 2), n_res_blocks=2),   # 39.9M
    "wide":  dict(base=96,  mults=(1, 2, 2, 4), n_res_blocks=2),   # 43.8M
    "large": dict(base=128, mults=(1, 2, 3, 4), n_res_blocks=2),   # 92.3M
}
