#! /usr/bin/env python

__author__ = "Omer Rochman, Carles Cantero Mitjans"

"""
    A diffusion model of whole windows of frames, trained without masks, that fills a mask at inference
    by sampling under the constraint of the visible pixels. The architecture and the sampler are those of
    the diffusion track of SpeckleNet designed by Omer Rochman, reimplemented here without external
    diffusion libraries and behind the masked-model contract of the package.

        prior      p(x) of windows of T frames, x (C, T, H, W), learnt by denoising at every noise level
        schedule   variance preserving, alpha_t = exp(t^2 log alpha_min), sigma_t = sqrt(1 - alpha_t^2 + sigma_min^2)
        denoiser   EDM preconditioning (Karras et al. 2022) of a video U-Net, an estimate of E[x | x_t]
        sampler    predictor-corrector, and after every step Predict-Project-Renoise (PPR; Rochman et al.
                   2026, arXiv 2601.21033): the noisy state is moved so that the denoised window matches the
                   visible pixels, then noised again to the level of the step

    It is the other way of using diffusion for inpainting from the region-aware model of ``diffusion.py``.
    That model is conditional, trained to fill masks, and takes the visible pixels and the context as
    input. This one is unconditional, so it never sees a mask in training and learns only what windows
    of speckle look like; the mask enters at inference, through the constraint, so one trained prior
    fills any mask and also generates new windows (``generate``).

    The video U-Net treats the frames as a batch for its 2-D convolutions, modulates every residual block
    by the noise level (scale, shift and gate from an embedding of log(sigma_t / alpha_t)), and mixes the
    frames by an attention over time whose queries and keys come from an embedding of the frame times and
    whose values are the feature maps. It is applied after every residual block, at every level.

    Departures from the original training, which used the SOAP optimiser, an exponential moving average
    of the weights and the real frame timestamps: here the optimiser is that of the Trainer, there is no
    moving average, and the times are the positions of the frames in the window (the windows of the data
    stage are consecutive frames, and the data stage does not store timestamps). Only the data bands are
    modelled; the context channels of the input are not used. The prior loss is computed on the working
    field of the masks.
"""

import math

import torch
from torch import nn

from .base import MaskedModel


def _standardize(x, dims=(-1, -2, -3)):
    """``x`` with zero mean and unit variance over ``dims`` (the channels and the pixels of each image)."""
    var, mean = torch.var_mean(x, dim=dims, keepdim=True)
    return (x - mean) * torch.rsqrt(var + 1e-5)


class Standardize(nn.Module):
    def forward(self, x):
        return _standardize(x)


class TimeEncoding(nn.Module):
    """Sinusoidal features of a scalar (``features // 2`` frequencies up to ``omega``) and a small MLP."""

    def __init__(self, features, omega=1e4):
        super().__init__()
        if int(features) % 2:
            raise ValueError(f"features must be even, got {features}")
        self.register_buffer("freqs", float(omega) ** (-torch.linspace(0, 1, int(features) // 2)), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(features, features), nn.SiLU(), nn.Linear(features, features))

    def forward(self, x):
        a = x[..., None].to(self.freqs.dtype) * self.freqs
        return self.mlp(torch.cat([a.sin(), a.cos()], dim=-1))


class Modulation(nn.Module):
    """Scale, shift and gate ``(N, C, 1, 1)`` each from the noise embedding ``(N, F)``; the last layer starts
    small so a block starts close to the identity."""

    def __init__(self, channels, features):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(features, features), nn.SiLU(), nn.Linear(features, 3 * channels))
        with torch.no_grad():
            self.mlp[-1].weight.mul_(0.1)

    def forward(self, emb):
        return self.mlp(emb)[..., None, None].chunk(3, dim=1)


class ModResBlock(nn.Module):
    """Residual block modulated by the noise level: ``(x + c f((1 + a) x + b)) / sqrt(1 + c^2)``."""

    def __init__(self, channels, features, kernel_size=3, dropout=0.0):
        super().__init__()
        p = (int(kernel_size) - 1) // 2
        self.modulation = Modulation(channels, features)
        self.block = nn.Sequential(Standardize(), nn.Conv2d(channels, channels, kernel_size, padding=p), nn.SiLU(),
                                   nn.Dropout(dropout) if dropout else nn.Identity(),
                                   nn.Conv2d(channels, channels, kernel_size, padding=p))

    def forward(self, x, emb):
        a, b, c = self.modulation(emb)
        y = self.block((a + 1) * x + b)
        return (x + c * y) * torch.rsqrt(1 + c**2)


class TimeAttention(nn.Module):
    """Attention over the T frames of a window. Queries and keys come from the time embedding ``(B, T, F)``,
    so the weights depend on when the frames were taken and not on their content; the values are the feature
    maps, and the heads are merged by a learnt weighting before the maps are mixed (residual)."""

    def __init__(self, features, heads=4, head_dim=32):
        super().__init__()
        self.heads, self.head_dim = int(heads), int(head_dim)
        self.to_qk = nn.Linear(features, 2 * self.heads * self.head_dim)
        self.merge = nn.Linear(self.heads, 1)

    def forward(self, x, ctx):
        B, T, F_ = ctx.shape
        q, k = self.to_qk(ctx).reshape(B, T, 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)   # (B, n, T, d) each
        attn = torch.softmax(q @ k.transpose(-1, -2) * self.head_dim**-0.5, dim=-1)                  # (B, n, T, T)
        w = torch.einsum("bnij,n->bij", attn, self.merge.weight[0])                                   # (B, T, T)
        return x + torch.einsum("bij,bcjhw->bcihw", w, x) + self.merge.bias


class VideoUNetBackbone(nn.Module):
    """``(x (B, C, T, H, W), noise level (B,), times (B, T)) -> (B, C_out, T, H, W)``.

    A 1x1 encoder and decoder around a U-Net whose levels hold ``blocks_per_layer`` pairs of a modulated
    residual block and a time attention, a strided convolution down and a transposed one up at every level
    (so H and W must be multiples of ``2 ** len(hidden_channels)``), and additive skips.
    """

    def __init__(self, in_channels, out_channels, hidden_channels=(64, 128, 256), blocks_per_layer=(2, 2, 2),
                 time_emb=64, kernel_size=3, dropout=0.0, add_coordinates=True, attn_heads=4, attn_head_dim=32):
        super().__init__()
        hidden, blocks = tuple(int(c) for c in hidden_channels), tuple(int(b) for b in blocks_per_layer)
        if len(hidden) != len(blocks):
            raise ValueError(f"hidden_channels {hidden} and blocks_per_layer {blocks} differ in length")
        k, p = int(kernel_size), (int(kernel_size) - 1) // 2
        self.levels = len(hidden)
        self.add_coordinates = bool(add_coordinates)
        cin = int(in_channels) + (2 if self.add_coordinates else 0)
        self.noise_encoding = TimeEncoding(time_emb)
        self.time_encoding = TimeEncoding(time_emb)
        self.encoder = nn.Sequential(nn.Conv2d(cin, hidden[0], 1), nn.SiLU(), nn.Conv2d(hidden[0], hidden[0], 1))
        self.decoder = nn.Sequential(nn.Conv2d(hidden[0], hidden[0], 1), nn.SiLU(), nn.Conv2d(hidden[0], out_channels, 1))

        def level(c, n):
            return (nn.ModuleList([ModResBlock(c, time_emb, k, dropout) for _ in range(n)]),
                    nn.ModuleList([TimeAttention(time_emb, attn_heads, attn_head_dim) for _ in range(n)]))

        self.down_res, self.down_attn, self.down = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i, (c, n) in enumerate(zip(hidden, blocks)):
            after = hidden[i + 1] if i + 1 < len(hidden) else c
            res, att = level(c, n)
            self.down_res.append(res)
            self.down_attn.append(att)
            self.down.append(nn.Sequential(nn.Conv2d(c, after, k, stride=2, padding=p), Standardize()))
        self.mid_res = ModResBlock(hidden[-1], time_emb, k, dropout)
        self.mid_attn = TimeAttention(time_emb, attn_heads, attn_head_dim)
        self.up, self.up_res, self.up_attn = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(len(hidden))):                                    # deepest level first
            c = hidden[i]
            after = hidden[i + 1] if i + 1 < len(hidden) else c
            self.up.append(nn.Sequential(Standardize(), nn.ConvTranspose2d(after, c, k, stride=2, padding=p, output_padding=1)))
            res, att = level(c, blocks[i])
            self.up_res.append(res)
            self.up_attn.append(att)

    @staticmethod
    def coordinates(H, W, like):
        """``(1, 2, 1, H, W)`` x and y in [-1, 1] about the centre of the frame."""
        y = (torch.arange(H, device=like.device, dtype=like.dtype) - (H - 1) / 2) / max((H - 1) / 2, 1)
        x = (torch.arange(W, device=like.device, dtype=like.dtype) - (W - 1) / 2) / max((W - 1) / 2, 1)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        return torch.stack([xx, yy])[None, :, None]

    def forward(self, x, noise, times):
        B, _, T, H, W = x.shape
        f = 2**self.levels
        if H % f or W % f:
            raise ValueError(f"frames of {H} x {W} px are not a multiple of {f} ({self.levels} levels)")
        if self.add_coordinates:
            x = torch.cat([x, self.coordinates(H, W, x).expand(B, -1, T, -1, -1)], dim=1)
        emb = self.noise_encoding(noise.reshape(B))
        emb = emb[:, None].expand(-1, T, -1).reshape(B * T, -1)                  # one level for the whole window
        ctx = self.time_encoding(times)                                          # (B, T, F)

        def to_frames(v):   # (B, C, T, H, W) -> (B T, C, H, W)
            return v.transpose(1, 2).reshape(B * T, *v.shape[1:2], *v.shape[-2:])

        def to_video(v):    # (B T, C, H, W) -> (B, C, T, H, W)
            return v.reshape(B, T, *v.shape[1:]).transpose(1, 2)

        h = self.encoder(to_frames(x))
        skips = []
        for res, att, down in zip(self.down_res, self.down_attn, self.down):
            for r, a in zip(res, att):
                h = to_frames(a(to_video(r(h, emb)), ctx))
            skips.append(h)
            h = down(h)
        h = to_frames(self.mid_attn(to_video(self.mid_res(h, emb)), ctx))
        for up, res, att in zip(self.up, self.up_res, self.up_attn):
            h = up(h) + skips.pop()
            for r, a in zip(res, att):
                h = r(to_frames(a(to_video(h), ctx)), emb)
        return to_video(self.decoder(h))


class VideoDiffusion(MaskedModel):
    """Unconditional diffusion prior of windows of frames, sampled under the visible pixels:
    ``forward(x, mask) -> (B, T, n_bands, H, W)``.

    Parameters
    ----------
    n_bands, n_context : int
        As :class:`MaskedModel`; the context channels are accepted and not used.
    window : int
        Frames of a window.
    hidden_channels, blocks_per_layer, time_emb, kernel_size, dropout, add_coordinates, attn_heads, attn_head_dim
        The video U-Net (:class:`VideoUNetBackbone`).
    alpha_min, sigma_min : float
        The variance-preserving schedule.
    sample_steps : int
        Predictor steps of the sampler, from t = 1 to t = 0.
    corrections, delta : int, float
        Langevin corrector steps per predictor step and their amplitude.
    opt_steps, num_proj, proj_lr, renoise
        PPR: Adam steps of every projection on the noisy state, projections per step, their learning rate, and
        whether the projected state is noised again to the level of the step.
    sample_seed : int
        Seed of the generator of the sampler (``reset_sampler`` rewinds it).

    Attributes
    ----------
    prior : bool
        True: the training step calls ``prior_loss`` on the clean window and does not use the mask.
    """

    window_based = True
    prior = True

    def __init__(self, n_bands=2, n_context=0, window=5, hidden_channels=(64, 128, 256), blocks_per_layer=(2, 2, 2),
                 time_emb=64, kernel_size=3, dropout=0.0, add_coordinates=True, attn_heads=4, attn_head_dim=32,
                 alpha_min=1e-3, sigma_min=1e-3, sample_steps=64, corrections=1, delta=0.01, opt_steps=1, num_proj=1,
                 proj_lr=0.1, renoise=True, sample_seed=0):
        super().__init__(n_bands, n_context)
        self.window = int(window)
        self.alpha_min, self.sigma_min = float(alpha_min), float(sigma_min)
        self.sample_steps, self.corrections, self.delta = int(sample_steps), int(corrections), float(delta)
        self.opt_steps, self.num_proj, self.proj_lr, self.renoise = int(opt_steps), int(num_proj), float(proj_lr), bool(renoise)
        self.sample_seed = int(sample_seed)
        self._sample_gen = None
        self.net = VideoUNetBackbone(self.n_bands, self.n_bands, hidden_channels, blocks_per_layer, time_emb, kernel_size,
                                     dropout, add_coordinates, attn_heads, attn_head_dim)

    # ---- the process ----

    def schedule(self, t):
        """``(alpha_t, sigma_t)`` at the times ``t`` in [0, 1]."""
        alpha = torch.exp(math.log(self.alpha_min) * t**2)
        return alpha, torch.sqrt(1 - alpha**2 + self.sigma_min**2)

    @staticmethod
    def _randn(shape, generator, like):
        dev = generator.device if generator is not None else torch.device("cpu")
        return torch.randn(shape, generator=generator, device=dev).to(device=like.device, dtype=like.dtype)

    def reset_sampler(self, seed=None):
        """Rewind the generator of the sampler to ``seed`` (``sample_seed`` by default)."""
        self._sample_gen = torch.Generator().manual_seed(self.sample_seed if seed is None else int(seed))

    def _times(self, B, T, like, times=None):
        if times is None:
            return torch.arange(T, device=like.device, dtype=like.dtype)[None].expand(B, -1)
        return times.to(device=like.device, dtype=like.dtype)

    def denoise(self, xt, t, times):
        """``E[x | x_t]`` for the noisy windows ``xt`` (B, C, T, H, W) at the times ``t`` (B,), with the EDM
        preconditioning of the network."""
        alpha, sigma = self.schedule(t.to(xt.dtype))
        a, s = alpha.reshape(-1, 1, 1, 1, 1), sigma.reshape(-1, 1, 1, 1, 1)
        norm = torch.rsqrt(a**2 + s**2)
        out = self.net(norm * xt, torch.log(sigma / alpha), times)
        return a / (a**2 + s**2) * xt + s * norm * out.to(xt.dtype)

    def prior_loss(self, target, field=None, generator=None, times=None):
        """Denoising loss of the clean windows ``target`` (B, T, C, H, W) at one random time per window,
        weighted by ``(alpha_t / sigma_t)^2 + 1`` and averaged over the pixels of ``field`` (H, W)."""
        x0 = target.transpose(1, 2).float()                                      # (B, C, T, H, W)
        B, _, T = x0.shape[:3]
        dev = generator.device if generator is not None else torch.device("cpu")
        t = torch.rand(B, generator=generator, device=dev).to(x0.device)
        alpha, sigma = self.schedule(t)
        a, s = alpha.reshape(-1, 1, 1, 1, 1), sigma.reshape(-1, 1, 1, 1, 1)
        xt = a * x0 + s * self._randn(x0.shape, generator, x0)
        err = (self.denoise(xt, t, self._times(B, T, x0, times)).float() - x0) ** 2 * ((a / s) ** 2 + 1)
        if field is None:
            return err.mean()
        w = field.to(device=err.device, dtype=err.dtype)
        return (err * w).sum() / (w.sum() * err[..., 0, 0].numel()).clamp_min(1.0)

    def predicted_mask(self, mask, T):
        """The mask as a boolean ``(B, T, n_bands, H, W)``: a ``(B, C, H, W)`` mask (or ``(B, H, W)``) is the same
        in every frame, a ``(B, T, C, H, W)`` mask is used as it is. Every hidden pixel is filled."""
        m = mask.to(torch.bool)
        if m.ndim == 5:
            return m
        if m.ndim == 3:
            m = m[:, None]
        if m.shape[1] == 1 and self.n_bands > 1:
            m = m.expand(-1, self.n_bands, -1, -1)
        return m[:, None].expand(-1, int(T), -1, -1, -1)

    def _project(self, xs, s, times, y, visible):
        """PPR projection: Adam steps on the noisy state ``xs`` so that its denoised window matches ``y`` on
        the ``visible`` pixels. Gradients reach the state only, never the weights. The squared error is
        averaged over every element, hidden ones included (as zeros), as in the original sampler: with
        gradients this small the epsilon of Adam makes the step depend on that normalisation."""
        with torch.enable_grad():
            xs = xs.detach().clone().requires_grad_(True)              # the caller's tensor is left as it was
            opt = torch.optim.Adam([xs], lr=self.proj_lr)
            for _ in range(self.opt_steps):
                loss = (((self.denoise(xs, s, times) - y) * visible) ** 2).mean()
                (grad,) = torch.autograd.grad(loss, xs)
                opt.zero_grad(set_to_none=True)
                xs.grad = grad
                opt.step()
        return xs.detach()

    def sample(self, shape, y=None, visible=None, times=None, steps=None, generator=None):
        """Windows ``(B, C, T, H, W)`` drawn from the prior; with ``y`` and ``visible`` (same shape, float 1 where
        the pixel is observed) every step ends with the PPR projection on them."""
        steps = max(1, int(self.sample_steps if steps is None else steps))
        if generator is None:
            if self._sample_gen is None:
                self.reset_sampler()
            generator = self._sample_gen
        like = self.net.encoder[0].weight
        B, _, T = shape[:3]
        times = self._times(B, T, like, times)
        grid = torch.linspace(1.0, 0.0, steps + 1, device=like.device, dtype=like.dtype)
        a1, s1 = self.schedule(grid[0])
        x = torch.sqrt(a1**2 + s1**2) * self._randn(shape, generator, like)
        for i in range(steps):
            t, s = grid[i].expand(B), grid[i + 1].expand(B)
            at, st = (v.reshape(-1, 1, 1, 1, 1) for v in self.schedule(t))
            as_, ss = (v.reshape(-1, 1, 1, 1, 1) for v in self.schedule(s))
            for _ in range(self.corrections):                                   # Langevin corrector at t
                m0 = self.denoise(x, t, times)
                x = (at * m0 + math.sqrt(1 - self.delta) * (x - at * m0)
                     + math.sqrt(self.delta) * st * self._randn(x.shape, generator, x))
            m0 = self.denoise(x, t, times)                                      # predictor t -> s (DDIM)
            x = as_ * m0 + ss / st * (x - at * m0)
            if y is not None:
                for _ in range(self.num_proj):
                    x = self._project(x, s, times, y, visible)
                    if self.renoise:
                        x = as_ * self.denoise(x, s, times) + ss * self._randn(x.shape, generator, x)
        return x

    def generate(self, n, size, steps=None, generator=None, times=None):
        """``n`` new windows ``(n, T, n_bands, size, size)`` from the prior, with no constraint."""
        out = self.sample((int(n), self.n_bands, self.window, int(size), int(size)), times=times, steps=steps,
                          generator=generator)
        return out.transpose(1, 2)

    # ---- the contract ----

    def forward(self, x, mask, ref=None, valid=None, times=None):
        """The window ``x`` (B, T, n_bands + n_context, H, W) with the pixels of ``mask`` filled by sampling the
        prior under the constraint of the visible pixels; ``ref`` and ``valid`` are accepted and ignored."""
        if x.ndim != 5 or x.shape[2] != self.n_bands + self.n_context:
            raise ValueError(f"expected a window (B, T, {self.n_bands + self.n_context}, H, W), got {tuple(x.shape)}")
        B, T = x.shape[:2]
        y = x[:, :, : self.n_bands].transpose(1, 2)                              # (B, C, T, H, W)
        visible = (~self.predicted_mask(mask.to(x.device), T)).transpose(1, 2).to(y.dtype)
        out = self.sample(tuple(y.shape), y=y, visible=visible, times=times)
        return out.transpose(1, 2)
