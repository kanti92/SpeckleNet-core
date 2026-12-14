#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Region-aware diffusion for the masked reconstruction (RAD; Kim, Suh & Lee, "RAD: Region-Aware
    Diffusion Models for Image Inpainting", arXiv 2412.09191). Every pixel has its own noise schedule and
    the noise is added only to the hidden pixels: the visible pixels and the context channels stay clean
    at every step, so filling a mask is the plain reverse process of the diffusion, with no resampling
    loop and no extra conditioning network.

        forward process   x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps   in the hidden pixels, x_0 elsewhere
        network           (x_t, context, mask, per-pixel noise level) -> estimate of x_0
        sampler           DDIM from pure noise in the hidden pixels, ``sample_steps`` network passes

    With a binary mask the per-pixel schedule of RAD reduces to two levels, the one of step t in the
    hidden pixels and none in the visible ones. The model adapts RAD to speckle fields, and departs from
    the paper on purpose in these points.

    - It predicts the clean frame, not the noise. The two are reparametrisations of one model, and this
      way the loss and its units (the noise sigma of each band) are those of every other network of the
      package, and one step from pure noise is the same task as the plain masked U-Net.
    - It is trained from scratch, since no pretrained diffusion model of speckle fields exists, so the
      LoRA fine-tuning of the paper and its inverse mapping of the noise level to a timestep do not apply.
    - The masks are those of the masking stage (annuli, arcs, free-form shapes) instead of thresholded
      Perlin noise; they play the same role, a random family of regions to fill.
    - Only the first phase of the paper is used (noise inside the mask). The second phase noises the
      visible pixels, which here are always data and are never generated.
    - The sampler is DDIM with a few steps (DDPM-like with ``eta = 1``), since inference fills every frame
      of a sequence K times.
    - The noise level enters as sin / cos features and two 1x1 convolutions appended to the input, not
      added to the feature maps of every block as in the paper.

    The model keeps the contract of MaskedModel. In training mode ``forward`` draws one noise step per
    sample and returns the estimate of the clean frame from the noised hidden pixels; in evaluation mode
    it runs the sampler, so the prediction, the test-time adaptation and the evaluation code use it like
    any other network. The sampler draws its noise from one generator of the model, seeded with
    ``sample_seed`` and advanced by every call, so the passes and the batches of a prediction start from
    different noise; ``reset_sampler`` (called by the inference at the start of every cube) rewinds it,
    which makes a prediction reproducible. Training draws its steps and noise from the generator of the
    trainer.
"""

import math

import numpy as np
import torch
from torch import nn

from .base import MaskedModel
from .unet import UNetBackbone


class DiffusionUNet(MaskedModel):
    """Masked U-Net trained as a region-aware diffusion model: ``forward(x, mask) -> (B, n_bands, H, W)``.

    Parameters
    ----------
    n_bands, n_context : int
        As :class:`MaskedModel`.
    base_channels, depth, blocks_per_level, max_channels, norm, dropout, drop_path, bottleneck_attention, attention_grid
        The U-Net backbone, as :class:`UNet`.
    timesteps : int
        Steps of the forward process.
    beta_start, beta_end : float
        Linear schedule of the noise variance per step.
    sample_steps : int
        Network passes of one fill at inference (DDIM). 1 = one pass from pure noise.
    samples : int
        Independent fills averaged at inference.
    eta : float
        0 = deterministic DDIM given the first noise, 1 = the stochastic DDPM-like update.
    embed_channels, noise_freqs : int
        Channels of the spatial noise embedding and sin / cos frequencies of the noise level.
    t_group : int
        Consecutive samples of a training batch that share one noise step. With the temporal loss the batch
        holds sequences of frames of one cube, and a step per frame would make the variance of the residual
        along a sequence follow the noise level instead of the speckle; set it to ``seq_frames`` then.
    sample_seed : int
        Seed of the generator of the sampler (see ``reset_sampler``).

    Attributes
    ----------
    denoising : bool
        True: the training step passes the clean target to ``forward``, whose hidden pixels are noised from
        it (the input may carry injected companions that must not leak into the noised pixels).
    """

    denoising = True

    def __init__(self, n_bands=2, n_context=0, base_channels=32, depth=4, blocks_per_level=2, max_channels=512,
                 norm="group", dropout=0.0, drop_path=0.0, bottleneck_attention=False, attention_grid=12, timesteps=1000,
                 beta_start=1e-4, beta_end=0.02, sample_steps=4, samples=1, eta=0.0, embed_channels=16, noise_freqs=4,
                 t_group=1, sample_seed=0):
        super().__init__(n_bands, n_context)
        if int(timesteps) < 2:
            raise ValueError(f"timesteps must be >= 2, got {timesteps}")
        self.timesteps = int(timesteps)
        self.sample_steps = int(sample_steps)
        self.samples = int(samples)
        self.eta = float(eta)
        self.t_group = max(1, int(t_group))
        self.sample_seed = int(sample_seed)
        self._sample_gen = None
        betas = torch.linspace(float(beta_start), float(beta_end), self.timesteps, dtype=torch.float64)
        # fraction of the signal left after t + 1 steps
        self.register_buffer("abar", torch.cumprod(1.0 - betas, dim=0).float(), persistent=False)
        self.register_buffer("freqs", math.pi * 2.0 ** torch.arange(int(noise_freqs), dtype=torch.float32), persistent=False)
        self.noise_embed = nn.Sequential(nn.Conv2d(self.n_bands * 2 * int(noise_freqs), int(embed_channels), 1), nn.SiLU(),
                                         nn.Conv2d(int(embed_channels), int(embed_channels), 1))
        self.net = UNetBackbone(self.in_channels + int(embed_channels), self.n_bands, base_channels, depth,
                                blocks_per_level, max_channels, norm, dropout, drop_path, bottleneck_attention,
                                attention_grid)

    # ---- the pieces of the process ----

    @staticmethod
    def _randn(shape, generator, like):
        """Gaussian noise drawn on the device of ``generator`` (the CPU by default) and moved to that of
        ``like``, so a CPU generator serves a model on any device and gives the same numbers."""
        dev = generator.device if generator is not None else torch.device("cpu")
        return torch.randn(shape, generator=generator, device=dev).to(device=like.device, dtype=like.dtype)

    def reset_sampler(self, seed=None):
        """Rewind the generator of the sampler to ``seed`` (``sample_seed`` by default)."""
        self._sample_gen = torch.Generator().manual_seed(self.sample_seed if seed is None else int(seed))

    def noise_embedding(self, level, m):
        """Spatial embedding ``(B, E, H, W)`` of the noise variance ``level`` (B,) in the hidden pixels ``m``
        (bool ``(B, C, H, W)``); visible pixels have level 0."""
        b = level.to(torch.float32).reshape(-1, 1, 1, 1) * m.to(torch.float32)
        ang = b[:, :, None] * self.freqs[None, None, :, None, None]           # (B, C, F, H, W)
        return self.noise_embed(torch.cat([ang.sin(), ang.cos()], dim=2).flatten(1, 2))

    def add_noise(self, x0, t, generator=None):
        """The bands ``x0`` (B, C, H, W) at the steps ``t`` (B,) of the forward process -> ``(x_t, level)``,
        ``level`` (B,) the noise variance ``1 - abar_t``."""
        ab = self.abar[t].to(x0.dtype).reshape(-1, 1, 1, 1)
        eps = self._randn(x0.shape, generator, x0)
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * eps, 1.0 - self.abar[t]

    def denoise(self, x, mask, noisy, level):
        """Estimate of the clean bands ``(B, n_bands, H, W)`` with the hidden pixels holding ``noisy`` at the
        noise variance ``level`` (B,)."""
        bands, context = self.split(x)
        m = self.expand_mask(mask, x)
        data = torch.where(m, noisy.to(bands.dtype), bands)
        emb = self.noise_embedding(level, m).to(bands.dtype)
        return self.net(torch.cat([data, context, m.to(bands.dtype), emb], dim=1))

    def sample(self, x, mask, steps=None, samples=None, eta=None, generator=None, return_samples=False):
        """Fill the hidden pixels by the reverse process: ``samples`` fills of ``steps`` passes each.

        Returns
        -------
        Their mean ``(B, n_bands, H, W)``, or every fill ``(samples, B, n_bands, H, W)`` with
        ``return_samples`` (their scatter is the uncertainty of the fill).
        """
        steps = max(1, int(self.sample_steps if steps is None else steps))
        samples = max(1, int(self.samples if samples is None else samples))
        eta = float(self.eta if eta is None else eta)
        if generator is None:
            if self._sample_gen is None:
                self.reset_sampler()
            generator = self._sample_gen
        bands, _ = self.split(x)
        B = bands.shape[0]
        ts = [self.timesteps - 1]
        if steps > 1:
            ts = sorted({int(round(v)) for v in np.linspace(self.timesteps - 1, 0, steps)}, reverse=True)
        fills = []
        for _ in range(samples):
            xt = self._randn(bands.shape, generator, bands)
            for i, t in enumerate(ts):
                ab = self.abar[t].to(bands.dtype)
                x0 = self.denoise(x, mask, xt, (1.0 - ab).expand(B))
                if i == len(ts) - 1:
                    break
                ab_prev = self.abar[ts[i + 1]].to(bands.dtype)
                eps = (xt - ab.sqrt() * x0) / (1.0 - ab).sqrt()
                sigma = eta * ((1.0 - ab_prev) / (1.0 - ab)).sqrt() * (1.0 - ab / ab_prev).sqrt()
                xt = ab_prev.sqrt() * x0 + (1.0 - ab_prev - sigma**2).clamp_min(0.0).sqrt() * eps
                if eta > 0:
                    xt = xt + sigma * self._randn(xt.shape, generator, xt)
            fills.append(x0)
        fills = torch.stack(fills)
        return fills if return_samples else fills.mean(dim=0)

    # ---- the contract ----

    def forward(self, x, mask, ref=None, valid=None, target=None, generator=None):
        """Training mode: one random step per sample (shared by groups of ``t_group``), the hidden pixels of
        ``target`` (the bands of ``x`` when not given) noised to it, and the estimate of the clean bands.
        Evaluation mode: the sampler. ``ref`` and ``valid`` are accepted for the uniform call and ignored."""
        if not self.training:
            return self.sample(x, mask)
        bands, _ = self.split(x)
        x0 = bands if target is None else target.to(bands.dtype)
        B, g = bands.shape[0], self.t_group
        dev = generator.device if generator is not None else torch.device("cpu")
        t = torch.randint(0, self.timesteps, ((B + g - 1) // g,), generator=generator, device=dev)
        t = t.repeat_interleave(g)[:B].to(bands.device)
        noisy, level = self.add_noise(x0, t, generator)
        return self.denoise(x, mask, noisy, level)
