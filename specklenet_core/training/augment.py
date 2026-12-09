#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    What is done to a training batch before the network sees it. Geometric augmentation by the eight
    orientations of the square (mirrors and quarter turns map the pixel grid onto itself, so nothing is
    interpolated and the star stays at the centre); a mirror reverses the sense of the field rotation,
    so the parallactic angles and the signed rotation tags of the reference frames change sign with it,
    and the frames of one sequence are transformed together so the derotated residuals stay consistent.
    Fake companions, Gaussian point sources of the PSF width added to the input while the clean frame
    stays the target, teach the network that a point source is not part of the speckle field.
"""

import math

import numpy as np
import torch
from vip_hci.var import frame_center


def _per_sample(flags, x):
    """``(B,)`` flags broadcastable against ``x`` ``(B, ...)``."""
    return flags.view(-1, *([1] * (x.ndim - 1)))


def draw_orientation(batch, generator, flips=True, rot90=True, p_flip=0.5, p_rot=0.75, group=1):
    """Random orientation of every sample, one draw per ``group`` consecutive samples.

    Returns ``(fh, fv, k)``: horizontal mirror, vertical mirror (bool, ``(B,)``) and the number of quarter
    turns (``(B,)`` long, 0 to 3). ``p_rot = 0.75`` makes the four turns equally likely.
    """
    n = -(-int(batch) // int(group))
    zeros = torch.zeros(n, dtype=torch.bool)
    fh = (torch.rand(n, generator=generator) < p_flip) if flips else zeros
    fv = (torch.rand(n, generator=generator) < p_flip) if flips else zeros.clone()
    if rot90:
        turn = torch.rand(n, generator=generator) < p_rot
        k = torch.randint(1, 4, (n,), generator=generator) * turn
    else:
        k = torch.zeros(n, dtype=torch.long)
    rep = int(group)
    return (fh.repeat_interleave(rep)[:batch], fv.repeat_interleave(rep)[:batch], k.repeat_interleave(rep)[:batch])


def apply_orientation(x, fh, fv, k):
    """Mirror and turn the last two axes of ``x`` ``(B, ..., H, W)`` sample by sample."""
    fh, fv, k = fh.to(x.device), fv.to(x.device), k.to(x.device)
    if bool(fh.any()):
        x = torch.where(_per_sample(fh, x), x.flip(-1), x)
    if bool(fv.any()):
        x = torch.where(_per_sample(fv, x), x.flip(-2), x)
    for q in (1, 2, 3):
        sel = k == q
        if bool(sel.any()):
            x = torch.where(_per_sample(sel, x), torch.rot90(x, q, dims=(-2, -1)), x)
    return x


def augment_batch(x, generator, ref=None, angles=None, flips=True, rot90=True, p_flip=0.5, p_rot=0.75, group=1,
                  sign_channels=()):
    """Orientation augmentation of a batch and of what travels with it.

    Parameters
    ----------
    x : tensor (B, Cin, H, W) or (B, T, Cin, H, W)
    generator : torch.Generator
    ref : tensor (B, n, S, H, W), optional
        Reference frames, transformed like their frame.
    angles : tensor (B,), optional
        Parallactic angles; negated for the samples mirrored once (a mirror reverses the rotation sense;
        two mirrors are a half turn and change nothing).
    flips, rot90, p_flip, p_rot : bool, bool, float, float
    group : int
        Consecutive samples that share one draw (the frames of a sequence of the temporal loss).
    sign_channels : sequence of int
        Channels of a reference slot that hold a signed rotation (the ``dang`` tag), negated with the angles.

    Returns
    -------
    (x, ref, angles)
    """
    if x.shape[-1] != x.shape[-2]:
        raise ValueError(f"orientation augmentation needs square frames, got {tuple(x.shape[-2:])}")
    if not flips and not rot90:
        return x, ref, angles
    fh, fv, k = draw_orientation(x.shape[0], generator, flips, rot90, p_flip, p_rot, group)
    x = apply_orientation(x, fh, fv, k)
    mirrored = (fh ^ fv).to(x.device)
    if ref is not None:
        ref = apply_orientation(ref, fh, fv, k)
        if len(sign_channels) and bool(mirrored.any()):
            ref = ref.clone()
            rows = torch.nonzero(mirrored)[:, 0]
            ch = torch.as_tensor(list(sign_channels), device=ref.device)
            ref[rows[:, None], :, ch[None]] = -ref[rows[:, None], :, ch[None]]
    if angles is not None:
        angles = torch.where(mirrored.view(-1, *([1] * (angles.ndim - 1))), -angles, angles)
    return x, ref, angles


def field_radii(valid):
    """Inner and outer radius (pixels) of the working field ``valid`` ``(H, W)`` about the VIP centre."""
    v = np.asarray(valid.detach().cpu() if torch.is_tensor(valid) else valid, bool)
    H, W = v.shape
    cy, cx = frame_center(np.zeros((H, W)))
    yy, xx = np.mgrid[:H, :W]
    r = np.hypot(yy - cy, xx - cx)[v]
    if r.size == 0:
        raise ValueError("the working field is empty")
    return float(r.min()), float(r.max())


def inject_companions(x, n_bands, fwhm_px, generator, valid, sigma=None, n_companions=2, frac=0.5, snr=(2.0, 20.0),
                      color=(0.5, 2.0), aperture_fwhm=1.0):
    """Add Gaussian point sources to the data bands of some samples of a batch.

    Every chosen sample (probability ``frac``) receives 1 to ``n_companions`` sources, each a Gaussian of
    ``fwhm_px`` at a separation uniform in area over the working field (one angular sector per source so they
    do not overlap), at the same position in every band. The flux is set in the units of the network: the
    source puts ``snr`` times the noise of a 1-FWHM aperture (``sigma[c]`` times the square root of its
    area) into its own aperture in the first band, ``snr`` log-uniform in the given range, and the other
    bands take that flux times a colour log-uniform in ``color``. A Gaussian holds half of its flux inside the
    1-FWHM aperture, so the total flux is twice the aperture flux. Pixels outside the field stay as they are.

    Parameters
    ----------
    x : tensor (B, Cin, H, W)
        Normalised frames, the data bands first.
    n_bands : int
    fwhm_px : float
    generator : torch.Generator (CPU)
    valid : bool tensor (H, W)
    sigma : sequence of n_bands floats, optional
        Noise per band in the units of ``x``; one without it.
    n_companions, frac, snr, color, aperture_fwhm

    Returns
    -------
    (x_with_companions, positions (B, K, 2) float, (y, x) in pixels, NaN where there is no source)
    """
    B, _, H, W = x.shape
    C, K = int(n_bands), int(n_companions)
    positions = torch.full((B, K, 2), float("nan"), device=x.device)
    if K < 1 or frac <= 0:
        return x, positions
    chosen = torch.rand(B, generator=generator) < float(frac)
    n_i = torch.randint(1, K + 1, (B,), generator=generator)
    active = (torch.arange(K)[None] < n_i[:, None]) & chosen[:, None]
    if not bool(active.any()):
        return x, positions
    cy, cx = frame_center(np.zeros((H, W)))
    r_in, r_out = field_radii(valid)
    # keep the whole PSF inside the field
    lo, hi = r_in + float(fwhm_px), max(r_out - float(fwhm_px), r_in + float(fwhm_px) + 1.0)
    u = torch.rand(B, K, generator=generator)
    sep = torch.sqrt(u * (hi**2 - lo**2) + lo**2)
    theta = 2.0 * math.pi * (torch.arange(K, dtype=torch.float32)[None] + torch.rand(B, K, generator=generator)) / K
    y0, x0 = cy + sep * torch.sin(theta), cx + sep * torch.cos(theta)
    s = torch.ones(C) if sigma is None else torch.as_tensor(np.asarray(sigma, np.float32)).reshape(-1)[:C]
    area = math.pi * (0.5 * float(aperture_fwhm) * float(fwhm_px)) ** 2
    lo_s, hi_s = math.log(float(snr[0])), math.log(float(snr[1]))
    lo_c, hi_c = math.log(float(color[0])), math.log(float(color[1]))
    snr_draw = torch.exp(lo_s + torch.rand(B, K, generator=generator) * (hi_s - lo_s))
    colour = torch.exp(lo_c + torch.rand(B, K, generator=generator) * (hi_c - lo_c))
    flux = torch.empty(B, C, K)
    flux[:, 0] = 2.0 * snr_draw * float(s[0]) * math.sqrt(area)
    for c in range(1, C):
        flux[:, c] = flux[:, 0] * colour * float(s[c]) / float(s[0])
    flux = flux * active[:, None, :].float()
    yy = torch.arange(H, dtype=torch.float32)[:, None]
    xx = torch.arange(W, dtype=torch.float32)[None, :]
    d2 = (yy[None, None] - y0[:, :, None, None]) ** 2 + (xx[None, None] - x0[:, :, None, None]) ** 2
    g = torch.exp(-d2 / (2.0 * (float(fwhm_px) / 2.3548) ** 2))
    g = g / g.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)                       # (B, K, H, W) unit sum
    signal = torch.einsum("bck,bkhw->bchw", flux, g) * valid.to(torch.float32).cpu()[None, None]
    out = x.clone()
    out[:, :C] = out[:, :C] + signal.to(device=x.device, dtype=x.dtype)
    positions[..., 0] = torch.where(active, y0, torch.full_like(y0, float("nan"))).to(x.device)
    positions[..., 1] = torch.where(active, x0, torch.full_like(x0, float("nan"))).to(x.device)
    return out, positions
