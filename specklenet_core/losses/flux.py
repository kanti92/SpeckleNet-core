#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Flux-preservation loss on fake companions injected into the input. The network is fed the frame
    plus companions and is asked for the speckles alone, so the residual must keep the whole companion.
    For every companion, over the hidden pixels of a 1-FWHM aperture, the mean of (clean target minus
    reconstruction) in sigma units must be zero, which is exactly "recovered flux equals injected flux".
    It only says something where the aperture is at least partly hidden, hence `min_hidden_frac`.
"""

import numpy as np
import torch
import torch.nn.functional as F


def aperture_masks(positions, size, radius_px, device):
    """(B, K, H, W) float masks of discs of `radius_px` around `positions` (B, K, 2) given as (y, x); NaN = none."""
    yy = torch.arange(size, device=device, dtype=torch.float32)[:, None]
    xx = torch.arange(size, device=device, dtype=torch.float32)[None, :]
    y0, x0 = positions[..., 0], positions[..., 1]
    d2 = (yy[None, None] - y0[:, :, None, None]) ** 2 + (xx[None, None] - x0[:, :, None, None]) ** 2
    active = torch.isfinite(y0) & torch.isfinite(x0)
    return (d2 <= float(radius_px) ** 2).float() * active[:, :, None, None].float(), active


def flux_loss(pred, target, mask, positions, fwhm_px, sigma=None, aperture_fwhm=1.0, min_hidden_frac=0.33):
    """Huber of the mean reconstruction error over the hidden aperture pixels of each companion.

    Parameters
    ----------
    pred : tensor (B, C, H, W)
        Reconstruction given the input WITH companions.
    target : tensor (B, C, H, W)
        The clean frame, without companions.
    mask : bool tensor (B, C or 1, H, W)
        Hidden pixels.
    positions : tensor (B, K, 2)
        (y, x) of the companions of each sample, NaN where there is none.
    fwhm_px : float
    sigma : sequence of C floats, optional
    aperture_fwhm, min_hidden_frac : float

    Returns
    -------
    (loss, n_companions_used)
    """
    B, C, H, W = pred.shape
    zero = pred.sum() * 0.0
    if positions is None or positions.numel() == 0:
        return zero, 0
    hid = mask.to(pred.dtype)
    if hid.shape[1] == 1:
        hid = hid.expand(-1, C, -1, -1)
    err = target - pred
    if sigma is not None:
        s = torch.as_tensor(np.asarray(sigma, np.float32), device=pred.device, dtype=pred.dtype)
        err = err / s.view(1, -1, 1, 1)
    ap, active = aperture_masks(positions.to(pred.device), H, 0.5 * aperture_fwhm * fwhm_px, pred.device)
    loss_sum, n_used = zero, 0.0
    for c in range(C):
        h = ap * hid[:, c : c + 1]
        n_h = h.sum(dim=(-2, -1))
        use = active.float() * (n_h >= min_hidden_frac * ap.sum(dim=(-2, -1)).clamp_min(1.0)).float() * (n_h > 0).float()
        diff = (h * err[:, c : c + 1]).sum(dim=(-2, -1)) / n_h.clamp_min(1.0)
        term = F.huber_loss(diff, torch.zeros_like(diff), reduction="none", delta=1.0)
        loss_sum = loss_sum + (term * use).sum()
        n_used += float(use.sum())
    if n_used == 0:
        return zero, 0
    return loss_sum / n_used, int(n_used)
