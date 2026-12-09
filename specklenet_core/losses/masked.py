#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The reconstruction loss of a masked model. Only the hidden pixels of the working field count, the
    error is expressed in units of the robust noise sigma of each band so that a bright band does not
    dominate a faint one, and the Huber form keeps the rare very bright speckle from steering the fit.
"""

import numpy as np
import torch
import torch.nn.functional as F


def estimate_sigma(frames, valid=None):
    """Robust noise sigma per channel, 1.4826 times the median absolute deviation of the valid pixels.

    Parameters
    ----------
    frames : array or tensor (N, C, H, W)
        Normalised frames, the data bands only.
    valid : bool array (H, W), optional
        Working field; without it the non-zero pixels are used (zeros are outside the field).

    Returns
    -------
    np.ndarray (C,)
    """
    x = np.asarray(frames.detach().cpu() if torch.is_tensor(frames) else frames, dtype=np.float32)
    out = []
    for c in range(x.shape[1]):
        v = x[:, c][:, np.asarray(valid, bool)] if valid is not None else x[:, c][x[:, c] != 0]
        v = v[np.isfinite(v)]
        out.append(1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else 1.0)
    return np.asarray(out, np.float32)


def masked_loss(pred, target, mask, valid=None, sigma=None, kind="huber", delta=1.0):
    """Mean reconstruction error over the hidden pixels of the field.

    Parameters
    ----------
    pred, target : tensor (B, C, H, W)
    mask : bool tensor (B, C, H, W) or (B, 1, H, W)
        True where the pixel was hidden from the network.
    valid : bool tensor (H, W) or (B, C, H, W), optional
        Working field; pixels outside it never enter the loss.
    sigma : sequence of C floats, optional
        Noise sigma per band; the error is divided by it so that delta is in sigma units.
    kind : "huber", "mse" or "l1"
    delta : float
        Transition of the Huber loss, in sigma units.
    """
    if mask.shape[1] == 1 and pred.shape[1] > 1:
        mask = mask.expand(-1, pred.shape[1], -1, -1)
    w = mask.to(pred.dtype)
    if valid is not None:
        w = w * valid.to(pred.dtype)
    err = pred - target
    if sigma is not None:
        s = torch.as_tensor(np.asarray(sigma, np.float32), device=pred.device, dtype=pred.dtype)
        err = err / s.view(1, -1, 1, 1)
    if kind == "huber":
        per_px = F.huber_loss(err, torch.zeros_like(err), reduction="none", delta=float(delta))
    elif kind == "mse":
        per_px = 0.5 * err**2
    elif kind == "l1":
        per_px = err.abs()
    else:
        raise ValueError("kind must be huber, mse or l1")
    return (per_px * w).sum() / w.sum().clamp_min(1.0)
