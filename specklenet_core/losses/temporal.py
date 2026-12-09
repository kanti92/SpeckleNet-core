#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Temporal-variance loss, the self-supervised signal of angular differential imaging turned into a
    training objective (the 4S idea of Bonse et al. 2025). A speckle is fixed on the detector and
    moves on the sky when the frames are derotated, a companion is fixed on the sky. If the network
    reproduces the speckles and nothing else, the derotated residual of a sequence is constant in
    time at every sky pixel, so its temporal variance is what the loss minimises.

    The derotation here is a differentiable torch rotation about the same centre VIP uses, which is
    checked against vip_hci.preproc.cube_derotate in the tests. It is a training loss, never a
    measurement; every product of the package is derotated with VIP.
"""

import torch
import torch.nn.functional as F


def normalized_center(size, center):
    """Position of a pixel-index centre in the [-1, 1] coordinates of affine_grid (align_corners=False)."""
    return (2.0 * float(center) + 1.0) / float(size) - 1.0


def rotation_matrices(angles_deg, size, center):
    """(B, 2, 3) affine matrices that derotate a frame by -angle about `center` (pixel index, VIP's convention)."""
    th = -torch.deg2rad(angles_deg)
    cos, sin = torch.cos(th), torch.sin(th)
    cy, cx = center
    px, py = normalized_center(size, cx), normalized_center(size, cy)
    m = torch.zeros(angles_deg.shape[0], 2, 3, device=angles_deg.device, dtype=angles_deg.dtype)
    m[:, 0, 0], m[:, 0, 1] = cos, -sin
    m[:, 1, 0], m[:, 1, 1] = sin, cos
    # rotate about the VIP centre instead of the tensor centre, b = p - R p
    m[:, 0, 2] = px - (cos * px - sin * py)
    m[:, 1, 2] = py - (sin * px + cos * py)
    return m


def derotate_torch(frames, angles_deg, center):
    """Differentiable derotation of (B, C, H, W) frames by their angles about `center` = (cy, cx)."""
    B, C, H, W = frames.shape
    if H != W:
        raise ValueError("frames must be square")
    mats = rotation_matrices(angles_deg.to(frames.dtype), H, center)
    grid = F.affine_grid(mats, (B, C, H, W), align_corners=False)
    return F.grid_sample(frames, grid, align_corners=False, padding_mode="zeros")


def temporal_variance_loss(residual, angles_deg, center, valid, radius, seq_frames, fwhm_px, min_shift_fwhm=0.5):
    """Variance over time of the derotated residual, per sky pixel, averaged over the annulus.

    Parameters
    ----------
    residual : tensor (B, C, H, W)
        Target minus reconstruction; the batch holds B // seq_frames sequences of consecutive frames.
    angles_deg : tensor (B,)
    center : (cy, cx)
        The VIP frame centre.
    valid : bool tensor (H, W)
        Working annulus.
    radius : tensor (H, W)
        Distance to the centre in pixels.
    seq_frames : int
    fwhm_px, min_shift_fwhm : float
        A pixel is weighted by min(1, r * rotation / (min_shift_fwhm * FWHM)), how far a detector-fixed
        speckle moves on the sky over the sequence, because where it moves less than a fraction of a
        FWHM speckle and companion look alike and the variance says nothing.

    Returns
    -------
    (loss, mean weight)
    """
    B, C, H, W = residual.shape
    T = int(seq_frames)
    S = B // T
    if S == 0:
        return residual.sum() * 0.0, 0.0
    residual = residual[: S * T]
    angles_deg = angles_deg[: S * T].to(residual.dtype)
    v = valid.to(residual.dtype)
    rd = derotate_torch(residual * v, angles_deg, center)
    vd = derotate_torch(v.expand(S * T, 1, H, W), angles_deg, center)
    vd = (vd.view(S, T, 1, H, W).amin(dim=1) > 0.99).to(residual.dtype)          # inside in every frame
    var = rd.view(S, T, C, H, W).var(dim=1, unbiased=False)                        # (S, C, H, W)
    th = torch.deg2rad(angles_deg).view(S, T)
    span = (th.amax(dim=1) - th.amin(dim=1)).abs()                                 # (S,)
    shift = radius.to(residual.dtype)[None] * span[:, None, None]                  # (S, H, W) px on the sky
    w = (shift / (float(min_shift_fwhm) * float(fwhm_px))).clamp(0.0, 1.0)[:, None] * vd
    denom = (w.sum() * C).clamp_min(1.0)
    mean_w = float(w.sum() / vd.sum().clamp_min(1.0))
    return (var * w).sum() / denom, mean_w
