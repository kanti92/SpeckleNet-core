#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Patch extraction for the patch-based models (the patch U-Net, U-Net++, ConStruct and the windows
    of VideoMAE). Patch centres are drawn uniformly in area over an annulus around the star, so the
    patches sample the field without the central bias of a uniform radius, and the outer radius keeps
    every patch inside the frame. The centre-disc mask is the target of the patch models: the disc about
    the patch centre that the network must predict from the ring around it.
"""

import numpy as np
from vip_hci.var import frame_center


def _annulus_radii(adi, size, r_in_fwhm, r_out):
    cy, cx = adi.center
    r_in = float(r_in_fwhm) * adi.fwhm
    if r_out is None:
        # the farthest centre whose patch is still inside the frame
        r_out = min(cy, cx, adi.size - 1 - cy, adi.size - 1 - cx) - size / 2.0 - 1.0
    if r_out <= r_in:
        raise ValueError(f"empty annulus: r_in={r_in:.1f} px, r_out={r_out:.1f} px")
    return cy, cx, r_in, float(r_out)


def _draw_centres(rng, n, cy, cx, r_in, r_out):
    """``(n, 2)`` integer ``(y, x)`` centres uniform in area over the annulus."""
    r = np.sqrt(rng.uniform(0.0, 1.0, n) * (r_out ** 2 - r_in ** 2) + r_in ** 2)
    theta = rng.uniform(0.0, 2 * np.pi, n)
    return np.stack([np.round(cy + r * np.sin(theta)), np.round(cx + r * np.cos(theta))], axis=1).astype(int)


def _crop(frames, centre, size):
    """``size`` x ``size`` crop of ``frames (..., H, W)`` whose pixel ``size // 2`` is ``centre``."""
    y0, x0 = int(centre[0]) - size // 2, int(centre[1]) - size // 2
    if y0 < 0 or x0 < 0 or y0 + size > frames.shape[-2] or x0 + size > frames.shape[-1]:
        raise ValueError(f"patch at {tuple(centre)} leaves the frame")
    return frames[..., y0: y0 + size, x0: x0 + size]


def extract_patches(adi_norm, size=32, n_per_frame=64, r_in_fwhm=1.5, r_out=None, rng=None):
    """Random patches of every frame of a normalised cube.

    Parameters
    ----------
    size : int
        Side of the patches in pixels.
    n_per_frame : int
        Patches drawn in every frame.
    r_in_fwhm : float
        Inner radius of the annulus of centres, in FWHM.
    r_out : float, optional
        Outer radius in pixels; by default the largest that keeps the patches inside the frame.
    rng : numpy.random.Generator
        Required; nothing uses the global state.

    Returns
    -------
    patches (N, C, size, size) float32, centres (N, 2) int (y, x), frame_idx (N,) int
    """
    if rng is None:
        raise ValueError("extract_patches needs a numpy.random.Generator")
    cy, cx, r_in, r_out = _annulus_radii(adi_norm, size, r_in_fwhm, r_out)
    T = adi_norm.n_frames
    centres = _draw_centres(rng, T * n_per_frame, cy, cx, r_in, r_out)
    frame_idx = np.repeat(np.arange(T), n_per_frame)
    patches = np.stack([_crop(adi_norm.cube[:, t], c, size) for t, c in zip(frame_idx, centres)]).astype(np.float32)
    return patches, centres, frame_idx


def centre_disc_mask(size, radius):
    """Boolean ``(size, size)`` mask, True inside ``radius`` of the patch centre (``frame_center``),
    the same disc as ``vip_hci.var.mask_circle(mode="in")``."""
    cy, cx = frame_center(np.zeros((size, size)))
    yy, xx = np.mgrid[:size, :size]
    return np.hypot(yy - cy, xx - cx) < radius


def patch_sequences(adi_norm, size=32, window=16, n_per_window=16, stride=None, r_in_fwhm=1.5, r_out=None, rng=None):
    """Patch sequences for VideoMAE: the same patch position followed over ``window`` consecutive frames.

    Windows start every ``stride`` frames (``window // 2`` by default); a cube shorter than the window is
    repeated cyclically, as a short sequence still has to fill the tubelets.

    Returns
    -------
    sequences (N, C, window, size, size) float32, centres (N, 2) int, start_idx (N,) int
    """
    if rng is None:
        raise ValueError("patch_sequences needs a numpy.random.Generator")
    cy, cx, r_in, r_out = _annulus_radii(adi_norm, size, r_in_fwhm, r_out)
    T = adi_norm.n_frames
    stride = max(1, window // 2) if stride is None else int(stride)
    starts = np.arange(0, T - window + 1, stride) if T >= window else np.array([0])
    seqs, centres, start_idx = [], [], []
    for s in starts:
        frames = adi_norm.cube[:, (s + np.arange(window)) % T]
        for c in _draw_centres(rng, n_per_window, cy, cx, r_in, r_out):
            seqs.append(_crop(frames, c, size))
            centres.append(c)
            start_idx.append(s)
    return np.stack(seqs).astype(np.float32), np.asarray(centres), np.asarray(start_idx, dtype=int)
