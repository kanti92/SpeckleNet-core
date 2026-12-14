#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    From a trained masked network to the prediction of the speckle field of every frame of a cube. A
    network only predicts the pixels that are hidden from it, so the whole field is covered by K
    stratified passes (masking.MaskSampler.strata) and every pixel takes the mean of its predictions
    over the passes in which it was hidden; the count of those passes is returned as the coverage, and
    passes are added until every pixel of the working field has been hidden at least once, since a pixel
    that was never hidden has no prediction. The four families of networks are driven by their flags:
    frame models (with or without reference frames, one output per frame or one per slot of the group),
    the window model (sliding windows, whole tubelets predicted) and the patch models (the centre disc of
    patches tiled over the field, stitched back). Frames go through the network in batches, without
    gradients, and the model is left on the device it came from.
"""

import math

import numpy as np
import torch
from vip_hci.var import frame_center

from ..masking import coverage as mask_coverage
from ..masking.shapes import annulus_field

MAX_EXTRA_ROUNDS = 8   # rounds of extra passes before giving up on an uncovered pixel


def _as_tensor(a, device, dtype=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)


def _model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _check_input(model, x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 4:
        raise ValueError(f"x must be (C + R, T, H, W), got {x.shape}")
    expected = model.n_bands + model.n_context
    if x.shape[0] != expected:
        raise ValueError(f"x has {x.shape[0]} channels, the model expects {model.n_bands} bands + {model.n_context} "
                         f"context channels")
    return x


def _finish(pred_sum, count, valid, min_coverage):
    """Mean over the passes, the coverage map, and the check of the working field."""
    pred = np.where(count > 0, pred_sum / np.maximum(count, 1), 0.0).astype(np.float32)
    cov = count.min(axis=(0, 1)).astype(int)                       # (H, W): the minimum over bands and frames
    short = int((cov[valid] < min_coverage).sum())
    if short:
        raise RuntimeError(f"{short} pixel(s) of the working field were hidden fewer than {min_coverage} times after "
                           f"the extra passes; the sampler cannot cover the field (check r_in_px / r_out_px and the "
                           f"shape)")
    return pred, cov


def _strata_rounds(sampler, K, n_bands, generator, valid, min_coverage, per_pass_count):
    """Yield the K strata and then rounds of extra strata until ``per_pass_count(strata)`` ``(C, H, W)``
    reaches ``min_coverage`` on every pixel of ``valid`` (a pass is one (C, H, W) mask shared by every frame).

    The first K masks are the stratified passes; every further round draws K more with new random
    offsets (the generator has advanced), so the extra passes never repeat the first ones.
    """
    total = None
    for round_ in range(MAX_EXTRA_ROUNDS + 1):
        strata = sampler.strata(K, n_bands, generator)              # (K, C, H, W) bool
        yield strata
        c = per_pass_count(strata)
        total = c if total is None else total + c
        if bool((total.min(axis=0)[valid] >= min_coverage).all()):   # the minimum over the bands
            return


# -- frame models ----------------------------------------------------------------------------------------

def _predict_frames(model, x, sampler, K, batch_size, ref, valid_ref, device, generator, min_coverage):
    C = model.n_bands
    _, T, H, W = x.shape
    if model.needs_ref:
        if ref is None:
            raise ValueError("this model needs the reference frames ref (T, n, S, H, W); build them with "
                             "data.context.reference_frames")
        ref = np.asarray(ref, dtype=np.float32)
        if ref.ndim != 5 or ref.shape[0] != T:
            raise ValueError(f"ref must be (T, n, S, H, W) with T = {T}, got {ref.shape}")
        if valid_ref is None:
            # a slot with no data at all (no frame passed the exclusion) is padding
            valid_ref = ref.reshape(T, ref.shape[1], -1).any(axis=-1)
        valid_ref = np.asarray(valid_ref, dtype=bool)
    pred_sum = np.zeros((C, T, H, W), dtype=np.float64)
    count = np.zeros((C, T, H, W), dtype=np.int32)
    field = sampler.valid.numpy()
    xt = _as_tensor(x, "cpu")                                        # frames are moved batch by batch

    def per_pass_count(strata):
        return mask_coverage(strata, per_band=True).numpy()          # (C, H, W), the same for every frame

    for strata in _strata_rounds(sampler, K, C, generator, field, min_coverage, per_pass_count):
        for k in range(strata.shape[0]):
            m = strata[k]                                            # (C, H, W)
            m_np = m.numpy()
            for i0 in range(0, T, batch_size):
                i1 = min(T, i0 + batch_size)
                xb = xt[:, i0:i1].transpose(0, 1).to(device)         # (B, C + R, H, W)
                mb = m[None].expand(i1 - i0, -1, -1, -1).to(device)
                rb = vb = None
                if model.needs_ref:
                    rb = _as_tensor(ref[i0:i1], device)
                    vb = torch.as_tensor(valid_ref[i0:i1], device=device)
                out = model.predict_batch(xb, mb, ref=rb, valid=vb)
                if model.fills_all_frames:
                    # the slots of the group hold mosaics whose pixels come from different frames per
                    # annulus; only the frame's own slot is attributed, the honest choice (see the module)
                    out = out[:, 0]
                out = out.float().cpu().numpy().transpose(1, 0, 2, 3)   # (C, B, H, W)
                pred_sum[:, i0:i1] += out * m_np[:, None]
            count += m_np[:, None]
    return _finish(pred_sum, count, field, min_coverage)


# -- window model (VideoMAE) -----------------------------------------------------------------------------

def _windows(T, window, stride):
    """Frame indices ``(n_windows, window)`` of the sliding windows; a cube shorter than the window is
    repeated cyclically, as in the data stage."""
    if T < window:
        return (np.arange(window) % T)[None]
    starts = list(range(0, T - window + 1, stride))
    if starts[-1] != T - window:
        starts.append(T - window)                                     # the last window ends on the last frame
    return np.stack([np.arange(s, s + window) for s in starts])


def _predict_windows(model, x, sampler, K, batch_size, device, generator, min_coverage, stride):
    C = model.n_bands
    _, T, H, W = x.shape
    win = int(model.window)
    stride = max(1, win // 2) if stride is None else int(stride)
    idx = _windows(T, win, stride)
    pred_sum = np.zeros((C, T, H, W), dtype=np.float64)
    count = np.zeros((C, T, H, W), dtype=np.int32)
    field = sampler.valid.numpy()
    xt = _as_tensor(x, "cpu")

    def per_pass_count(strata):
        # whole tubelets are predicted, a superset of the pixel mask; every frame sits in at least one window
        px = model.predicted_mask(strata, win)[:, 0]                 # (K, C, H, W), one tube pattern per window
        return mask_coverage(px, per_band=True).numpy()

    for strata in _strata_rounds(sampler, K, C, generator, field, min_coverage, per_pass_count):
        for k in range(strata.shape[0]):
            m = strata[k]
            for w0 in range(0, idx.shape[0], max(1, batch_size // win)):
                wi = idx[w0: w0 + max(1, batch_size // win)]          # (B, win)
                xb = torch.stack([xt[:, j].transpose(0, 1) for j in wi]).to(device)   # (B, win, C + R, H, W)
                mb = m[None].expand(len(wi), -1, -1, -1).to(device)
                out = model.predict_batch(xb, mb)                    # (B, win, C, H, W)
                hid = model.predicted_mask(mb, win)                  # (B, win, C, H, W)
                out = (out * hid).float().cpu().numpy()
                hid = hid.cpu().numpy().astype(np.int32)
                for b, frames in enumerate(wi):
                    for t_local, t in enumerate(frames):
                        pred_sum[:, t] += out[b, t_local]
                        count[:, t] += hid[b, t_local]
    return _finish(pred_sum, count, field, min_coverage)


# -- patch models -------------------------------------------------------------------------------------------

def disc_mask(patch, radius):
    """Boolean ``(patch, patch)`` disc of ``radius`` px about the patch centre (``frame_center``, the pixel
    ``patch // 2`` that the patch extraction of the data stage puts on the frame position)."""
    cy, cx = frame_center(np.zeros((patch, patch)))
    yy, xx = np.mgrid[:patch, :patch]
    return np.hypot(yy - cy, xx - cx) < float(radius)


def tile_centres(field, radius, step=None):
    """``(N, 2)`` integer ``(y, x)`` centres of discs of ``radius`` on a square grid that covers every True
    pixel of ``field``; the grid step is ``radius * sqrt(2)`` (the largest step at which the discs still
    tile the plane) unless given."""
    step = max(1, int(math.floor(float(radius) * math.sqrt(2.0)))) if step is None else max(1, int(step))
    ys, xs = np.nonzero(field)
    if ys.size == 0:
        return np.zeros((0, 2), dtype=int)
    gy = np.arange(ys.min(), ys.max() + step, step)
    gx = np.arange(xs.min(), xs.max() + step, step)
    cy, cx = np.meshgrid(gy, gx, indexing="ij")
    centres = np.stack([cy.ravel(), cx.ravel()], axis=1)
    # keep the centres whose disc touches the field
    yy, xx = np.mgrid[:field.shape[0], :field.shape[1]]
    touch = np.zeros(len(centres), dtype=bool)
    for k, (y, x) in enumerate(centres):
        r2 = (yy - y) ** 2 + (xx - x) ** 2
        touch[k] = bool(field[r2 < radius ** 2].any())
    return centres[touch]


def predict_patches(model, x, centres, patch=32, radius=4.0, batch_size=32, device=None, pad=True):
    """Prediction of the centre discs of patches around ``centres`` in every frame, stitched into a cube.

    Parameters
    ----------
    model : MaskedModel with ``patch_based = True``
    x : np.ndarray (C + R, T, H, W)
        Normalised cube (with context channels when the model takes them).
    centres : array (N, 2) of int
        ``(y, x)`` frame positions of the patch centres, the same for every frame.
    patch : int
        Side of the patches (a multiple of 16 for the patch networks).
    radius : float
        Radius of the hidden centre disc, in pixels.
    batch_size : int
    device : torch.device or str, optional
    pad : bool
        Reflect-pad the frames by half a patch so that a centre near the edge still has a full patch
        (the padded pixels are never written to the output).

    Returns
    -------
    (pred (C, T, H, W) float32, count (C, T, H, W) int)
        The mean prediction of every pixel over the discs that contained it, and how many did.
    """
    x = _check_input(model, x)
    C = model.n_bands
    _, T, H, W = x.shape
    device = _model_device(model) if device is None else torch.device(device)
    p, half = int(patch), int(patch) // 2
    disc = disc_mask(p, radius)
    xp = np.pad(x, ((0, 0), (0, 0), (half, half), (half, half)), mode="reflect") if pad else x
    centres = np.asarray(centres, dtype=int).reshape(-1, 2)
    off = half if pad else 0
    pred_sum = np.zeros((C, T, H, W), dtype=np.float64)
    count = np.zeros((C, T, H, W), dtype=np.int32)
    dy, dx = np.nonzero(disc)
    mask_t = torch.as_tensor(disc)[None, None].expand(1, C, -1, -1)
    items = [(t, c) for t in range(T) for c in range(len(centres))]
    for i0 in range(0, len(items), batch_size):
        batch = items[i0: i0 + batch_size]
        crops = []
        for t, c in batch:
            y, xx_ = centres[c] + off
            y0, x0 = y - half, xx_ - half
            if y0 < 0 or x0 < 0 or y0 + p > xp.shape[-2] or x0 + p > xp.shape[-1]:
                raise ValueError(f"patch at {tuple(centres[c])} leaves the frame; use pad=True or move the centre")
            crops.append(xp[:, t, y0: y0 + p, x0: x0 + p])
        xb = _as_tensor(np.stack(crops), device)
        out = model.predict_batch(xb, mask_t.expand(len(batch), -1, -1, -1).to(device)).float().cpu().numpy()
        for b, (t, c) in enumerate(batch):
            y, xx_ = centres[c]
            fy, fx = dy - half + y, dx - half + xx_                   # frame pixels of the disc
            ok = (fy >= 0) & (fy < H) & (fx >= 0) & (fx < W)
            pred_sum[:, t, fy[ok], fx[ok]] += out[b][:, dy[ok], dx[ok]]
            count[:, t, fy[ok], fx[ok]] += 1
    pred = np.where(count > 0, pred_sum / np.maximum(count, 1), 0.0).astype(np.float32)
    return pred, count


def _predict_patch_model(model, x, sampler, batch_size, device, min_coverage, patch, radius):
    radius = sampler.width / 2.0 if radius is None else float(radius)
    # the ``disc`` sampler's ``valid`` is the hidden disc of a patch, not the field: the field is the annulus
    field = annulus_field(x.shape[-2:], sampler.r_in, sampler.r_out).numpy()
    centres = tile_centres(field, radius)
    pred, count = predict_patches(model, x, centres, patch, radius, batch_size, device, pad=True)
    cov = count.min(axis=(0, 1)).astype(int)
    short = int((cov[field] < min_coverage).sum())
    if short:
        # the tiling step covers the plane for min_coverage = 1; a higher demand gets a denser grid
        step = max(1, int(math.floor(radius * math.sqrt(2.0) / (min_coverage + 1))))
        pred, count = predict_patches(model, x, tile_centres(field, radius, step), patch, radius, batch_size, device)
        cov = count.min(axis=(0, 1)).astype(int)
        short = int((cov[field] < min_coverage).sum())
        if short:
            raise RuntimeError(f"{short} pixel(s) of the working field are covered fewer than {min_coverage} times")
    return pred, cov


# -- entry point --------------------------------------------------------------------------------------------

def predict_cube(model, x, sampler, K=20, batch_size=32, ref=None, valid=None, device=None, generator=None,
                 min_coverage=1, stride=None, patch=32, radius=None):
    """Predict the speckle field of every frame of a normalised cube with a masked network.

    Parameters
    ----------
    model : MaskedModel
        A network of ``models``; its flags ``needs_ref``, ``fills_all_frames``, ``window_based`` and
        ``patch_based`` select how it is driven.
    x : np.ndarray (C + R, T, H, W)
        Normalised cube with its ``R`` context channels after the ``C`` bands, as in the training file.
    sampler : MaskSampler
        The geometry the model was trained with; ``sampler.strata`` gives the inference masks and
        ``sampler.valid`` the working field.
    K : int
        Stratified passes. One mask per pass, shared by every frame of the cube, so the coverage is the
        same for every frame and the result does not depend on ``batch_size``; the per-frame diversity
        of the research code is replaced by the stratification, which guarantees the coverage.
    batch_size : int
        Frames (or frames of windows, or patches) through the network at once.
    ref : np.ndarray (T, n, S, H, W), optional
        Reference frames of every frame (``data.context.reference_frames``), required by the models with
        ``needs_ref``.
    valid : np.ndarray (T, n) bool, optional
        False for padded slots of ``ref``; by default a slot with no data at all is padding.
    device : torch.device or str, optional
        Where the network runs; the model is moved there and moved back afterwards.
    generator : torch.Generator, optional
        Source of the random offsets of the strata; the same generator state gives the same prediction
        (a diffusion model rewinds its own sampler generator at the start, see ``DiffusionUNet``).
    min_coverage : int
        Every pixel of the working field must be hidden at least this many times; extra passes (new
        random offsets) are added until it is, or an error is raised if the sampler cannot cover the field.
    stride : int, optional
        Window stride of the window model (half a window by default); overlapping windows are averaged.
    patch, radius : int, float
        Patch side and hidden-disc radius of the patch models (the radius defaults to half the sampler
        width, the disc diameter of the ``disc`` shape).

    Returns
    -------
    pred : np.ndarray (C, T, H, W) float32
        The mean prediction of every pixel over the passes in which it was hidden (0 where never hidden,
        outside the working field).
    coverage : np.ndarray (H, W) int
        How many passes hid each pixel (the minimum over bands and frames).

    Notes
    -----
    The group models that fill every frame of a group (``fills_all_frames``) are attributed through
    their frame slot only. Their reference slots hold mosaics whose pixels come from a different frame in
    every annulus, so attributing them back needs the slot-to-frame map of every annulus; the research
    code matched them by float equality on the pixel values. Reading one slot costs ``n + 1`` more
    network time per pass than the grouped trick and is exact.
    """
    x = _check_input(model, x)
    origin = _model_device(model)
    device = origin if device is None else torch.device(device)
    model.to(device)
    if hasattr(model, "reset_sampler"):  # a diffusion model: the same noise for every prediction of a cube
        model.reset_sampler()
    try:
        if getattr(model, "patch_based", False):
            return _predict_patch_model(model, x, sampler, batch_size, device, min_coverage, patch, radius)
        if getattr(model, "window_based", False):
            return _predict_windows(model, x, sampler, K, batch_size, device, generator, min_coverage, stride)
        return _predict_frames(model, x, sampler, K, batch_size, ref, valid, device, generator, min_coverage)
    finally:
        model.to(origin)
