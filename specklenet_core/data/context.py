#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Temporal context of a frame from the rest of its own cube, with the rotation exclusion of ADI. A
    single frame does not tell the network how the speckles of this night behave, so every frame gets
    the temporal median and standard deviation of the cube as extra channels, or whole reference frames.
    A companion rotates with the parallactic angle, so the reference of frame i at radius r is built
    only from the frames whose rotation moves a source at r by more than min_rot_fwhm FWHM, annulus by
    annulus, exactly as PCA-ADI builds its library. Where nothing qualifies the reference is zero and the
    n_ref channel says so, since "no reference" is not "reference equal to zero".
"""

import numpy as np
from vip_hci.var import frame_center

TAG_ROTATION_DEG, TAG_TIME_FRAMES, TAG_CLIP = 30.0, 50.0, 3.0   # scaling of the rotation / time tags
TAG_NAMES = ("dang", "dt", "ok")


def context_channel_names(bands):
    """Channel names of :func:`cube_context`: medians per band, deviations per band, ``n_ref``."""
    return [f"med_{b}" for b in bands] + [f"std_{b}" for b in bands] + ["n_ref"]


def n_context_channels(n_bands):
    return 2 * int(n_bands) + 1


def exclusion_half_angle(r_px, fwhm, min_rot_fwhm=1.0):
    """Rotation (degrees) that moves a source at ``r_px`` by ``min_rot_fwhm`` FWHM."""
    return float(np.degrees(min_rot_fwhm * fwhm / max(float(r_px), 1e-3)))


def annuli(size, fwhm, annulus_fwhm=1.0):
    """Concentric annuli of width ``annulus_fwhm`` FWHM (at least 1 px) covering the whole frame, corners
    included: list of ``(r_mid, flat pixel indices)`` about ``frame_center``."""
    width = max(float(annulus_fwhm) * float(fwhm), 1.0)
    cy, cx = frame_center(np.zeros((size, size)))
    yy, xx = np.mgrid[:size, :size]
    r = np.hypot(yy - cy, xx - cx).ravel()
    edges = np.arange(0.0, r.max() + 2 * width, width)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        idx = np.flatnonzero((r >= a) & (r < b))
        if idx.size:
            out.append((0.5 * (a + b), idx))
    return out


def cube_context(adi_norm, annulus_fwhm=1.0, min_rot_fwhm=1.0):
    """Per-frame temporal statistics of a normalised cube with rotation exclusion.

    Returns
    -------
    np.ndarray (R, T, H, W) float32
        Channels ``[median per band, std per band, n_ref]``; ``n_ref`` is the fraction of the frames
        used (constant within an annulus), zero where no frame rotated enough.
    """
    cube = np.asarray(adi_norm.cube, dtype=np.float32)
    ang = np.asarray(adi_norm.angles, dtype=np.float64)
    C, T, H, W = cube.shape
    flat = cube.reshape(C, T, H * W)
    out = np.zeros((2 * C + 1, T, H * W), dtype=np.float32)
    for r_mid, idx in annuli(H, adi_norm.fwhm, annulus_fwhm):
        delta = exclusion_half_angle(r_mid, adi_norm.fwhm, min_rot_fwhm)
        sub = flat[:, :, idx]
        for i in range(T):
            valid = np.abs(ang - ang[i]) > delta
            n = int(valid.sum())
            if n == 0:
                continue
            sel = sub[:, valid]
            out[:C, i, idx] = np.median(sel, axis=1) if n > 1 else sel[:, 0]
            out[C: 2 * C, i, idx] = sel.std(axis=1) if n > 1 else 0.0
            out[2 * C, i, idx] = n / T
    return out.reshape(2 * C + 1, T, H, W)


# -- reference frames --------------------------------------------------------------------------------

def direct_indices(angles, fwhm, n, min_rot_fwhm=1.0, sep_px=40.0):
    """``(T, n)`` indices of the direct reference frames of every frame: real frames, the nearest in
    rotation that are more than the exclusion half-angle at ``sep_px`` away from the frame and from each
    other, found by walking away from the frame in both senses of the rotation; the slots are filled by
    distance in time, nearest first. A cube that does not rotate enough gets ``n`` frames spread evenly
    over the rest of the cube. -1 when the cube has a single frame."""
    ang = np.asarray(angles, dtype=np.float64)
    T = ang.shape[0]
    t = np.arange(T, dtype=np.float64)
    out = np.full((T, n), -1, dtype=np.int64)
    if T < 2:
        return out
    delta = exclusion_half_angle(sep_px, fwhm, min_rot_fwhm)
    by_ang = np.argsort(ang, kind="stable")
    a = ang[by_ang]
    nxt = np.searchsorted(a, a + delta, side="right")
    prv = np.searchsorted(a, a - delta, side="left") - 1
    rank = np.empty(T, dtype=np.int64)
    rank[by_ang] = np.arange(T)
    for i in range(T):
        got = []
        for step in (nxt, prv):
            j = rank[i]
            for _ in range(n):
                j = step[j]
                if j < 0 or j >= T:
                    break
                got.append(by_ang[j])
        if len(got) >= n:
            got = np.asarray(got)
            out[i] = got[np.lexsort((t[got], np.abs(t[got] - t[i])))][:n]
        else:
            rest = np.delete(np.arange(T), i)
            pick = rest[np.round(np.linspace(0, rest.size - 1, n)).astype(int)]
            out[i] = pick[np.lexsort((t[pick], np.abs(t[pick] - t[i])))]
    return out


def reference_indices(angles, fwhm, size, n, mode="mosaic", sep_px=40.0, min_rot_fwhm=1.0, annulus_fwhm=1.0):
    """Which frames fill the ``n`` reference slots of every frame, per annulus.

    Returns ``(annuli, idx)`` with ``idx`` of shape ``(A, T, n)``. In ``mosaic`` mode slot ``j`` of
    frame ``i`` holds, in each annulus, the j-th nearest frame in time among those that pass the rotation
    exclusion of that annulus (the nearest ones repeated when fewer pass, -1 when none). In ``direct``
    mode the same real frames (:func:`direct_indices`) fill every annulus.
    """
    ang = np.asarray(angles, dtype=np.float64)
    T = ang.shape[0]
    rings = annuli(size, fwhm, annulus_fwhm)
    if mode == "direct":
        d = direct_indices(ang, fwhm, n, min_rot_fwhm, sep_px)
        return rings, np.broadcast_to(d[None], (len(rings),) + d.shape).copy()
    if mode != "mosaic":
        raise ValueError(f"mode must be mosaic or direct, got {mode!r}")
    t = np.arange(T, dtype=np.float64)
    dt = np.abs(t[:, None] - t[None, :])
    dang = np.abs(ang[:, None] - ang[None, :])
    idx = np.full((len(rings), T, n), -1, dtype=np.int64)
    for a, (r_mid, _) in enumerate(rings):
        valid = dang > exclusion_half_angle(r_mid, fwhm, min_rot_fwhm)
        cost = np.where(valid, dt, np.inf)
        # nearest valid first; a tie (one frame before, one after) is broken by the time order
        order = np.lexsort((np.broadcast_to(t, (T, T)), cost), axis=1)
        n_valid = valid.sum(axis=1)
        for i in range(T):
            if n_valid[i] > 0:
                idx[a, i] = np.resize(order[i, : min(int(n_valid[i]), n)], n)
    return rings, idx


def slot_channel_names(bands, tags=True):
    """Channel names of one reference slot: the bands, then the tags."""
    return [str(b) for b in bands] + (list(TAG_NAMES) if tags else [])


def _tag_values(angles, i, src):
    """Rotation and time of the source frames ``src`` relative to frame ``i``, scaled and clipped."""
    ang = np.asarray(angles, dtype=np.float64)
    src = np.asarray(src)
    dang = np.clip((ang[src] - ang[i]) / TAG_ROTATION_DEG, -TAG_CLIP, TAG_CLIP)
    dt = np.clip((src - i) / TAG_TIME_FRAMES, -TAG_CLIP, TAG_CLIP)
    return dang.astype(np.float32), dt.astype(np.float32)


def reference_frames_single(fetch, angles, fwhm, i, n, size, n_bands, mode="mosaic", sep_px=40.0, tags=True,
                            min_rot_fwhm=1.0, annulus_fwhm=1.0, precomputed=None):
    """The reference slots ``(n, S, H, W)`` of frame ``i`` of a cube, loading only the frames needed
    through ``fetch(indices) -> (len, C, H, W)``. ``precomputed`` is the result of
    :func:`reference_indices` for this cube (it depends on the angles only, so a loader caches it)."""
    rings, idx = precomputed if precomputed is not None else reference_indices(
        angles, fwhm, size, n, mode, sep_px, min_rot_fwhm, annulus_fwhm)
    S = n_bands + (len(TAG_NAMES) if tags else 0)
    out = np.zeros((n, S, size * size), dtype=np.float32)
    need = idx[:, i, :]
    uniq = np.unique(need[need >= 0])
    if uniq.size == 0:
        return out.reshape(n, S, size, size)
    src = np.asarray(fetch(uniq), dtype=np.float32).reshape(uniq.size, n_bands, size * size)
    pos = {int(u): k for k, u in enumerate(uniq)}
    for a, (_, pix) in enumerate(rings):
        for j in range(n):
            f = int(need[a, j])
            if f < 0:
                continue
            # index the slot view in two steps: a slice and an index array together would transpose
            out[j, :n_bands][:, pix] = src[pos[f]][:, pix]
            if tags:
                dang, dt = _tag_values(angles, i, [f])
                out[j, n_bands:][:, pix] = np.array([dang[0], dt[0], 1.0], dtype=np.float32)[:, None]
    return out.reshape(n, S, size, size)


def reference_frames(adi_norm, n=8, mode="mosaic", sep_mas=None, tags=True, rng=None, min_rot_fwhm=1.0,
                     annulus_fwhm=1.0):
    """Reference frames of every frame of a normalised cube.

    Parameters
    ----------
    adi_norm : ADICube
        Normalised cube.
    n : int
        Slots per frame.
    mode : {"mosaic", "direct"}
        Composites built annulus by annulus from the nearest frames that pass the exclusion of that
        annulus, or whole real frames chosen at the separation ``sep_mas``.
    sep_mas : float, optional
        Separation that sets the exclusion of the direct mode (500 mas by default).
    tags : bool
        Append three channels per slot: rotation and time relative to the frame (scaled, clipped) and
        1 where the slot holds data (per annulus for the mosaics).
    rng : numpy.random.Generator, optional
        Accepted for uniformity with the other stages; the selection is deterministic and ignores it.

    Returns
    -------
    (np.ndarray (T, n, S, H, W) float32, list of str)
        The slots and the names of the ``S`` channels of one slot.
    """
    cube = np.asarray(adi_norm.cube, dtype=np.float32)
    C, T, H, W = cube.shape
    sep_px = float(adi_norm.mas_to_px(500.0 if sep_mas is None else sep_mas))
    rings, idx = reference_indices(adi_norm.angles, adi_norm.fwhm, H, n, mode, sep_px, min_rot_fwhm, annulus_fwhm)
    S = C + (len(TAG_NAMES) if tags else 0)
    flat = cube.reshape(C, T, H * W)
    out = np.zeros((T, n, S, H * W), dtype=np.float32)
    for a, (_, pix) in enumerate(rings):
        for j in range(n):
            src = idx[a, :, j]
            ok = np.flatnonzero(src >= 0)
            if ok.size == 0:
                continue
            # one fancy-index assignment per (annulus, slot): a chained one would write into a copy
            out[np.ix_(ok, [j], np.arange(C), pix)] = np.transpose(flat[:, src[ok]][:, :, pix], (1, 0, 2))[:, None]
            if tags:
                dang, dt = _tag_values(adi_norm.angles, ok, src[ok])
                vals = np.stack([dang, dt, np.ones_like(dang)], axis=1)
                out[np.ix_(ok, [j], np.arange(C, S), pix)] = vals[:, None, :, None]
    return out.reshape(T, n, S, H, W), slot_channel_names(adi_norm.bands, tags)
