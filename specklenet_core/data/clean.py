#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Per-cube cleaning: crop, bad-frame rejection, bad-pixel correction, recentring and frame capping.
    Every step takes an ADICube and returns a new one whose bands keep the same frames (a frame is
    dropped in every band when any band rejects it) and whose meta["clean"] carries a report, so the
    builder can store exactly what was done. The bad-pixel detection is a vectorised version of VIP's
    neighbourhood sigma clipping (the same rule, a median and a standard deviation of the window around
    each pixel, the pixel excluded) and the replacement averages the good pixels of a window that grows
    with the size of the bad blob. Nothing here draws random numbers.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter, label
from vip_hci.preproc import cube_crop_frames, cube_detect_badfr_correlation, cube_shift, frame_shift
from vip_hci.var import frame_center

from ..types import ADICube

# thresholds (px) of the recentring decision; see measure_centre
CENTRE_THRESHOLDS = {
    "band_diff_max": 1.0,     # the bands disagree by this or more: not trusted
    "last_step_max": 0.5,     # the last iteration still moved this much: not converged
    "offset_max": 2.2,        # an offset this large is not believed on the halo alone
    "big_shift": 1.0,         # a shift this large on a halo more asymmetric than big_asym: not trusted
    "big_asym": 0.55,
    "drop_offset": 3.0,       # failed and this far off: the cube is broken (star off the mask, binary)
    "min_shift": 0.3,         # trusted offsets below this are left alone
}


def _report(adi, **entries):
    """A copy of ``adi.meta`` with ``entries`` merged into its ``clean`` report."""
    clean = {**adi.meta.get("clean", {}), **entries}
    return {**adi.meta, "clean": clean}


def _kept_frames(adi):
    """Indices, in the raw cube, of the frames ``adi`` still holds (identity when nothing was dropped)."""
    kept = adi.meta.get("clean", {}).get("kept_frames")
    return np.arange(adi.n_frames) if kept is None else np.asarray(kept, dtype=int)


def _select(adi, idx, **entries):
    """``adi`` restricted to the frames ``idx`` (positions in the current cube), the report updated."""
    idx = np.asarray(idx, dtype=int)
    out = adi.select_frames(idx)
    out.meta = _report(adi, kept_frames=_kept_frames(adi)[idx].tolist(), **entries)
    return out


def _high_outliers(values, sigma):
    """Robust high outliers of a 1-D sample: above ``median + sigma * 1.4826 MAD``. Nothing is flagged
    when the MAD is zero (identical values), where the rule would flag everything above the median."""
    values = np.asarray(values, dtype=np.float64)
    med = float(np.median(values))
    mad = 1.4826 * float(np.median(np.abs(values - med)))
    if mad <= 0:
        return np.zeros(values.shape, dtype=bool)
    return values > med + sigma * mad


# -- geometry -----------------------------------------------------------------------------------

def crop(adi, size):
    """Centre-crop every frame to ``size`` x ``size`` (``force=True`` keeps the requested size whatever
    the parity of the input; the star stays at ``frame_center`` of the cropped frame)."""
    size = int(size)
    if size >= adi.size:
        return adi
    cube = np.stack([cube_crop_frames(adi.cube[c], size=size, force=True, verbose=False) for c in range(adi.n_bands)])
    return adi.with_cube(cube.astype(np.float32), **{"clean": {**adi.meta.get("clean", {}), "crop": size}})


def cap_frames(adi, max_frames):
    """Keep at most ``max_frames`` frames, evenly spread over the sequence so the whole field rotation
    survives (never the first N)."""
    if not max_frames or adi.n_frames <= int(max_frames):
        return adi
    idx = np.unique(np.round(np.linspace(0, adi.n_frames - 1, int(max_frames))).astype(int))
    return _select(adi, idx, cap={"max_frames": int(max_frames), "from": int(adi.n_frames), "to": int(idx.size)})


# -- bad frames -----------------------------------------------------------------------------------

def _ssim_keep(cube, thr, min_keep, crop_px):
    """Frames whose SSIM against the median frame is above ``thr``; the threshold is relaxed by 10 %
    until at least ``min_keep`` frames survive, and the filter is skipped when it would collapse."""
    n = cube.shape[0]
    cube = np.nan_to_num(cube.astype(np.float32))
    ref = np.median(cube, axis=0)
    size = int(min(crop_px, cube.shape[-1] - 2))
    cur = float(thr)
    while cur >= 0.1:
        good, _ = cube_detect_badfr_correlation(cube, frame_ref=ref, crop_size=size, dist="ssim", threshold=cur,
                                                plot=False, verbose=False)
        if len(good) >= min_keep:
            return np.asarray(good, dtype=int), cur
        cur *= 0.9
    return np.arange(n), None


def drop_bad_frames(adi, ssim_thr=0.9, min_keep_frac=0.7, mse_sigma=5.0, bright_sigma=5.0, crop_px=30):
    """Reject bad frames in three passes, each on the survivors of the previous one, per band; a frame
    is kept when it passes in every band.

    1. SSIM against the median frame on the central ``crop_px`` pixels (poor AO correction, seeing
       bursts); the threshold is relaxed until ``min_keep_frac`` of the frames survive.
    2. MSE against the median frame, robust high outliers (localised bright artefacts SSIM misses).
    3. The brightest pixel of the frame, robust high outliers (a single hot spike).
    """
    n = adi.n_frames
    min_keep = max(2, int(np.ceil(min_keep_frac * n)))
    keep_all = np.ones(n, dtype=bool)
    report = {}
    for c, band in enumerate(adi.bands):
        cube = adi.cube[c]
        idx_ssim, thr_used = _ssim_keep(cube, ssim_thr, min_keep, crop_px)
        sub = np.nan_to_num(cube[idx_ssim].astype(np.float32))
        mse = ((sub - np.median(sub, axis=0)) ** 2).mean(axis=(1, 2))
        idx_mse = idx_ssim[~_high_outliers(mse, mse_sigma)]
        maxes = np.nan_to_num(cube[idx_mse]).reshape(idx_mse.size, -1).max(axis=1)
        idx_keep = idx_mse[~_high_outliers(maxes, bright_sigma)]
        keep_band = np.zeros(n, dtype=bool)
        keep_band[idx_keep] = True
        keep_all &= keep_band
        report[band] = {"ssim": int(n - idx_ssim.size), "ssim_thr": thr_used, "mse": int(idx_ssim.size - idx_mse.size),
                        "bright": int(idx_mse.size - idx_keep.size)}
    idx = np.flatnonzero(keep_all)
    dropped = np.flatnonzero(~keep_all)
    report = {"dropped": int(dropped.size), "dropped_idx": _kept_frames(adi)[dropped].tolist(), "per_band": report}
    return _select(adi, idx, bad_frames=report)


# -- bad pixels -----------------------------------------------------------------------------------

def detect_bad_pixels(frame, sigma=5.0, window=5, protect_radius_px=0):
    """Isolated bad pixels of one frame: pixels farther than ``sigma`` standard deviations from the
    median of their ``window`` x ``window`` neighbourhood (the pixel itself excluded, edges reflected),
    the rule of VIP's ``clip_array`` computed for every pixel at once. Non-finite pixels are bad; a
    disc of ``protect_radius_px`` around the star is never flagged (the core is peaked, not broken)."""
    frame = np.asarray(frame)
    finite = np.isfinite(frame)
    f = np.where(finite, frame, 0).astype(np.float32)
    half = int(window) // 2
    padded = np.pad(f, half, mode="reflect")
    win = sliding_window_view(padded, (window, window)).reshape(f.shape[0], f.shape[1], window * window)
    neigh = np.delete(win, window * window // 2, axis=-1)
    med = np.median(neigh, axis=-1)
    std = np.maximum(neigh.std(axis=-1), 1e-12)
    bad = (np.abs(f - med) > sigma * std) | ~finite
    if protect_radius_px and protect_radius_px > 0:
        cy, cx = frame_center(f)
        yy, xx = np.mgrid[: f.shape[0], : f.shape[1]]
        bad &= np.hypot(yy - cy, xx - cx) > protect_radius_px
    return bad


def replace_bad_pixels(frame, bad, size_max=21):
    """Replace the pixels flagged in ``bad`` by the mean of the good pixels of a window around them
    whose side is ``2 N + 1`` for a blob of ``N`` connected bad pixels (capped at ``size_max``), so a
    larger blob reaches enough good neighbours and a lone pixel is replaced from its 3 x 3."""
    out = np.asarray(frame, dtype=np.float32).copy()
    if not bad.any():
        return out
    labels, _ = label(bad)
    blob_size = np.bincount(labels.ravel())
    max_half = size_max // 2
    masked = out.copy()
    masked[bad] = np.nan
    padded = np.pad(masked, max_half, mode="reflect")
    ys, xs = np.nonzero(bad)
    values = np.empty(ys.size, dtype=np.float32)
    for k, (y, x) in enumerate(zip(ys, xs)):
        half = min(2 * blob_size[labels[y, x]] + 1, size_max) // 2
        py, px = y + max_half, x + max_half
        with np.errstate(all="ignore"):
            values[k] = np.nanmean(padded[py - half: py + half + 1, px - half: px + half + 1])
    out[ys, xs] = np.nan_to_num(values)
    return out


def fix_bad_pixels(adi, sigma=5.0, protect_radius_px=0, window=5, size_max=21):
    """Detect and replace the isolated bad pixels of every frame of every band (the detector differs
    between bands, so the maps are per band and per frame)."""
    cube = np.empty_like(adi.cube)
    counts = {}
    for c, band in enumerate(adi.bands):
        n = 0
        for t in range(adi.n_frames):
            bad = detect_bad_pixels(adi.cube[c, t], sigma=sigma, window=window, protect_radius_px=protect_radius_px)
            cube[c, t] = replace_bad_pixels(adi.cube[c, t], bad, size_max=size_max)
            n += int(bad.sum())
        counts[band] = n
    out = adi.with_cube(cube)
    out.meta = _report(adi, bad_pixels=counts)
    return out


# -- recentring -----------------------------------------------------------------------------------

def _centre_annulus(frame, r_in, r_out, hp_sigma):
    """High-passed annulus of ``frame`` as an odd-sized array whose middle pixel is the frame centre
    (so ``a[::-1, ::-1]`` is the rotation by 180 degrees about the star)."""
    f = np.nan_to_num(np.asarray(frame, dtype=np.float32))
    cy, cx = (int(v) for v in frame_center(f))
    c = min(cy, cx, f.shape[0] - 1 - cy, f.shape[1] - 1 - cx)
    f = f[cy - c: cy + c + 1, cx - c: cx + c + 1]
    yy, xx = np.mgrid[: f.shape[0], : f.shape[1]]
    r = np.hypot(yy - c, xx - c)
    inside = (r >= r_in) & (r <= min(r_out, c - 2.0))
    f = f - gaussian_filter(f, hp_sigma)
    return np.where(inside, f, 0.0)


def _xcorr_peak(a, b, search=6):
    """Sub-pixel ``(dx, dy)`` of the cross-correlation peak of ``a`` and ``b`` within ``search`` px of
    zero, refined by a parabolic fit."""
    cc = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b)))))
    c0 = np.array(cc.shape) // 2
    w = cc[c0[0] - search: c0[0] + search + 1, c0[1] - search: c0[1] + search + 1]
    iy, ix = np.unravel_index(np.argmax(w), w.shape)
    iy, ix = int(np.clip(iy, 1, w.shape[0] - 2)), int(np.clip(ix, 1, w.shape[1] - 2))

    def para(m, z, p):
        d = m - 2 * z + p
        return 0.0 if d == 0 else 0.5 * (m - p) / d

    return (ix - search + para(w[iy, ix - 1], w[iy, ix], w[iy, ix + 1]),
            iy - search + para(w[iy - 1, ix], w[iy, ix], w[iy + 1, ix]))


def measure_centre(adi, n_frames=200, n_iter=3, annulus_fwhm=(3.5, None), hp_sigma_fwhm=0.75, thresholds=None):
    """Offset of the star from the frame centre, from the centro-symmetry of the halo.

    Per band, the median of up to ``n_frames`` frames spread over the sequence is high-passed on an
    annulus and cross-correlated with its 180-degree rotation; the peak sits at twice the offset. The
    measurement is iterated ``n_iter`` times and the bands are averaged (the star is achromatic).

    Returns
    -------
    dict
        ``dx, dy`` (px, the star is at centre + (dx, dy)), ``offset``, ``asym``, ``last_step``,
        ``band_diff`` and ``status`` in ``shift`` (trusted and worth applying), ``centred`` (trusted,
        below ``min_shift``), ``failed`` (not trusted, the cube is left as it is) or ``broken`` (not
        trusted and far off, the cube should not be used).
    """
    thr = {**CENTRE_THRESHOLDS, **(thresholds or {})}
    r_in = annulus_fwhm[0] * adi.fwhm
    r_out = np.inf if annulus_fwhm[1] is None else annulus_fwhm[1] * adi.fwhm
    hp = hp_sigma_fwhm * adi.fwhm
    idx = np.unique(np.round(np.linspace(0, adi.n_frames - 1, min(n_frames, adi.n_frames))).astype(int))
    per_band = []
    for c in range(adi.n_bands):
        med = np.nan_to_num(np.nanmedian(adi.cube[c, idx], axis=0))
        sx = sy = 0.0
        step = np.nan
        for it in range(n_iter):
            cur = med if it == 0 else frame_shift(med, -sy, -sx, imlib="vip-fft")
            a = _centre_annulus(cur, r_in, r_out, hp)
            ex, ey = _xcorr_peak(a, a[::-1, ::-1])
            sx, sy, step = sx + ex / 2.0, sy + ey / 2.0, float(np.hypot(ex, ey) / 2.0)
        a = _centre_annulus(frame_shift(med, -sy, -sx, imlib="vip-fft"), r_in, r_out, hp)
        d = a - a[::-1, ::-1]
        per_band.append((sx, sy, step, float(np.sum(d ** 2) / (2 * np.sum(a ** 2) + 1e-12))))
    arr = np.array(per_band, dtype=float)
    dx, dy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
    offset = float(np.hypot(dx, dy))
    asym, last_step = float(arr[:, 3].mean()), float(arr[:, 2].max())
    band_diff = float(np.hypot(*(arr[0, :2] - arr[1, :2]))) if len(arr) > 1 else 0.0
    failed = (band_diff >= thr["band_diff_max"] or last_step >= thr["last_step_max"] or offset >= thr["offset_max"]
              or (offset >= thr["big_shift"] and asym > thr["big_asym"]))
    if failed:
        status = "broken" if offset >= thr["drop_offset"] else "failed"
    else:
        status = "shift" if offset >= thr["min_shift"] else "centred"
    return {"dx": dx, "dy": dy, "offset": offset, "asym": asym, "last_step": last_step, "band_diff": band_diff,
            "status": status}


def recentre(adi, dx, dy, imlib="vip-fft"):
    """Shift every frame of every band by ``(-dx, -dy)`` so the star lands on the frame centre (Fourier
    shift by default, no loss of resolution on well-sampled frames)."""
    cube = np.stack([cube_shift(np.nan_to_num(adi.cube[c]), -dy, -dx, imlib=imlib) for c in range(adi.n_bands)])
    out = adi.with_cube(cube.astype(np.float32))
    out.meta = _report(adi, recentre={"dx": float(dx), "dy": float(dy), "imlib": imlib})
    return out


# -- cross-cube flux level ---------------------------------------------------------------------------

def flux_level(adi, pct=99.9):
    """One number for the brightness of a cube: a high percentile of its pixels (robust to a few hot
    pixels, unlike the maximum), over all bands."""
    return float(np.nanpercentile(adi.cube, pct))


def is_flux_outlier(adi, reference, sigma=5.0, pct=99.9):
    """True when the flux level of ``adi`` is a robust high outlier of the levels of ``reference``,
    a sequence of ADICubes or of flux levels (``median + sigma * 1.4826 MAD``). Fewer than three
    reference values cannot define an outlier and give False."""
    levels = [flux_level(r, pct) if isinstance(r, ADICube) else float(r) for r in reference]
    if len(levels) < 3:
        return False
    return bool(_high_outliers(np.append(levels, flux_level(adi, pct)), sigma)[-1])


# -- the pipeline ---------------------------------------------------------------------------------

class Cleaner:
    """The cleaning pipeline of one cube, in this order: centre measurement on the full frame (when
    ``recenter``), frame cap (so a cube with thousands of frames is not cleaned in full), crop,
    bad-frame rejection, bad-pixel correction and the shift that recentres the star.

    Parameters
    ----------
    fov_size : int, optional
        Side of the cropped frames; ``None`` keeps the stored size.
    bad_frames : bool
        Run :func:`drop_bad_frames` with ``ssim_thr``, ``min_keep_frac``, ``mse_sigma``, ``bright_sigma``.
    bad_pixels : bool
        Run :func:`fix_bad_pixels` with ``badpix_sigma`` and ``protect_radius_px``.
    recenter : bool
        Measure the star offset and shift the cube when the measurement is trusted.
    max_frames : int, optional
        Cap on the number of raw frames before the heavy steps (the builder has its own, final cap).
    """

    def __init__(self, fov_size=None, bad_frames=True, ssim_thr=0.9, min_keep_frac=0.7, mse_sigma=5.0, bright_sigma=5.0,
                 bad_pixels=True, badpix_sigma=5.0, protect_radius_px=0, recenter=False, max_frames=None,
                 ssim_crop_px=30):
        self.fov_size = fov_size
        self.bad_frames = bool(bad_frames)
        self.ssim_thr = float(ssim_thr)
        self.min_keep_frac = float(min_keep_frac)
        self.mse_sigma = float(mse_sigma)
        self.bright_sigma = float(bright_sigma)
        self.bad_pixels = bool(bad_pixels)
        self.badpix_sigma = float(badpix_sigma)
        self.protect_radius_px = float(protect_radius_px)
        self.recenter = bool(recenter)
        self.max_frames = max_frames
        self.ssim_crop_px = int(ssim_crop_px)

    def to_dict(self):
        return {"fov_size": self.fov_size, "bad_frames": self.bad_frames, "ssim_thr": self.ssim_thr,
                "min_keep_frac": self.min_keep_frac, "mse_sigma": self.mse_sigma, "bright_sigma": self.bright_sigma,
                "bad_pixels": self.bad_pixels, "badpix_sigma": self.badpix_sigma,
                "protect_radius_px": self.protect_radius_px,
                "recenter": self.recenter, "max_frames": self.max_frames, "ssim_crop_px": self.ssim_crop_px}

    @classmethod
    def from_dict(cls, d):
        return cls(**d)

    def run(self, adi, rng=None):
        """Clean ``adi``. ``rng`` is accepted for uniformity with the other stages and unused: every
        step is deterministic. The report is in ``meta["clean"]`` (params, kept_frames, per step)."""
        adi = adi.with_cube(adi.cube, clean={"params": self.to_dict(), "n_frames_in": int(adi.n_frames),
                                             "kept_frames": list(range(adi.n_frames))})
        centre = measure_centre(adi) if self.recenter else None
        if centre is not None:
            adi.meta = _report(adi, centre=centre)
        adi = cap_frames(adi, self.max_frames)
        if self.fov_size:
            adi = crop(adi, self.fov_size)
        if self.bad_frames:
            adi = drop_bad_frames(adi, self.ssim_thr, self.min_keep_frac, self.mse_sigma, self.bright_sigma,
                                  self.ssim_crop_px)
        if self.bad_pixels:
            adi = fix_bad_pixels(adi, self.badpix_sigma, self.protect_radius_px)
        if centre is not None and centre["status"] == "shift":
            adi = recentre(adi, centre["dx"], centre["dy"])
        adi.meta = _report(adi, n_frames_out=int(adi.n_frames))
        return adi
