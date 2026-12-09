#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Contrast curves by injection and recovery, the same procedure for a model and for a baseline. At every
    separation one companion of a fixed contrast is injected at n positions around the ring (one per
    reduction, so that a companion never sits in the noise of another), the reduction is run on every
    injected cube, and the throughput is the median over the positions of the recovered aperture flux
    (injected final minus clean final, at the companion) over the injected one. The noise is the standard
    deviation of the 1-FWHM apertures of the ring in the clean final image with the companion's aperture
    left out, and the detection threshold is the Student t of Mawet et al. (2014) at the false-positive
    fraction of 5 sigma Gaussian, so that the curve is a 5-sigma-equivalent one with the small-sample
    penalty. The contrast at which the throughput was measured is reported with the curve, as a
    throughput measured on companions far above the limit is not the throughput at the limit.
"""

import numpy as np
import pandas as pd
from scipy import stats

from .inject import aperture_flux, companion_position, inject

GOLDEN_DEG = 137.50776405003785   # golden angle: the azimuth pattern turns so that no two separations line up
FPF_5SIGMA = 2.8665157187919333e-07   # one-sided Gaussian false-positive fraction at 5 sigma
TAU_REACHED = 0.05   # below this throughput the recovered flux is noise and the contrast is not a measurement


def azimuths(n, sep_index=0, golden=True, start=0.0):
    """``n`` azimuths in degrees evenly spaced around the ring, the whole set turned by ``sep_index`` golden
    angles (so that the companions of neighbouring separations never line up) and starting at ``start``."""
    base = start + np.arange(int(n)) * 360.0 / int(n)
    if golden:
        base = base + int(sep_index) * GOLDEN_DEG
    return np.mod(base, 360.0)


def n_ring_apertures(sep_px, fwhm):
    """Number of non-overlapping 1-FWHM apertures on the ring of radius ``sep_px``."""
    return int(np.floor(2.0 * np.pi * float(sep_px) / float(fwhm)))


def ring_apertures(center, sep_px, fwhm, n=None, theta0_deg=0.0):
    """``n`` ``(y, x)`` centres of the 1-FWHM apertures of the ring of radius ``sep_px`` about ``center``,
    the first at azimuth ``theta0_deg`` (the candidate's) and the others every ``360 / n`` degrees; ``n``
    defaults to the number of non-overlapping apertures."""
    cy, cx = center
    n = n_ring_apertures(sep_px, fwhm) if n is None else int(n)
    th = np.deg2rad(float(theta0_deg)) + 2.0 * np.pi * np.arange(n) / n
    return [(float(cy + sep_px * np.sin(t)), float(cx + sep_px * np.cos(t))) for t in th]


def ring_noise(frame, center, sep_px, fwhm, theta_deg):
    """``(std, mean, n_noise)`` of the aperture fluxes of the ring of ``sep_px`` with the aperture at
    ``theta_deg`` left out: the reference sample of a candidate there (Mawet et al. 2014)."""
    pos = ring_apertures(center, sep_px, fwhm, theta0_deg=theta_deg)[1:]
    if len(pos) < 2:
        return float("nan"), float("nan"), len(pos)
    ys, xs = zip(*pos)
    f = aperture_flux(frame, np.asarray(ys), np.asarray(xs), fwhm)
    return float(np.std(f, ddof=1)), float(np.mean(f)), len(pos)


def student_threshold(n_noise, fpf=FPF_5SIGMA):
    """Detection threshold on the t statistic of a candidate against ``n_noise`` reference apertures at the
    false-positive fraction ``fpf``: the Student t quantile with ``n_noise - 1`` degrees of freedom."""
    return float(stats.t.isf(float(fpf), max(int(n_noise) - 1, 1)))


def _per_sep(values, n_sep, name):
    v = np.asarray(values, dtype=float)
    if v.ndim == 0:
        return np.full(n_sep, float(v))
    if v.shape != (n_sep,):
        raise ValueError(f"{name} must be a scalar or one value per separation ({n_sep}), got {v.shape}")
    return v


def contrast_curve(reduce_fn, adi, seps_mas, contrast_per_sep, n_positions=10, fwhm=None, fpf=FPF_5SIGMA, band=0,
                   start_pa=0.0, golden=True, imlib="vip-fft", clean_final=None, verbose=False):
    """Contrast curve of one reduction on one cube by injection and recovery.

    Parameters
    ----------
    reduce_fn : callable
        ``reduce_fn(adi) -> (C, H, W)`` final image; any model chain or baseline.
    adi : ADICube
        The cube without known companions.
    seps_mas : sequence of float
        Separations of the curve.
    contrast_per_sep : float or sequence of float
        Contrast of the companion injected at every separation (one value for all, or one per separation);
        the throughput is measured at this contrast, so it should be close to the expected limit.
    n_positions : int
        Companions per separation, one per reduction, at the azimuths of :func:`azimuths`.
    fwhm : float, optional
        Aperture diameter in pixels (``adi.fwhm`` by default).
    fpf : float
        False-positive fraction of the threshold (5 sigma Gaussian by default).
    band : int or str
        The band measured (the companion is injected in every band).
    start_pa, golden : float, bool
        First azimuth and whether the pattern turns by the golden angle between separations.
    imlib : str
        Interpolation of the injection.
    clean_final : np.ndarray (C, H, W), optional
        The reduction of ``adi`` itself, when already computed; otherwise it is computed once here.
    verbose : bool

    Returns
    -------
    pandas.DataFrame with one row per separation:
        ``sep_mas``, ``sep_px``, ``contrast_injected``, ``n_positions``, ``tau`` (median over the positions of
        recovered / injected aperture flux), ``tau_std`` (their standard deviation), ``noise`` (median over
        the positions of the standard deviation of the ``n_noise`` other apertures of the ring in the clean
        image), ``n_apertures`` (apertures on the ring, candidate included), ``n_noise`` (``n_apertures - 1``),
        ``t_threshold`` (Student t at ``fpf`` with ``n_noise - 1`` degrees of freedom), ``contrast_5sigma_equivalent``
        (``t * noise * sqrt(1 + 1 / n_noise) / (tau * star_flux)``, NaN where the throughput is not positive),
        ``dmag`` (``-2.5 log10`` of it) and ``reached`` (``tau > 0.05``: the companion came out of the
        reduction; where False the contrast is not a measurement).
    """
    fwhm = float(adi.fwhm if fwhm is None else fwhm)
    c_idx = int(band) if isinstance(band, (int, np.integer)) else adi.bands.index(band)
    seps = np.asarray(seps_mas, dtype=float).ravel()
    contrasts = _per_sep(contrast_per_sep, seps.size, "contrast_per_sep")
    star = float(adi.star_flux[c_idx])
    clean = np.asarray(reduce_fn(adi) if clean_final is None else clean_final)[c_idx]
    center = adi.center
    rows = []
    for i, (sep, con) in enumerate(zip(seps, contrasts)):
        r_px = float(adi.mas_to_px(sep))
        n_ap = n_ring_apertures(r_px, fwhm)
        az = azimuths(n_positions, i, golden, start_pa)
        thru, noise = [], []
        for pa in az:
            y, x = companion_position(adi, sep, pa)
            fin = np.asarray(reduce_fn(inject(adi, sep, pa, con, imlib=imlib)))[c_idx]
            recovered = aperture_flux(fin, y, x, fwhm) - aperture_flux(clean, y, x, fwhm)
            thru.append(recovered / (con * star))   # the injected aperture flux is contrast x star flux by construction
            noise.append(ring_noise(clean, center, r_px, fwhm, pa)[0])
        thru, noise = np.asarray(thru), np.asarray(noise)
        tau = float(np.median(thru))
        sigma = float(np.nanmedian(noise))
        n_noise = max(n_ap - 1, 1)
        t_thr = student_threshold(n_noise, fpf)
        contrast = t_thr * sigma * np.sqrt(1.0 + 1.0 / n_noise) / (tau * star) if tau > 0 else float("nan")
        rows.append({"sep_mas": float(sep), "sep_px": r_px, "contrast_injected": float(con),
                     "n_positions": int(n_positions),
                     "tau": tau, "tau_std": float(np.std(thru, ddof=1)) if thru.size > 1 else float("nan"),
                     "noise": sigma, "n_apertures": int(n_ap), "n_noise": int(n_noise), "t_threshold": t_thr,
                     "contrast_5sigma_equivalent": float(contrast),
                     "dmag": float(-2.5 * np.log10(contrast)) if np.isfinite(contrast) and contrast > 0
                     else float("nan"),
                     "reached": bool(tau > TAU_REACHED)})
        if verbose:
            print(f"[contrast_curve] {sep:7.1f} mas  tau {tau:6.3f}  noise {sigma:10.4g}  contrast {contrast:9.3g}  "
                  f"reached {rows[-1]['reached']}", flush=True)
    return pd.DataFrame(rows)


def paired_dmag(curve_a, curve_b, column="contrast_5sigma_equivalent"):
    """Compare two curves separation by separation: ``dmag = -2.5 log10(c_a / c_b)``, positive where ``a``
    reaches a fainter contrast than ``b``. Only the separations present in both enter; ``reached`` is True
    where both curves reached their companion, and the difference is a measurement only there."""
    a = curve_a[["sep_mas", column, "reached"]].rename(columns={column: "contrast_a", "reached": "reached_a"})
    b = curve_b[["sep_mas", column, "reached"]].rename(columns={column: "contrast_b", "reached": "reached_b"})
    m = a.merge(b, on="sep_mas", how="inner").sort_values("sep_mas").reset_index(drop=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        m["dmag"] = -2.5 * np.log10(m["contrast_a"].to_numpy(float) / m["contrast_b"].to_numpy(float))
    m["reached"] = m["reached_a"].astype(bool) & m["reached_b"].astype(bool)
    return m[["sep_mas", "contrast_a", "contrast_b", "dmag", "reached"]]
