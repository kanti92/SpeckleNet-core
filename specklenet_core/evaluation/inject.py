#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Fake companions and aperture photometry, the two measurements every evaluation rests on. A companion
    is injected frame by frame with VIP's frame_inject_companion at the position that rotates with the
    parallactic angle, exactly as the synthetic cubes are built, with the normalised PSF of the cube
    scaled by contrast times the star flux, so that its 1-FWHM aperture flux is the contrast in units of
    the star. Positions follow the convention of the package, position angle from +x counter-clockwise
    about VIP's frame centre, and fluxes are read with VIP's aperture_flux (exact pixel overlap) so that
    the throughput of the models and of the baselines is measured with one and the same function.
"""

import numpy as np
from vip_hci.fm import frame_inject_companion
from vip_hci.metrics import aperture_flux as vip_aperture_flux



def companion_position(adi, sep_mas, pa_deg):
    """``(y, x)`` of a companion at ``sep_mas`` and position angle ``pa_deg`` (from +x counter-clockwise)
    in the derotated image, about ``adi.center``."""
    cy, cx = adi.center
    r = float(adi.mas_to_px(sep_mas))
    th = np.deg2rad(float(pa_deg))
    return float(cy + r * np.sin(th)), float(cx + r * np.cos(th))


def _band_indices(adi, bands):
    if bands is None:
        return list(range(adi.n_bands))
    out = []
    for b in bands:
        out.append(int(b) if isinstance(b, (int, np.integer)) else adi.bands.index(b))
    return out


def inject(adi, sep_mas, pa_deg, contrast, bands=None, imlib="vip-fft", interpolation="lanczos4"):
    """A copy of ``adi`` with one companion injected in every frame.

    Parameters
    ----------
    adi : ADICube
    sep_mas, pa_deg : float
        Separation and position angle in the derotated image (from +x counter-clockwise); in frame ``t``
        the companion sits at ``pa_deg - angles[t]``, so that derotating by ``-angles[t]`` brings it back.
    contrast : float
        Flux in units of the star flux of each band (``adi.star_flux``); the normalised PSF of the band
        carries unit flux in a 1-FWHM aperture, so the injected aperture flux is ``contrast * star_flux``.
    bands : sequence of int or str, optional
        Bands that receive the companion (all by default).
    imlib, interpolation : str
        Sub-pixel shift of the PSF (``opencv`` where speed matters).

    Returns
    -------
    ADICube whose ``meta["injected"]`` lists every injection (``sep_mas``, ``pa_deg``, ``contrast``, ``bands``,
    ``y``, ``x`` in the derotated image).
    """
    cube = np.array(adi.cube, dtype=np.float32, copy=True)
    cy, cx = adi.center
    r = float(adi.mas_to_px(sep_mas))
    idx = _band_indices(adi, bands)
    for c in idx:
        flux = float(contrast) * float(adi.star_flux[c])
        for t in range(adi.n_frames):
            th = np.deg2rad(float(pa_deg) - adi.angles[t])
            cube[c, t] = frame_inject_companion(cube[c, t], adi.psf[c], cy + r * np.sin(th), cx + r * np.cos(th), flux,
                                                imlib=imlib, interpolation=interpolation)
    y, x = companion_position(adi, sep_mas, pa_deg)
    record = {"sep_mas": float(sep_mas), "pa_deg": float(pa_deg), "contrast": float(contrast),
              "bands": [adi.bands[c] for c in idx], "y": y, "x": x}
    injected = list(adi.meta.get("injected", [])) + [record]
    return adi.with_cube(cube, injected=injected)


def aperture_flux(frame, y, x, fwhm):
    """Flux of ``frame`` in the circular aperture of diameter ``fwhm`` centred on ``(y, x)``, exact pixel
    overlap (``vip_hci.metrics.aperture_flux``). Scalars give a float, sequences an array."""
    ys, xs = np.atleast_1d(np.asarray(y, dtype=float)), np.atleast_1d(np.asarray(x, dtype=float))
    if ys.shape != xs.shape:
        raise ValueError("y and x must have the same shape")
    out = np.asarray(vip_aperture_flux(np.asarray(frame, dtype=np.float64), ys, xs, float(fwhm)), dtype=float)
    return float(out[0]) if np.ndim(y) == 0 else out

