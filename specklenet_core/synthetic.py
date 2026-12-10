#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Synthetic angular-differential-imaging cubes, so that the notebooks and the tests run without any
    telescope data. The point is the structure of the problem, not realism. A speckle field made of
    PSF-sized blobs stays fixed on the detector while the sky rotates, its amplitudes drift slowly from
    frame to frame, a smooth halo falls with radius, photon noise is added, and a companion injected
    with VIP rotates with the parallactic angle like a real one.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from vip_hci.fm import frame_inject_companion, normalize_psf
from vip_hci.var import frame_center

from .types import ADICube


def gaussian_psf(size, fwhm):
    """A normalised Gaussian PSF of odd size."""
    size = int(size) | 1
    sigma = fwhm / 2.3548
    y, x = np.mgrid[:size, :size] - (size - 1) / 2
    psf = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return (psf / psf.sum()).astype(np.float32)


def make_synthetic_cube(n_frames=60, size=96, n_bands=2, fwhm=4.0, pixel_scale=12.25, total_rotation=40.0,
                        companions=(), noise=1.0, evolve=0.02, n_blobs=400, halo=3.0, star_counts=1e5,
                        speckle_level=1.0, modulation=0.0, mod_cycles=1.0, seed=0, name="synthetic"):
    """Build a synthetic ADI cube.

    Parameters
    ----------
    n_frames, size, n_bands : int
        Frames, side of the square frames and number of spectral channels.
    fwhm : float
        FWHM of the PSF in pixels.
    pixel_scale : float
        Plate scale in mas per pixel.
    total_rotation : float
        Range of the parallactic angles in degrees, spanned linearly.
    companions : sequence of (sep_mas, pa_deg, contrast)
        Point sources injected in every band, in units of the star flux.
    noise : float
        Photon-noise scale relative to the speckle level.
    evolve : float
        Fraction of the speckle amplitudes that changes from one frame to the next.
    n_blobs, halo : int, float
        Number of speckles and power-law index of the halo.
    star_counts : float
        Flux of the star in a 1-FWHM aperture, in detector counts; it sets the photon noise.
    speckle_level : float
        Scale of the speckle amplitudes and of the halo relative to the star (1 gives speckles of 1e-4 to 3e-3
        of the star near the coronagraph, as behind a modest coronagraph; smaller values stand for a better one).
    modulation, mod_cycles : float
        Structured evolution on top of the random one: a low-order pattern that multiplies every speckle by
        ``1 + modulation * cos(azimuth - phase(t))`` with the phase turning ``mod_cycles`` times over the
        sequence (an aberration that drifts, the same for all the speckles). Zero by default.
    seed : int

    Returns
    -------
    ADICube whose meta["truth"] lists the injected companions.
    """
    rng = np.random.default_rng(seed)
    cy, cx = frame_center(np.zeros((size, size)))
    y, x = np.mgrid[:size, :size]
    r = np.hypot(y - cy, x - cx) + 1e-3
    angles = np.linspace(-total_rotation / 2, total_rotation / 2, n_frames)
    # raw PSF scaled so that its 1-FWHM aperture holds `star_counts` detector counts, then VIP's normalisation
    psf = gaussian_psf(4 * int(fwhm) + 3, fwhm)
    psfn, flux, fwhm_meas = normalize_psf(psf, fwhm=fwhm, size=None, force_odd=True, full_output=True, verbose=False)
    star_flux = float(star_counts)

    # speckle positions and amplitudes, denser near the star, in units of the star flux
    rho = rng.uniform(1.5 * fwhm, size / 2, n_blobs) ** 0.8 * (size / 2) ** 0.2
    phi = rng.uniform(0, 2 * np.pi, n_blobs)
    by, bx = cy + rho * np.sin(phi), cx + rho * np.cos(phi)
    amp0 = 10 ** rng.uniform(-4.0, -2.5, n_blobs) * (rho / fwhm) ** (-1.0) * float(speckle_level)

    cube = np.zeros((n_bands, n_frames, size, size), np.float32)
    for c in range(n_bands):
        scale = 1 + 0.06 * c                                   # wavelength ratio between the bands
        halo_map = 3e-3 * float(speckle_level) * (r / fwhm) ** (-halo)
        amp = amp0.copy()
        for t in range(n_frames):
            # lognormal factor of mean 1, so that the amplitudes fluctuate about amp0 instead of drifting up
            amp = (1 - evolve) * amp + evolve * amp0 * rng.lognormal(-0.125, 0.5, n_blobs)
            phase = 2 * np.pi * mod_cycles * t / max(n_frames - 1, 1)
            amp_t = amp * (1 + modulation * np.cos(phi - phase))
            field = np.zeros((size, size), np.float32)
            np.add.at(field, (np.clip(np.round(cy + (by - cy) * scale).astype(int), 0, size - 1),
                              np.clip(np.round(cx + (bx - cx) * scale).astype(int), 0, size - 1)), amp_t)
            field = gaussian_filter(field, fwhm / 2.3548) * (2 * np.pi * (fwhm / 2.3548) ** 2)
            frame = (field + halo_map) * star_flux
            frame += rng.normal(0, 1, (size, size)) * np.sqrt(np.maximum(frame, 0) + 1) * noise
            cube[c, t] = frame
    # zero outside the field and inside the coronagraph, as in a real reduction
    cube[:, :, r < 1.0 * fwhm] = 0
    cube[:, :, r > size / 2] = 0

    truth = []
    for sep_mas, pa_deg, contrast in companions:
        sep_px = sep_mas / pixel_scale
        for c in range(n_bands):
            for t in range(n_frames):
                theta = np.deg2rad(pa_deg - angles[t])
                cube[c, t] = frame_inject_companion(cube[c, t], psfn, cy + sep_px * np.sin(theta),
                                                    cx + sep_px * np.cos(theta), contrast * star_flux,
                                                    imlib="vip-fft", interpolation="lanczos4")
        truth.append({"sep_mas": float(sep_mas), "pa_deg": float(pa_deg), "contrast": float(contrast)})

    return ADICube(cube=cube, angles=angles, psf=np.repeat(psfn[None], n_bands, 0), fwhm=float(fwhm_meas),
                   pixel_scale=pixel_scale, star_flux=np.full(n_bands, star_flux), bands=tuple(f"band{c}" for c in range(n_bands)),
                   name=name, meta={"truth": truth, "seed": seed})
