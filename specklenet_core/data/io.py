#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    From the FITS products of a reduction to one ADICube. The reader takes the three files every
    ADI reduction produces (science cube, parallactic angles, off-axis PSF), normalises the PSF with
    VIP so that its 1-FWHM aperture holds unit flux, measures the FWHM without rounding it, and keeps
    the flux of the raw PSF as the unit of contrast. Header keywords are read tolerantly: a missing
    keyword is simply absent from meta, never an error. The only file-name convention of a public
    data centre lives in sphere_dc_paths, an optional adapter whose reduction tag is an argument.
"""

import json
from pathlib import Path

import numpy as np
from vip_hci.fits import open_fits
from vip_hci.fm import normalize_psf

from ..types import ADICube

# Header keywords recorded in meta["header"] when present. The friendly name on the left is what
# the rest of the package may read; the right-hand side is tried in order (FITS standard first).
HEADER_KEYS = {
    "object": ("OBJECT",),
    "ra": ("RA",),
    "dec": ("DEC",),
    "date_obs": ("DATE-OBS", "DATE"),
    "obs_start": ("OBS_STA",),
    "obs_end": ("OBS_END",),
    "exptime": ("EXPTIME",),
    "dit": ("HIERARCH ESO DET SEQ1 DIT", "ESO DET SEQ1 DIT"),
    "ndit": ("HIERARCH ESO DET NDIT", "ESO DET NDIT"),
    "seeing_start": ("HIERARCH ESO TEL AMBI FWHM START", "ESO TEL AMBI FWHM START"),
    "seeing_mean": ("HIERARCH ESO TEL AMBI FWHM MEAN", "ESO TEL AMBI FWHM MEAN", "SEEI_AVG"),
    "seeing_end": ("HIERARCH ESO TEL AMBI FWHM END", "ESO TEL AMBI FWHM END"),
    "tau0_mean": ("HIERARCH ESO TEL TAU0 MEAN", "ESO TEL TAU0 MEAN"),
    "tau0": ("HIERARCH ESO TEL AMBI TAU0", "ESO TEL AMBI TAU0"),
    "strehl_mean": ("SR_AVG",),
    "airmass_start": ("HIERARCH ESO TEL AIRM START", "ESO TEL AIRM START"),
    "airmass_end": ("HIERARCH ESO TEL AIRM END", "ESO TEL AIRM END"),
    "windspeed": ("HIERARCH ESO TEL AMBI WINDSP", "ESO TEL AMBI WINDSP"),
    "temperature": ("HIERARCH ESO TEL AMBI TEMP", "ESO TEL AMBI TEMP"),
    "humidity": ("HIERARCH ESO TEL AMBI RHUM", "ESO TEL AMBI RHUM"),
    "parang_start": ("HIERARCH ESO TEL PARANG START", "ESO TEL PARANG START"),
    "parang_end": ("HIERARCH ESO TEL PARANG END", "ESO TEL PARANG END"),
}


def cube_name(path):
    """Identifier of a sequence from its path: the folder name for a folder, the file stem otherwise."""
    path = Path(path)
    return path.name if path.is_dir() else path.stem


def find_cubes(root, pattern):
    """Paths under ``root`` whose name matches the glob ``pattern``, sorted, hidden entries skipped.

    The pattern decides what a "cube" is for the caller: a folder pattern returns folders (to be read
    with an adapter such as :func:`sphere_dc_paths`), a file pattern returns FITS files.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    hits = [p for p in root.rglob(pattern) if not any(part.startswith(".") for part in p.relative_to(root).parts)]
    return sorted(set(hits))


def sphere_dc_paths(folder, tag=None):
    """The (cube, angles, psf) files of a SPHERE Data Centre IRDIS reduction folder.

    Parameters
    ----------
    folder : path
        Folder holding the three products of one reduction.
    tag : str, optional
        Reduction tag of the file names (the ``<tag>`` of ``ird_convert_recenter_<tag>-IRD_SCIENCE_...``).
        With ``None`` the files are found by their product type alone, whatever the tag, and the
        folder must then hold exactly one file of each type.

    Returns
    -------
    (Path, Path, Path)
        The science cube, the parallactic angles and the off-axis PSF.
    """
    folder = Path(folder)
    products = {
        "cube": ("IRD_SCIENCE_REDUCED_MASTER_CUBE", "center_im"),
        "angles": ("IRD_SCIENCE_PARA_ROTATION_CUBE", "rotnth"),
        "psf": ("IRD_SCIENCE_PSF_MASTER_CUBE", "median_unsat"),
    }
    out = []
    for key, (product, suffix) in products.items():
        if tag is not None:
            path = folder / f"ird_convert_recenter_{tag}-{product}-{suffix}.fits"
            if not path.exists():
                raise FileNotFoundError(f"{key} product not found: {path}")
            out.append(path)
            continue
        hits = sorted(folder.glob(f"*{product}*.fits"))
        if len(hits) != 1:
            raise FileNotFoundError(f"expected one {product} file in {folder}, found {len(hits)}")
        out.append(hits[0])
    return tuple(out)


def _header_features(header):
    """The subset of HEADER_KEYS present in ``header``, with JSON-able values."""
    out = {}
    if header is None:
        return out
    for name, keys in HEADER_KEYS.items():
        for key in keys:
            value = header.get(key)
            if value is not None:
                out[name] = value.item() if isinstance(value, np.generic) else value
                break
    return out


def _select_bands(cube, bands):
    """Channel indices and names requested by ``bands`` for a cube with ``cube.shape[0]`` channels."""
    n = cube.shape[0]
    if bands is None:
        return list(range(n)), [f"band{c}" for c in range(n)]
    if isinstance(bands, dict):
        idx = [int(k) for k in bands]
        names = [str(bands[k]) for k in bands]
    else:
        names = [str(b) for b in bands]
        idx = list(range(len(names)))
    if len(idx) == 0 or max(idx) >= n or len(idx) != len(set(idx)):
        raise ValueError(f"bands {bands!r} do not fit a cube with {n} channels")
    return idx, names


def _psf_per_band(psf, n_channels, band_idx):
    """One raw PSF stack ``(n_exp, h, w)`` per selected band from the stored PSF array.

    Stored layouts: ``(h, w)``, ``(n_exp, h, w)``, ``(C, h, w)``, ``(C, n_exp, h, w)``. A 3-D array
    is taken as one PSF per channel when its first axis has the channel count of the cube and the
    cube has more than one channel, otherwise as several exposures of a single band.
    """
    psf = np.asarray(psf, dtype=np.float32)
    if psf.ndim == 2:
        per_channel = [psf[None]] * n_channels
    elif psf.ndim == 3:
        if n_channels > 1 and psf.shape[0] == n_channels:
            per_channel = [psf[c][None] for c in range(n_channels)]
        else:
            per_channel = [psf] * n_channels
    elif psf.ndim == 4:
        if psf.shape[0] != n_channels:
            raise ValueError(f"PSF has {psf.shape[0]} channels, cube has {n_channels}")
        per_channel = [psf[c] for c in range(n_channels)]
    else:
        raise ValueError(f"unsupported PSF shape {psf.shape}")
    return [per_channel[c] for c in band_idx]


def _combine_exposures(stack, psf_size, psf_frame):
    """Combine the off-axis exposures of one band and report their aperture fluxes.

    Several exposures are usually taken (before and after the sequence) with different Strehl, and
    the exposure sets both the star flux and the companion template, so the choice is explicit:
    ``"mean"`` averages them, ``"best"`` keeps the brightest, an int keeps that exposure.
    """
    stack = np.asarray(stack, dtype=np.float32)
    fluxes = []
    for k in range(stack.shape[0]):
        _, flux, _ = normalize_psf(stack[k], fwhm="fit", size=psf_size, force_odd=True, full_output=True,
                                   verbose=False)
        fluxes.append(float(np.atleast_1d(flux)[0]))
    if stack.shape[0] == 1:
        chosen = stack[0]
    elif psf_frame == "mean":
        chosen = stack.mean(axis=0)
    elif psf_frame == "best":
        chosen = stack[int(np.argmax(fluxes))]
    else:
        chosen = stack[int(psf_frame)]
    mean_flux = float(np.mean(fluxes))
    rel_err = float(0.5 * (max(fluxes) - min(fluxes)) / mean_flux) if mean_flux > 0 else None
    return chosen, {"n_exposures": int(stack.shape[0]), "flux_per_exposure": fluxes, "flux_rel_err": rel_err}


def read_cube(cube_path, angles_path, psf_path, bands=None, pixel_scale=12.25, psf_size=19, psf_frame="mean",
              reverse_angles=False, name=None):
    """Read a reduced ADI sequence from its FITS products.

    Parameters
    ----------
    cube_path, angles_path, psf_path : path
        Science cube ``(T, H, W)`` or ``(C, T, H, W)``, parallactic angles ``(T,)`` and off-axis PSF
        (see :func:`_psf_per_band` for the accepted layouts).
    bands : None, sequence of str or dict, optional
        ``None`` keeps every channel as ``band<i>``; a sequence of names labels the channels in
        order (and selects the first ``len(bands)`` of them); a dict ``{channel index: name}`` selects
        and names arbitrary channels.
    pixel_scale : float
        Plate scale in mas per pixel.
    psf_size : int
        Side of the normalised PSF, forced odd.
    psf_frame : {"mean", "best"} or int
        How several off-axis exposures are combined.
    reverse_angles : bool
        Negate the stored angles when the reduction uses the opposite sign convention to VIP.
    name : str, optional
        Identifier of the sequence; the stem of ``cube_path`` by default.

    Returns
    -------
    ADICube
        With ``meta["header"]`` (the keywords of HEADER_KEYS that exist), ``meta["psf"]`` (exposure
        report per band), ``meta["fwhm_per_band"]`` and ``meta["source"]`` (the three file paths).
    """
    cube_path, angles_path, psf_path = Path(cube_path), Path(angles_path), Path(psf_path)
    cube, header = open_fits(str(cube_path), header=True, verbose=False)
    cube = np.asarray(cube, dtype=np.float32)
    if cube.ndim == 3:
        cube = cube[None]
    if cube.ndim != 4:
        raise ValueError(f"cube has shape {cube.shape}, expected (T, H, W) or (C, T, H, W)")
    n_channels = cube.shape[0]
    band_idx, band_names = _select_bands(cube, bands)
    cube = cube[band_idx]

    angles = np.asarray(open_fits(str(angles_path), verbose=False), dtype=np.float64).ravel()
    if angles.shape[0] != cube.shape[1]:
        raise ValueError(f"{angles.shape[0]} angles for a cube with {cube.shape[1]} frames")
    if reverse_angles:
        angles = -angles

    psf_raw = open_fits(str(psf_path), verbose=False)
    psfs, star_flux, fwhms, reports = [], [], [], {}
    for band, stack in zip(band_names, _psf_per_band(psf_raw, n_channels, band_idx)):
        chosen, report = _combine_exposures(stack, psf_size, psf_frame)
        psfn, flux, fwhm = normalize_psf(chosen, fwhm="fit", size=psf_size, force_odd=True, full_output=True,
                                         verbose=False)
        psfs.append(np.asarray(psfn, dtype=np.float32))
        star_flux.append(float(np.atleast_1d(flux)[0]))
        fwhms.append(float(np.atleast_1d(fwhm)[0]))
        reports[band] = {**report, "frame": psf_frame if isinstance(psf_frame, str) else int(psf_frame)}

    meta = {
        "header": _header_features(header),
        "psf": reports,
        "fwhm_per_band": dict(zip(band_names, fwhms)),
        "reverse_angles": bool(reverse_angles),
        "source": {"cube": str(cube_path), "angles": str(angles_path), "psf": str(psf_path)},
    }
    # one FWHM for all bands: the mean of the fits, never rounded (the bands of a dual-band filter
    # differ by a few percent, less than the scatter of the fit between exposures)
    return ADICube(cube=cube, angles=angles, psf=np.stack(psfs), fwhm=float(np.mean(fwhms)), pixel_scale=pixel_scale,
                   star_flux=np.array(star_flux), bands=tuple(band_names),
                   name=name if name is not None else cube_name(cube_path), meta=meta)


def write_npz(adi, path):
    """Save an ADICube to one ``.npz`` file (arrays plus the meta as JSON), the portable intermediate
    form between the reader and the dataset builder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = adi.to_dict()
    np.savez(path, **{k: np.asarray(v) for k, v in d.items()})
    return path


def read_npz(path):
    """Load an ADICube written by :func:`write_npz`."""
    with np.load(Path(path), allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    d["meta"] = json.loads(str(d["meta"]))
    return ADICube.from_dict(d)
