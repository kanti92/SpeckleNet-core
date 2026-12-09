#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The reader: a synthetic cube written to FITS files with astropy comes back with the right shapes,
    the sign of the angles follows reverse_angles, the PSF is normalised to unit aperture flux and the
    star flux is the aperture flux of the raw PSF.
"""

import numpy as np
import pytest
from astropy.io import fits
from vip_hci.metrics import aperture_flux
from vip_hci.var import frame_center

from specklenet_core.data.io import cube_name, find_cubes, read_cube, read_npz, sphere_dc_paths, write_npz
from specklenet_core.synthetic import gaussian_psf


def _write(tmp_path, cube, n_exposures=1, star_counts=1e5, fwhm=4.0, header=None):
    """FITS files of ``cube``: the cube (C, T, H, W), the angles and a raw PSF of ``n_exposures``
    exposures per band whose 1-FWHM aperture holds ``star_counts`` counts in the first exposure."""
    psf = gaussian_psf(19, fwhm)
    cy, cx = frame_center(psf)
    raw = psf * (star_counts / aperture_flux(psf, [cy], [cx], fwhm)[0])
    exposures = np.stack([raw * (1 - 0.1 * k) for k in range(n_exposures)])        # fainter later exposures
    psf_arr = np.stack([exposures] * cube.n_bands)                                  # (C, n_exp, h, w)
    if n_exposures == 1:
        psf_arr = psf_arr[:, 0]
    paths = (tmp_path / "cube.fits", tmp_path / "angles.fits", tmp_path / "psf.fits")
    fits.writeto(paths[0], cube.cube, header=header, overwrite=True)
    fits.writeto(paths[1], cube.angles.astype(np.float32), overwrite=True)
    fits.writeto(paths[2], psf_arr.astype(np.float32), overwrite=True)
    return paths, star_counts


def test_round_trip_shapes_and_units(tmp_path, clean_cube):
    header = fits.Header()
    header["RA"] = 123.4
    header["HIERARCH ESO TEL AMBI FWHM START"] = 0.8
    paths, star_counts = _write(tmp_path, clean_cube, header=header)
    adi = read_cube(*paths, bands=("H2", "H3"), pixel_scale=12.25, psf_size=15, name="seq")
    assert adi.cube.shape == clean_cube.cube.shape and adi.cube.dtype == np.float32
    assert adi.bands == ("H2", "H3") and adi.name == "seq"
    assert np.allclose(adi.angles, clean_cube.angles, atol=1e-4)
    assert adi.psf.shape == (2, 15, 15)
    # unit flux in a 1-FWHM aperture, star flux equals the aperture flux of the raw PSF
    cy, cx = frame_center(adi.psf[0])
    assert np.isclose(aperture_flux(adi.psf[0], [cy], [cx], adi.fwhm)[0], 1.0, rtol=1e-3)
    assert np.allclose(adi.star_flux, star_counts, rtol=1e-2)
    assert abs(adi.fwhm - 4.0) < 0.2 and adi.fwhm != round(adi.fwhm)                # measured, not rounded
    # tolerant header: present keywords recorded, missing ones absent
    assert adi.meta["header"]["ra"] == 123.4 and adi.meta["header"]["seeing_start"] == 0.8
    assert "dec" not in adi.meta["header"]


def test_reverse_angles_and_band_selection(tmp_path, clean_cube):
    paths, _ = _write(tmp_path, clean_cube)
    adi = read_cube(*paths, reverse_angles=True)
    assert np.allclose(adi.angles, -clean_cube.angles, atol=1e-4)
    assert adi.bands == ("band0", "band1") and adi.name == "cube"
    one = read_cube(*paths, bands={1: "H3"})
    assert one.n_bands == 1 and one.bands == ("H3",)
    assert np.array_equal(one.cube[0], clean_cube.cube[1])


def test_psf_exposures(tmp_path, clean_cube):
    paths, star_counts = _write(tmp_path, clean_cube, n_exposures=2)
    mean = read_cube(*paths, psf_frame="mean")
    best = read_cube(*paths, psf_frame="best")
    second = read_cube(*paths, psf_frame=1)
    report = mean.meta["psf"]["band0"]
    assert report["n_exposures"] == 2 and len(report["flux_per_exposure"]) == 2
    assert np.isclose(best.star_flux[0], star_counts, rtol=1e-2)
    assert np.isclose(second.star_flux[0], 0.9 * star_counts, rtol=1e-2)
    assert np.isclose(mean.star_flux[0], 0.95 * star_counts, rtol=1e-2)
    assert np.isclose(report["flux_rel_err"], 0.05 / 0.95, rtol=0.05)
    # one PSF per band and no exposure axis
    paths, _ = _write(tmp_path, clean_cube, n_exposures=1)
    adi = read_cube(*paths)
    assert adi.meta["psf"]["band1"]["n_exposures"] == 1


def test_angle_length_mismatch(tmp_path, clean_cube):
    paths, _ = _write(tmp_path, clean_cube)
    fits.writeto(paths[1], np.zeros(5, np.float32), overwrite=True)
    with pytest.raises(ValueError):
        read_cube(*paths)


def test_data_centre_adapter_and_discovery(tmp_path):
    folder = tmp_path / "root" / "seqA"
    folder.mkdir(parents=True)
    tag = "v1"
    names = [f"ird_convert_recenter_{tag}-IRD_SCIENCE_REDUCED_MASTER_CUBE-center_im.fits",
             f"ird_convert_recenter_{tag}-IRD_SCIENCE_PARA_ROTATION_CUBE-rotnth.fits",
             f"ird_convert_recenter_{tag}-IRD_SCIENCE_PSF_MASTER_CUBE-median_unsat.fits"]
    for n in names:
        (folder / n).write_bytes(b"")
    (tmp_path / "root" / ".hidden_seq").mkdir()
    assert [p.name for p in sphere_dc_paths(folder, tag)] == names
    assert [p.name for p in sphere_dc_paths(folder)] == names                      # tag found by product type
    with pytest.raises(FileNotFoundError):
        sphere_dc_paths(folder, "v2")
    assert find_cubes(tmp_path / "root", "*IRD_SCIENCE_REDUCED_MASTER_CUBE*") == [folder / names[0]]
    assert find_cubes(tmp_path / "root", "seq*") == [folder]
    assert find_cubes(tmp_path / "nowhere", "*") == []
    assert cube_name(folder) == "seqA" and cube_name(folder / names[0]).startswith("ird_convert")


def test_npz_round_trip(tmp_path, cube):
    path = write_npz(cube, tmp_path / "c.npz")
    back = read_npz(path)
    assert np.array_equal(back.cube, cube.cube) and np.array_equal(back.angles, cube.angles)
    assert back.bands == cube.bands and back.name == cube.name and back.meta == cube.meta
    assert np.isclose(back.fwhm, cube.fwhm)
