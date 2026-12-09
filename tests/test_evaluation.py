#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The evaluation stage on synthetic cubes: an injected companion lands where companion_position says
    and median ADI recovers most of its aperture flux; the contrast curve of median ADI on a clean cube
    has one row per separation with finite contrasts, throughputs in (0, 1.5] and the companion reached;
    the paired difference of a curve with itself is zero; annular PCA runs on the 24-frame fixture and
    detects its companion; the azimuth and ring helpers follow their definitions. Separations beyond
    380 mas do not fit in the 64-px fixture (12.25 mas/px), so the 400-500 mas checks use a 96-px cube.
"""

import numpy as np
import pytest

from specklenet_core.evaluation import (
    FPF_5SIGMA,
    aperture_flux,
    azimuths,
    companion_position,
    contrast_curve,
    inject,
    median_adi,
    n_ring_apertures,
    paired_dmag,
    pca_annular_baseline,
    pca_full_baseline,
    ring_apertures,
    ring_noise,
    student_threshold,
)
from specklenet_core.inference import snr_map, working_annulus
from specklenet_core.synthetic import make_synthetic_cube

R_IN, R_OUT = 6, 31


@pytest.fixture(scope="module")
def wide_cube():
    """A clean 96-px single-band cube: 400 and 500 mas fit inside its field (588 mas)."""
    return make_synthetic_cube(n_frames=24, size=96, n_bands=1, seed=1)


def median_opencv(adi):
    return median_adi(adi, imlib="opencv")


def at(img, yx):
    return float(img[int(round(yx[0])), int(round(yx[1]))])


# -- injection and photometry ---------------------------------------------------------------------------------

def test_companion_position_convention(clean_cube):
    cy, cx = clean_cube.center
    r = 300 / clean_cube.pixel_scale
    assert np.allclose(companion_position(clean_cube, 300, 0), (cy, cx + r))
    assert np.allclose(companion_position(clean_cube, 300, 90), (cy + r, cx))


def test_inject_matches_synthetic_companion(clean_cube, cube):
    inj = inject(clean_cube, 300, 40, 5e-4)
    assert inj.cube.shape == cube.cube.shape and inj.meta["injected"][0]["sep_mas"] == 300
    assert "injected" not in clean_cube.meta  # the input is untouched
    # the fixture with a companion was built by the same injection: the difference is only the noise draw
    assert np.allclose(inj.cube, cube.cube, atol=1e-3 * cube.star_flux[0])
    two = inject(inj, 200, 200, 1e-3, bands=["band1"], imlib="opencv")
    assert len(two.meta["injected"]) == 2 and two.meta["injected"][1]["bands"] == ["band1"]
    assert np.allclose(two.cube[0], inj.cube[0]) and not np.allclose(two.cube[1], inj.cube[1])


def test_inject_then_median_adi_recovers_flux(wide_cube):
    sep, pa, con = 400, 120, 1e-3
    inj = inject(wide_cube, sep, pa, con, imlib="opencv")
    final_inj, final_clean = median_opencv(inj), median_opencv(wide_cube)
    assert final_inj.shape == (1, 96, 96)
    y, x = companion_position(wide_cube, sep, pa)
    diff = final_inj[0] - final_clean[0]
    peak = np.unravel_index(np.argmax(diff), diff.shape)
    assert np.hypot(peak[0] - y, peak[1] - x) < wide_cube.fwhm
    recovered = aperture_flux(final_inj[0], y, x, wide_cube.fwhm) - aperture_flux(final_clean[0], y, x, wide_cube.fwhm)
    assert 0.3 < recovered / (con * wide_cube.star_flux[0]) < 1.2


def test_aperture_flux_of_psf_is_one(clean_cube):
    psf = clean_cube.psf[0]
    cy, cx = (psf.shape[0] - 1) / 2, (psf.shape[1] - 1) / 2
    assert abs(aperture_flux(psf, cy, cx, clean_cube.fwhm) - 1.0) < 0.02  # normalised to unit flux in 1 FWHM
    arr = aperture_flux(psf, [cy, cy], [cx, cx + 5], clean_cube.fwhm)
    assert arr.shape == (2,) and arr[0] > arr[1]


# -- ring helpers -----------------------------------------------------------------------------------------------

def test_azimuths_and_ring_apertures():
    az = azimuths(4, 0, golden=False)
    assert np.allclose(az, [0, 90, 180, 270])
    assert np.allclose(np.sort(azimuths(4, 1) - azimuths(4, 0)) % 360, 137.50776405 % 360)
    assert np.allclose(azimuths(3, 0, start=10.0, golden=False), [10, 130, 250])
    assert n_ring_apertures(24.49, 4.0) == 38
    pos = ring_apertures((32, 32), 20.0, 4.0, theta0_deg=90.0)
    assert len(pos) == n_ring_apertures(20.0, 4.0) and np.allclose(pos[0], (52.0, 32.0))
    frame = np.random.default_rng(0).normal(size=(64, 64))
    std, mean, n = ring_noise(frame, (32, 32), 20.0, 4.0, 90.0)
    assert n == len(pos) - 1 and std > 0 and np.isfinite(mean)
    assert abs(student_threshold(1e6, FPF_5SIGMA) - 5.0) < 1e-3  # Gaussian limit
    assert student_threshold(10) > student_threshold(100) > 5.0


# -- contrast curve -----------------------------------------------------------------------------------------------

def test_contrast_curve_median_adi(wide_cube):
    seps = [300, 400, 500]
    curve = contrast_curve(median_opencv, wide_cube, seps, 1e-3, n_positions=4, imlib="opencv")
    assert list(curve["sep_mas"]) == seps and len(curve) == 3
    for col in ("tau", "tau_std", "noise", "t_threshold", "contrast_5sigma_equivalent", "dmag"):
        assert np.isfinite(curve[col]).all(), col
    assert ((curve["tau"] > 0) & (curve["tau"] <= 1.5)).all()
    assert curve["reached"].all()
    assert (curve["n_noise"] == curve["n_apertures"] - 1).all() and (curve["n_positions"] == 4).all()
    # the definition, recomputed from the columns
    n = curve["n_noise"].to_numpy(float)
    expected = curve["t_threshold"] * curve["noise"] * np.sqrt(1 + 1 / n) / (curve["tau"] * wide_cube.star_flux[0])
    assert np.allclose(curve["contrast_5sigma_equivalent"], expected)
    assert np.allclose(curve["dmag"], -2.5 * np.log10(curve["contrast_5sigma_equivalent"]))
    assert (np.diff(curve["contrast_5sigma_equivalent"]) < 0).all()  # deeper further out
    # a clean image given in advance and one contrast per separation give the same curve
    again = contrast_curve(median_opencv, wide_cube, seps, [1e-3] * 3, n_positions=4, imlib="opencv",
                           clean_final=median_opencv(wide_cube))
    assert np.allclose(again["contrast_5sigma_equivalent"], curve["contrast_5sigma_equivalent"])
    with pytest.raises(ValueError):
        contrast_curve(median_opencv, wide_cube, seps, [1e-3, 1e-3], n_positions=2, imlib="opencv")


def test_contrast_curve_not_reached_flag(wide_cube):
    # median ADI is linear, so a faint companion keeps its throughput; a reduction that swallows the
    # companion (the clean image whatever the input) is the case the flag is for
    clean = median_opencv(wide_cube)
    curve = contrast_curve(lambda a: clean, wide_cube, [400], 1e-3, n_positions=3, imlib="opencv")
    assert not bool(curve["reached"].iloc[0])
    assert curve["tau"].iloc[0] == 0 and not np.isfinite(curve["contrast_5sigma_equivalent"].iloc[0])
    assert np.isfinite(curve["noise"].iloc[0]) and np.isfinite(curve["t_threshold"].iloc[0])


def test_paired_dmag_of_itself_is_zero(wide_cube):
    curve = contrast_curve(median_opencv, wide_cube, [300, 400], 1e-3, n_positions=3, imlib="opencv")
    d = paired_dmag(curve, curve)
    assert list(d.columns) == ["sep_mas", "contrast_a", "contrast_b", "dmag", "reached"]
    assert np.allclose(d["dmag"], 0.0) and d["reached"].all()
    deeper = curve.copy()
    deeper["contrast_5sigma_equivalent"] *= 10 ** (-1 / 2.5)  # one magnitude deeper
    assert np.allclose(paired_dmag(deeper, curve)["dmag"], 1.0)
    assert len(paired_dmag(curve, curve.iloc[:1])) == 1  # common separations only


# -- baselines -------------------------------------------------------------------------------------------------------

def test_pca_annular_baseline_detects_companion(cube):
    final, params = pca_annular_baseline(cube, ncomp=3, imlib="opencv", return_params=True)
    assert final.shape == (2, 64, 64) and np.isfinite(final).all()
    assert params["delta_rot"] == (0.1, 1)
    snr = snr_map(final, cube.fwhm, R_IN, R_OUT)
    pos = companion_position(cube, 300, 40)
    assert at(snr[0], pos) > 3 and at(snr[1], pos) > 3
    constant = pca_annular_baseline(cube, ncomp=3, delta_rot=0.1, imlib="opencv")
    assert constant.shape == final.shape and not np.allclose(constant, final)


def test_pca_full_and_median_baselines(cube):
    full = pca_full_baseline(cube, ncomp=3, imlib="opencv")
    med = median_adi(cube, imlib="opencv", r_in_px=R_IN, r_out_px=R_OUT)
    assert full.shape == med.shape == (2, 64, 64) and np.isfinite(full).all() and np.isfinite(med).all()
    # the annulus is cut before the derotation; the interpolation spreads a little of its edge outside
    inside, outside = working_annulus(med.shape, R_IN, R_OUT), ~working_annulus(med.shape, R_IN - 3, R_OUT + 3)
    assert np.abs(med[:, outside]).max() < 1e-2 * np.abs(med[:, inside]).max()
    pos = companion_position(cube, 300, 40)
    assert at(snr_map(med, cube.fwhm, R_IN, R_OUT)[0], pos) > 3
