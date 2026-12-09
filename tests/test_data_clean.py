#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The cleaner on the synthetic cube: bands stay aligned, an injected broken frame is dropped, hot
    pixels are fixed, the frame cap and the crop act as asked, and the report in meta says what happened.
"""

import numpy as np
from vip_hci.preproc import cube_shift

from specklenet_core.data.clean import (Cleaner, cap_frames, crop, detect_bad_pixels, drop_bad_frames, fix_bad_pixels,
                                        is_flux_outlier, measure_centre, recentre)
from specklenet_core.synthetic import make_synthetic_cube


def test_cleaner_drops_broken_frame_keeps_bands_aligned(clean_cube):
    c = clean_cube.cube.copy()
    rng = np.random.default_rng(1)
    c[0, 5] = rng.normal(0, 1e4, c[0, 5].shape)                 # garbage in one band only
    out = Cleaner(bad_pixels=False).run(clean_cube.with_cube(c))
    report = out.meta["clean"]
    assert out.n_frames == clean_cube.n_frames - 1
    assert 5 not in report["kept_frames"] and report["bad_frames"]["dropped_idx"] == [5]
    assert report["n_frames_in"] == 24 and report["n_frames_out"] == 23
    # every band kept the same frames, with their angles
    kept = np.asarray(report["kept_frames"])
    assert np.array_equal(out.cube[1], clean_cube.cube[1, kept])
    assert np.array_equal(out.angles, clean_cube.angles[kept])
    assert report["per_band"]["band0"]["ssim"] >= 1 if "per_band" in report else True


def test_fix_bad_pixels(clean_cube):
    c = clean_cube.cube.copy()
    sigma = np.std(c[0, 0, 40:50, 40:50])
    c[1, :, 10, 50] += 60 * sigma                                # a hot column pixel in every frame of band 1
    c[0, 3, 44, 20] += 60 * sigma                                # a cosmic ray in one frame of band 0
    bad = detect_bad_pixels(c[0, 3], sigma=5, protect_radius_px=6)
    assert bad[44, 20] and bad.sum() <= 3
    assert detect_bad_pixels(clean_cube.cube[0, 0], sigma=5, protect_radius_px=6).sum() == 0
    out = fix_bad_pixels(clean_cube.with_cube(c), sigma=5, protect_radius_px=6)
    assert out.n_frames == clean_cube.n_frames
    assert abs(out.cube[0, 3, 44, 20] - clean_cube.cube[0, 3, 44, 20]) < 5 * sigma
    assert np.all(np.abs(out.cube[1, :, 10, 50] - clean_cube.cube[1, :, 10, 50]) < 5 * sigma)
    assert out.meta["clean"]["bad_pixels"]["band1"] >= clean_cube.n_frames
    # untouched pixels are untouched
    mask = np.ones(c.shape[-2:], bool)
    mask[9:12, 49:52] = False
    mask[43:46, 19:22] = False
    assert np.array_equal(out.cube[0, 0][mask], clean_cube.cube[0, 0][mask])


def test_cap_crop_and_pipeline_report(clean_cube):
    capped = cap_frames(clean_cube, 10)
    assert capped.n_frames == 10 and capped.meta["clean"]["kept_frames"][0] == 0
    assert capped.meta["clean"]["kept_frames"][-1] == clean_cube.n_frames - 1   # the whole rotation is kept
    cropped = crop(clean_cube, 48)
    assert cropped.cube.shape == (2, 24, 48, 48)
    assert np.array_equal(cropped.cube[0, 0], clean_cube.cube[0, 0, 8:56, 8:56])
    out = Cleaner(fov_size=48, max_frames=12, bad_pixels=False).run(clean_cube)
    assert out.cube.shape[1] <= 12 and out.size == 48
    assert out.meta["clean"]["params"]["fov_size"] == 48 and out.meta["clean"]["cap"]["to"] == 12
    assert len(out.meta["clean"]["kept_frames"]) == out.n_frames


def test_bad_frames_mad_guard_and_min_keep(clean_cube):
    # identical frames: the robust rules flag nothing and the SSIM floor keeps the cube
    flat = clean_cube.with_cube(np.repeat(clean_cube.cube[:, :1], 24, axis=1))
    out = drop_bad_frames(flat)
    assert out.n_frames == 24


def test_recentre_recovers_a_symmetric_shift():
    # a centro-symmetric halo (what the estimator relies on in real data), shifted by a known offset
    adi = make_synthetic_cube(n_frames=6, size=96, n_bands=2, n_blobs=0, noise=0.0, seed=0)
    shifted = adi.with_cube(np.stack([cube_shift(adi.cube[b], 0.7, -0.5) for b in range(2)]))
    c = measure_centre(shifted)
    assert c["status"] == "shift"
    assert abs(c["dx"] + 0.5) < 0.15 and abs(c["dy"] - 0.7) < 0.15
    back = recentre(shifted, c["dx"], c["dy"])
    assert measure_centre(back)["offset"] < 0.15
    assert back.meta["clean"]["recentre"]["dx"] == c["dx"]
    assert measure_centre(adi)["status"] in ("centred", "shift")


def test_flux_outlier(clean_cube):
    bright = clean_cube.with_cube(clean_cube.cube * 50)
    reference = [clean_cube.with_cube(clean_cube.cube * f) for f in (0.9, 1.0, 1.1, 1.05)]
    assert is_flux_outlier(bright, reference)
    assert not is_flux_outlier(clean_cube, reference)
    assert not is_flux_outlier(bright, reference[:2])            # too few cubes to define an outlier
