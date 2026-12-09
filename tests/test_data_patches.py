#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Patch extraction: the centres lie in the annulus, the patches are cut from the right place and stay
    inside the frame, the centre-disc mask has the right radius, the sequences follow one position in time.
"""

import numpy as np
import pytest
from vip_hci.var import frame_center, mask_circle

from specklenet_core.data.patches import centre_disc_mask, extract_patches, patch_sequences


def test_extract_patches(cube):
    rng = np.random.default_rng(0)
    p, centres, frame_idx = extract_patches(cube, size=16, n_per_frame=8, r_in_fwhm=1.5, rng=rng)
    assert p.shape == (cube.n_frames * 8, 2, 16, 16) and p.dtype == np.float32
    assert centres.shape == (p.shape[0], 2) and frame_idx.shape == (p.shape[0],)
    cy, cx = cube.center
    r = np.hypot(centres[:, 0] - cy, centres[:, 1] - cx)
    assert r.min() >= 1.5 * cube.fwhm - 0.75 and r.max() <= cube.size / 2 - 8 - 1 + 0.75
    assert set(frame_idx) == set(range(cube.n_frames))
    k = 17
    y, x = centres[k]
    assert np.array_equal(p[k], cube.cube[:, frame_idx[k], y - 8: y + 8, x - 8: x + 8])
    # the same generator state gives the same patches, another one different centres
    p2, c2, _ = extract_patches(cube, size=16, n_per_frame=8, rng=np.random.default_rng(0))
    assert np.array_equal(c2, centres) and np.array_equal(p2, p)
    assert not np.array_equal(extract_patches(cube, size=16, n_per_frame=8, rng=np.random.default_rng(1))[1], centres)
    with pytest.raises(ValueError):
        extract_patches(cube, size=16, n_per_frame=8)
    with pytest.raises(ValueError):
        extract_patches(cube, size=60, n_per_frame=8, rng=rng)


def test_centre_disc_mask():
    for size in (16, 17, 32):
        m = centre_disc_mask(size, 4)
        ref = mask_circle(np.ones((size, size)), radius=4, mode="in", fillwith=0) == 0
        assert m.shape == (size, size) and np.array_equal(m, ref)
        cy, cx = frame_center(m)
        assert m[int(cy), int(cx)] and not m[0, 0]
    assert centre_disc_mask(32, 4).sum() == 45
    assert not centre_disc_mask(16, 0).any()


def test_patch_sequences(cube):
    s, centres, start = patch_sequences(cube, size=16, window=8, n_per_window=3, stride=4, rng=np.random.default_rng(0))
    n_windows = (cube.n_frames - 8) // 4 + 1
    assert s.shape == (n_windows * 3, 2, 8, 16, 16)
    assert list(start[:4]) == [0, 0, 0, 4]
    y, x = centres[4]
    assert np.array_equal(s[4], cube.cube[:, 4:12, y - 8: y + 8, x - 8: x + 8])
    # a cube shorter than the window is repeated cyclically
    short = cube.select_frames(np.arange(5))
    s2, _, start2 = patch_sequences(short, size=16, window=8, n_per_window=2, rng=np.random.default_rng(0))
    assert s2.shape == (2, 2, 8, 16, 16) and list(start2) == [0, 0]
    assert np.array_equal(s2[0][:, 5], s2[0][:, 0])
