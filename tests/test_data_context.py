#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The context channels and the reference frames: shapes, the rotation exclusion (frames that did not
    rotate enough are left out, so the companion of a frame never enters its own reference), the tags.
"""

import numpy as np

from specklenet_core.data.context import (annuli, context_channel_names, cube_context, direct_indices,
                                          exclusion_half_angle, n_context_channels, reference_frames, reference_indices)
from specklenet_core.data.normalize import Normalizer


def test_context_shapes_and_exclusion(cube):
    z = Normalizer().fit([cube]).transform(cube)
    ctx = cube_context(z, annulus_fwhm=1.0, min_rot_fwhm=1.0)
    C, T, H, W = z.cube.shape
    assert ctx.shape == (2 * C + 1, T, H, W) and ctx.dtype == np.float32
    assert context_channel_names(z.bands) == ["med_band0", "med_band1", "std_band0", "std_band1", "n_ref"]
    assert n_context_channels(C) == 5
    n_ref = ctx[-1]
    assert n_ref.min() >= 0 and n_ref.max() < 1
    # check one annulus by hand: the median of frame i over the frames that rotated by more than delta
    rings = annuli(H, z.fwhm, 1.0)
    r_mid, pix = rings[3]
    delta = exclusion_half_angle(r_mid, z.fwhm, 1.0)
    i = T // 2
    valid = np.abs(z.angles - z.angles[i]) > delta
    assert 0 < valid.sum() < T and not valid[i]
    expected = np.median(z.cube[0, valid].reshape(valid.sum(), -1)[:, pix], axis=0)
    assert np.allclose(ctx[0, i].ravel()[pix], expected, atol=1e-6)
    assert np.allclose(ctx[-1, i].ravel()[pix], valid.sum() / T)
    # the inner annulus needs more rotation than the outer one; where nothing qualifies all is zero
    r_in, pix_in = rings[0]
    assert exclusion_half_angle(r_in, z.fwhm) > delta
    none = np.abs(z.angles[:, None] - z.angles[None]) <= exclusion_half_angle(r_in, z.fwhm)
    for t in np.flatnonzero(none.all(axis=1)):
        assert np.all(ctx[:, t].reshape(ctx.shape[0], -1)[:, pix_in] == 0)


def test_reference_frames_mosaic_and_direct(cube):
    z = Normalizer().fit([cube]).transform(cube)
    C, T, H, W = z.cube.shape
    ref, names = reference_frames(z, n=4, mode="mosaic", tags=True)
    assert ref.shape == (T, 4, C + 3, H, W) and names == ["band0", "band1", "dang", "dt", "ok"]
    # a slot holds pixels of other frames of the cube that rotated enough, never of the frame itself
    rings, idx = reference_indices(z.angles, z.fwhm, H, 4, "mosaic")
    assert idx.shape == (len(rings), T, 4)
    for a, (r_mid, pix) in enumerate(rings):
        delta = exclusion_half_angle(r_mid, z.fwhm)
        for i in (0, T // 2, T - 1):
            src = idx[a, i]
            ok = src >= 0
            assert np.all(np.abs(z.angles[src[ok]] - z.angles[i]) > delta)
            if ok.all():
                assert np.array_equal(ref[i, 0, 0].ravel()[pix], z.cube[0, src[0]].ravel()[pix])
                assert np.all(ref[i, 0, -1].ravel()[pix] == 1)
            else:
                assert np.all(ref[i, 0, :].reshape(C + 3, -1)[:, pix] == 0)
    # tags: scaled rotation and time of the source frame
    a, i = len(rings) - 1, T // 2
    src = idx[a, i, 1]
    pix = rings[a][1]
    assert np.allclose(ref[i, 1, C].ravel()[pix], (z.angles[src] - z.angles[i]) / 30.0, atol=1e-6)
    assert np.allclose(ref[i, 1, C + 1].ravel()[pix], (src - i) / 50.0, atol=1e-6)
    direct, names = reference_frames(z, n=3, mode="direct", sep_mas=300, tags=False)
    assert direct.shape == (T, 3, C, H, W) and names == ["band0", "band1"]
    d = direct_indices(z.angles, z.fwhm, 3, sep_px=z.mas_to_px(300))
    assert d.shape == (T, 3) and np.all(d >= 0) and np.all(d != np.arange(T)[:, None])
    assert np.array_equal(direct[5, 0], z.cube[:, d[5, 0]])
    assert direct_indices(z.angles[:1], z.fwhm, 2).tolist() == [[-1, -1]]
