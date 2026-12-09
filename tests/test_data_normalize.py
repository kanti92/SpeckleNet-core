#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The normaliser: every kind and both scopes invert exactly, the statistics come from the fitted cubes
    only, the serialisation reproduces the transform, and the output is of order one.
"""

import numpy as np
import pytest

from specklenet_core.data.normalize import KINDS, Normalizer
from specklenet_core.synthetic import make_synthetic_cube

CASES = [(k, s, st) for k in KINDS for s in ("fullframe", "annular") for st in ("mean_std", "median_mad")
         if not (k == "minmax" and s == "annular")]


@pytest.mark.parametrize("kind,scope,stat", CASES)
def test_round_trip(cube, clean_cube, kind, scope, stat):
    nz = Normalizer(kind, scope, stat).fit([cube, clean_cube])
    z = nz.transform(cube)
    assert z.cube.shape == cube.cube.shape and z.cube.dtype == np.float32
    assert np.isfinite(z.cube).all() and z.meta["normalized"]["kind"] == kind
    back = nz.inverse(z)
    expected = np.clip(cube.cube, 0, None) if kind == "log" else cube.cube
    assert np.allclose(back.cube, expected, rtol=1e-4, atol=1e-3 * np.abs(expected).max())
    assert "normalized" not in back.meta
    # arrays: all bands, one band by name, one frame
    assert np.allclose(nz.inverse(z.cube), expected, rtol=1e-4, atol=1e-3 * np.abs(expected).max())
    assert np.allclose(nz.inverse(z.cube[1], band="band1"), expected[1], rtol=1e-4, atol=1e-3 * np.abs(expected).max())
    assert np.allclose(nz.inverse(z.cube[0, 0], band=0), expected[0, 0], rtol=1e-4, atol=1e-3 * np.abs(expected).max())
    # order one (the robust annular estimators are not meant to give a unit std over the whole frame)
    if stat == "mean_std" and kind != "minmax":
        assert 0.3 < z.cube.std() < 3.0
    # serialisation
    again = Normalizer.from_dict(nz.to_dict())
    assert np.array_equal(again.transform(cube).cube, z.cube)


def test_fit_uses_only_the_given_cubes(cube):
    other = make_synthetic_cube(n_frames=12, size=64, n_bands=2, seed=3, star_counts=1e7, name="bright")
    a = Normalizer("standardize", "fullframe").fit([cube])
    b = Normalizer("standardize", "fullframe").fit([other])
    assert a.stats["band0"]["loc"] != b.stats["band0"]["loc"]
    assert np.isclose(a.stats["band0"]["loc"], cube.cube[0].mean(), rtol=1e-5)
    assert np.isclose(a.stats["band0"]["scale"], cube.cube[0].std(), rtol=1e-4)
    # transforming a cube that was not fitted still inverts exactly
    z = a.transform(other)
    assert np.allclose(a.inverse(z).cube, other.cube, rtol=1e-4, atol=1e-3 * other.cube.max())


def test_annular_rings_follow_the_radius(cube):
    nz = Normalizer("standardize", "annular").fit([cube])
    z = nz.transform(cube).cube
    cy, cx = cube.center
    yy, xx = np.mgrid[:cube.size, :cube.size]
    r = np.hypot(yy - cy, xx - cx)
    inner = z[0][:, (r > 8) & (r < 10)]
    outer = z[0][:, (r > 24) & (r < 26)]
    # each ring is brought to the same level (fullframe would leave the outer field far below zero)
    assert abs(inner.mean() - outer.mean()) < 0.5
    assert 0.3 < inner.std() / outer.std() < 3.0
    full = Normalizer("standardize", "fullframe").fit([cube]).transform(cube).cube
    assert full[0][:, (r > 8) & (r < 10)].mean() > full[0][:, (r > 24) & (r < 26)].mean() + 0.5
    assert nz.n_rings >= int(np.ceil(r.max())) and len(nz.stats["band0"]["loc"]) == nz.n_rings


def test_torch_and_errors(cube):
    import torch
    nz = Normalizer().fit([cube])
    z = nz.transform(cube)
    t = torch.as_tensor(z.cube[:, 0])
    assert np.allclose(nz.inverse(t), cube.cube[:, 0], rtol=1e-4, atol=1e-3 * cube.cube.max())
    with pytest.raises(RuntimeError):
        Normalizer().transform(cube)
    with pytest.raises(ValueError):
        Normalizer("minmax", "annular")
    with pytest.raises(ValueError):
        nz.inverse(z.cube[0], band=None)                                  # (T, H, W) needs the band
