#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Shared fixtures, a small synthetic cube with one injected companion and the same cube without it.
    Everything is seeded and small so the suite runs on CPU in a couple of minutes.
"""

import pytest

from specklenet_core.synthetic import make_synthetic_cube


@pytest.fixture(scope="session")
def cube():
    return make_synthetic_cube(n_frames=24, size=64, n_bands=2, companions=[(300, 40, 5e-4)], seed=0)


@pytest.fixture(scope="session")
def clean_cube():
    return make_synthetic_cube(n_frames=24, size=64, n_bands=2, seed=0)
