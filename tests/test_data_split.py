#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The split is deterministic, held out by name and stable when a cube is added.
"""

from specklenet_core.data.split import split_cubes, stable_order


def test_stable_order_is_deterministic_and_order_free():
    names = [f"cube{i}" for i in range(20)]
    a = stable_order(names, 0)
    assert a == stable_order(list(reversed(names)), 0) and sorted(a) == sorted(names)
    assert a != stable_order(names, 1) and a != names


def test_split_fractions_and_stability():
    names = [f"cube{i}" for i in range(20)]
    s = split_cubes(names, val_frac=0.15, test_frac=0.1, seed=3)
    assert len(s["test"]) == 2 and len(s["valid"]) == 3 and len(s["train"]) == 15
    assert not set(s["train"]) & set(s["valid"]) and not set(s["train"]) & set(s["test"])
    assert s == split_cubes(names, 0.15, 0.1, 3)
    # adding a cube moves at most one cube per boundary
    s2 = split_cubes(names + ["new"], val_frac=0.15, test_frac=0.1, seed=3)
    for part in ("train", "valid", "test"):
        moved = set(s[part]) - set(s2[part])
        assert len(moved) <= 1
    assert sum(len(v) for v in s2.values()) == 21
    # small sets: a non-zero fraction gets one cube, one cube always trains
    assert split_cubes(["a", "b"], 0.15, 0.15, 0)["train"]
    assert split_cubes(["a"], 0.5, 0.5, 0) == {"train": ["a"], "valid": [], "test": []}
    assert split_cubes([], 0.5, 0.5, 0) == {"train": [], "valid": [], "test": []}
    assert split_cubes(names, 0.15, 0.0, 0)["test"] == []
