#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The split of the cubes into train, validation and test, held out by cube and stable. The order of
    the cubes is a hash of the seed and of each cube's name, not a seeded shuffle of the list, so adding
    or removing a cube (a new sequence, one dropped by the cleaning) leaves every other cube on the side
    it was, and a model trained before the change is still evaluated on cubes it never saw.
"""

import hashlib


def stable_order(names, seed):
    """``names`` sorted by the blake2b digest of ``"<seed>:<name>"``: pseudo-random, independent of the
    order and of the content of the list, reproducible across runs and machines."""
    def key(name):
        return hashlib.blake2b(f"{int(seed)}:{name}".encode(), digest_size=8).hexdigest()
    return sorted((str(n) for n in names), key=key)


def split_cubes(names, val_frac=0.15, test_frac=0.0, seed=0):
    """Cut the stable order into test, validation and train (in that order, from the front).

    A non-zero fraction gets at least one cube; at least one cube is always left for training. Adding a
    cube can move at most one other cube across a boundary.

    Returns
    -------
    dict
        ``{"train": [...], "valid": [...], "test": [...]}`` of names, in the stable order.
    """
    order = stable_order(names, seed)
    n = len(order)
    if n == 0:
        return {"train": [], "valid": [], "test": []}
    n_test = min(n, max(1, int(round(test_frac * n)))) if test_frac > 0 else 0
    n_val = min(n - n_test, max(1, int(round(val_frac * n)))) if val_frac > 0 else 0
    if n_test + n_val >= n:
        n_test = min(n_test, max(0, n - 1))
        n_val = min(n_val, max(0, n - n_test - 1))
    return {"train": order[n_test + n_val:], "valid": order[n_test: n_test + n_val], "test": order[:n_test]}
