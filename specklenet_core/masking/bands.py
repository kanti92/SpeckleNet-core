#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    How the spectral bands of a frame are hidden relative to each other. A dual-band frame can hide the
    same region in both bands (shared, the network must extrapolate from the neighbourhood), different
    regions (independent), disjoint regions (complementary, the hidden region of one band is visible in
    the other and the network learns the chromatic relation of the speckles), or one whole band (band).
    The draws are stratified over a set of items (patches of a grid, or the annuli of a layout), so the
    count of items hidden in both bands is fixed rather than random.
"""

import torch

BAND_MODES = ("shared", "independent", "complementary", "band", "mixed")


def check_band_mode(mode, probs=None, n_bands=2):
    """Validate a band mode and, for ``mixed``, normalise its probabilities.

    Returns
    -------
    (mode, probs) with ``probs`` a ``{mode: p}`` dict summing to one, or None unless ``mixed``.
    """
    mode = str(mode or "shared")
    if mode not in BAND_MODES:
        raise ValueError(f"band_mode={mode!r} must be one of {BAND_MODES}")
    if mode in ("complementary", "mixed") and int(n_bands) != 2:
        raise ValueError(f"band_mode={mode!r} needs two bands, got {n_bands}")
    if mode in ("independent", "band") and int(n_bands) < 2:
        raise ValueError(f"band_mode={mode!r} needs at least two bands, got {n_bands}")
    if mode != "mixed":
        return mode, None
    probs = dict(probs or {"shared": 0.5, "independent": 0.5})
    bad = [k for k in probs if k not in BAND_MODES or k == "mixed"]
    if bad:
        raise ValueError(f"band_probs: unknown modes {bad}")
    total = float(sum(float(v) for v in probs.values()))
    if total <= 0 or any(float(v) < 0 for v in probs.values()):
        raise ValueError(f"band_probs must be >= 0 and not all zero, got {probs}")
    return mode, {k: float(v) / total for k, v in probs.items()}


def draw_mode(probs, generator=None):
    """One mode drawn with ``probs`` (the ``mixed`` mode resolves to one of its modes per batch)."""
    names = list(probs)
    p = torch.tensor([probs[k] for k in names])
    return names[int(torch.multinomial(p, 1, generator=generator))]


def most_probable_mode(mode, probs=None):
    """The mode used for inference when the training mode was ``mixed``: its most probable mode."""
    if mode != "mixed":
        return mode
    return max(probs.items(), key=lambda kv: kv[1])[0]


def band_item_masks(n_items, ratio, batch, mode, n_bands=2, band=None, generator=None):
    """Which items are hidden in which band, ``(batch, n_bands, n_items)`` bool.

    With ``n_hide = int(n_items * ratio)`` items hidden in every band (``band`` mode apart):

    * ``shared``: the same items in every band.
    * ``independent``: ``round(n_items * ratio**2)`` items hidden in both bands, the rest of each band's
      ``n_hide`` hidden in that band only; the statistics of two independent draws with the overlap fixed.
    * ``complementary``: as few items as possible hidden in both bands (none for ``ratio <= 0.5``).
    * ``band``: one whole band hidden, ``band`` = its index for every sample, or None to draw it.
    """
    N, C = int(n_items), int(n_bands)
    m = torch.zeros(batch, C, N, dtype=torch.bool)
    if mode == "band":
        idx = torch.randint(0, C, (batch,), generator=generator) if band is None else torch.full((batch,), int(band))
        m[torch.arange(batch), idx] = True
        return m
    n_hide = int(N * float(ratio))
    order = torch.rand(batch, N, generator=generator).argsort(dim=1)
    if mode == "shared":
        m.scatter_(2, order[:, None, :n_hide].expand(-1, C, -1), True)
        return m
    if C != 2:
        raise ValueError(f"band mode {mode!r} is defined for two bands, got {C}")
    if mode == "independent":
        n_both = int(round(N * float(ratio) ** 2))
    elif mode == "complementary":
        n_both = 0
    else:
        raise ValueError(f"unknown band mode {mode!r}")
    n_both = min(max(n_both, 2 * n_hide - N, 0), n_hide)  # both bands must still fit their own items
    n_only = n_hide - n_both
    both = order[:, :n_both]
    m[:, 0].scatter_(1, torch.cat([both, order[:, n_both : n_both + n_only]], dim=1), True)
    m[:, 1].scatter_(1, torch.cat([both, order[:, n_both + n_only : n_both + 2 * n_only]], dim=1), True)
    return m


def strata_item_masks(n_items, ratio, K, mode, n_bands=2, generator=None):
    """Stratified ``(K, n_bands, n_items)`` masks: a random order of the items, and pass k hides the
    ``n_hide`` items that follow position ``k * n_hide`` in that order, cyclically. Every item is hidden
    once every ``ceil(1 / ratio)`` passes; ``independent`` gives every band its own order,
    ``complementary`` offsets the second band by half the items, ``band`` alternates the bands."""
    N, C = int(n_items), int(n_bands)
    m = torch.zeros(K, C, N, dtype=torch.bool)
    if mode == "band":
        for k in range(K):
            m[k, k % C] = True
        return m
    n_hide = max(1, int(N * float(ratio)))
    ranks = torch.rand(C if mode == "independent" else 1, N, generator=generator).argsort(dim=1).argsort(dim=1)
    for c in range(C):
        rank = ranks[c if mode == "independent" else 0]
        shift = N // 2 if (mode == "complementary" and c == 1) else 0
        for k in range(K):
            m[k, c] = ((rank - k * n_hide - shift) % N) < n_hide
    return m
