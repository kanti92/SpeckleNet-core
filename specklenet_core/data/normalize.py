#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Normalisation of the cubes to the units the networks see, exactly invertible. A monotonic
    pre-transform compresses the dynamic range (signed_log keeps the negative residuals of a
    coronagraphic image, asinh puts the knee at the noise level), then a location and a scale fitted
    on the training cubes bring the values to order one, either for the whole frame or ring by ring
    (the speckle level falls by orders of magnitude with the radius, so one scale for the frame leaves
    the outer field almost at zero). The statistics are per band and are fitted once, on the training
    cubes only, then stored next to the data so that inference undoes them exactly.
"""

import numpy as np
from vip_hci.var import frame_center

from ..types import ADICube

KINDS = ("signed_log", "asinh", "standardize", "log", "minmax")
SCOPES = ("fullframe", "annular")
STATS = ("mean_std", "median_mad")
MAD_TO_SIGMA = 1.4826


def forward(x, kind, scale=None):
    """The pre-transform of ``kind`` (``scale`` is the asinh knee, scalar or broadcastable map)."""
    x = np.asarray(x, dtype=np.float64)
    if kind == "signed_log":
        return np.sign(x) * np.log1p(np.abs(x))
    if kind == "log":
        return np.log1p(np.clip(x, 0.0, None))
    if kind == "asinh":
        return np.arcsinh(x / (1.0 if scale is None else np.asarray(scale, dtype=np.float64)))
    return x


def backward(y, kind, scale=None):
    """Inverse of :func:`forward` (``log`` cannot restore the negative values it clipped)."""
    y = np.asarray(y, dtype=np.float64)
    if kind == "signed_log":
        return np.sign(y) * np.expm1(np.abs(y))
    if kind == "log":
        return np.expm1(y)
    if kind == "asinh":
        return np.sinh(y) * (1.0 if scale is None else np.asarray(scale, dtype=np.float64))
    return y


def _loc_scale(v, stat):
    """Location and scale of a 1-D sample. A robust scale of zero (more than half of the sample is
    identical, e.g. the zeros inside the coronagraph or outside the field of a reduction) falls back to
    the standard deviation, and a flat sample gets a scale of one, so no ring ever divides by ``eps``."""
    v = np.asarray(v, dtype=np.float64).ravel()
    if v.size == 0:
        return 0.0, 1.0
    if stat == "median_mad":
        med = float(np.median(v))
        scale = MAD_TO_SIGMA * float(np.median(np.abs(v - med)))
        if scale > 0:
            return med, scale
        std = float(v.std())
        return med, std if std > 0 else 1.0
    std = float(v.std())
    return float(v.mean()), std if std > 0 else 1.0


def _radius_map(h, w):
    """Distance of every pixel to the star (``frame_center``), the only centre convention."""
    cy, cx = frame_center(np.zeros((h, w)))
    yy, xx = np.mgrid[:h, :w]
    return np.hypot(yy - cy, xx - cx)


def _ring_index(r, n_rings):
    """The 1-px ring ``[k, k + 1)`` of every pixel, clipped to the last fitted ring (a frame larger
    than the fit frames reuses the statistics of the outermost ring)."""
    return np.clip(np.floor(r).astype(int), 0, n_rings - 1)


def _window_masks(r, n_rings, fwhm):
    """For every ring ``k`` the pixels of the FWHM-wide statistics window centred on ``k + 0.5``; the
    ring itself when the window is empty. A wide window gives stable statistics with no discontinuity
    between consecutive rings."""
    half = max(fwhm / 2.0, 0.5)
    masks = []
    for k in range(n_rings):
        m = (r >= k + 0.5 - half) & (r < k + 0.5 + half)
        if not m.any():
            m = (r >= k) & (r < k + 1)
        masks.append(m)
    return masks


def _subsample(cube, per_cube, rng):
    """Up to ``per_cube`` frames of ``cube`` ``(T, H, W)``, for the sample-based estimators."""
    if per_cube is None or cube.shape[0] <= per_cube:
        return cube
    return cube[np.sort(rng.choice(cube.shape[0], per_cube, replace=False))]


class Normalizer:
    """Fit on training cubes, transform any cube, invert exactly.

    Parameters
    ----------
    kind : {"signed_log", "asinh", "standardize", "log", "minmax"}
        Pre-transform before the location / scale step (``minmax`` maps the range to [0, 1] and is
        only defined for the full frame).
    scope : {"fullframe", "annular"}
        One location and scale per band, or one per 1-px ring with statistics measured in a
        FWHM-wide window around the ring.
    stat : {"mean_std", "median_mad"}
        Estimator of location and scale (the robust one barely moves with bright speckles or a
        companion).
    eps : float
        Added to the scale so that a flat ring never divides by zero.
    robust_frames_per_cube : int or None
        Frames per cube kept for the sample-based estimators (median / MAD, asinh knee); ``None``
        uses every frame.
    seed : int
        Seed of the frame subsample.
    """

    def __init__(self, kind="signed_log", scope="fullframe", stat="mean_std", eps=1e-8, robust_frames_per_cube=8,
                 seed=0):
        if kind not in KINDS:
            raise ValueError(f"kind {kind!r} not in {KINDS}")
        if scope not in SCOPES:
            raise ValueError(f"scope {scope!r} not in {SCOPES}")
        if stat not in STATS:
            raise ValueError(f"stat {stat!r} not in {STATS}")
        if kind == "minmax" and scope == "annular":
            raise ValueError("minmax is only defined for the fullframe scope")
        self.kind, self.scope, self.stat = kind, scope, stat
        self.eps = float(eps)
        self.robust_frames_per_cube = robust_frames_per_cube
        self.seed = int(seed)
        self.bands = None
        self.fwhm = None
        self.n_rings = None
        self.stats = None      # {band: {"loc": .., "scale": .., "asinh_scale": ..}} scalars or per-ring lists

    @property
    def fitted(self):
        return self.stats is not None

    # -- fitting ------------------------------------------------------------------------------------

    def fit(self, cubes):
        """Fit the statistics on ``cubes`` (ADICubes of the same bands), pooling every frame of every
        cube per band. Returns ``self``."""
        cubes = [cubes] if isinstance(cubes, ADICube) else list(cubes)
        if not cubes:
            raise ValueError("fit needs at least one cube")
        self.bands = tuple(cubes[0].bands)
        for adi in cubes:
            if tuple(adi.bands) != self.bands:
                raise ValueError(f"bands {adi.bands} of {adi.name} differ from {self.bands}")
        self.fwhm = float(np.mean([adi.fwhm for adi in cubes]))
        rng = np.random.default_rng(self.seed)
        per_cube = None if len(cubes) == 1 else self.robust_frames_per_cube
        self.stats = {}
        for c, band in enumerate(self.bands):
            frames = [adi.cube[c] for adi in cubes]
            samples = [_subsample(f, per_cube, rng) for f in frames]
            if self.scope == "fullframe":
                self.stats[band] = self._fit_fullframe(frames, samples)
            else:
                self.stats[band] = self._fit_annular(frames, samples)
        return self

    def _fit_fullframe(self, frames, samples):
        out = {}
        scale = None
        if self.kind == "asinh":
            scale = max(_loc_scale(np.concatenate([s.ravel() for s in samples]), "median_mad")[1], self.eps)
            out["asinh_scale"] = float(scale)
        if self.kind == "minmax":
            out["loc"] = float(min(forward(f, self.kind).min() for f in frames))
            out["scale"] = float(max(forward(f, self.kind).max() for f in frames)) - out["loc"]
        elif self.stat == "median_mad":
            pooled = np.concatenate([forward(s, self.kind, scale).ravel() for s in samples])
            out["loc"], out["scale"] = _loc_scale(pooled, self.stat)
        else:
            # one pass of running moments, so the cubes are never concatenated in memory
            s = q = n = 0.0
            for f in frames:
                x = forward(f, self.kind, scale)
                s += float(x.sum())
                q += float((x * x).sum())
                n += x.size
            mean = s / n
            out["loc"], out["scale"] = float(mean), float(np.sqrt(max(q / n - mean * mean, 0.0)))
        return out

    def _fit_annular(self, frames, samples):
        geoms = []
        for f in frames:
            r = _radius_map(*f.shape[-2:])
            geoms.append(r)
        self.n_rings = int(max(np.ceil(r.max()) for r in geoms)) + 1
        out = {}
        scale_maps = [None] * len(frames)
        if self.kind == "asinh":
            ring_scale = np.ones(self.n_rings)
            for k in range(self.n_rings):
                v = np.concatenate([s[:, m].ravel() for s, r in zip(samples, geoms)
                                    for m in [_window_masks(r, self.n_rings, self.fwhm)[k]] if m.any()])
                ring_scale[k] = max(_loc_scale(v, "median_mad")[1], self.eps) if v.size else 1.0
            out["asinh_scale"] = ring_scale.tolist()
            scale_maps = [ring_scale[_ring_index(r, self.n_rings)] for r in geoms]
        loc, scale = np.zeros(self.n_rings), np.ones(self.n_rings)
        if self.stat == "median_mad":
            xs = [forward(s, self.kind, sm) for s, sm in zip(samples, scale_maps)]
            masks = [_window_masks(r, self.n_rings, self.fwhm) for r in geoms]
            for k in range(self.n_rings):
                v = np.concatenate([x[:, m[k]].ravel() for x, m in zip(xs, masks) if m[k].any()])
                if v.size:
                    loc[k], scale[k] = _loc_scale(v, self.stat)
        else:
            # per-pixel sums over the frames of every cube, pooled per ring window afterwards
            s_ring, q_ring, n_ring = np.zeros(self.n_rings), np.zeros(self.n_rings), np.zeros(self.n_rings)
            for f, r, sm in zip(frames, geoms, scale_maps):
                x = forward(f, self.kind, sm)
                pix_sum, pix_sq, n_frames = x.sum(axis=0), np.einsum("thw,thw->hw", x, x), x.shape[0]
                for k, m in enumerate(_window_masks(r, self.n_rings, self.fwhm)):
                    s_ring[k] += pix_sum[m].sum()
                    q_ring[k] += pix_sq[m].sum()
                    n_ring[k] += n_frames * int(m.sum())
            ok = n_ring > 0
            loc[ok] = s_ring[ok] / n_ring[ok]
            scale[ok] = np.sqrt(np.maximum(q_ring[ok] / n_ring[ok] - loc[ok] ** 2, 0.0))
        out["loc"], out["scale"] = loc.tolist(), scale.tolist()
        return out

    # -- maps -----------------------------------------------------------------------------------------

    def _maps(self, band, h, w):
        """``(loc, scale, asinh_scale)`` for a frame of ``(h, w)``: scalars or ``(h, w)`` maps."""
        st = self.stats[band]
        asinh = st.get("asinh_scale")
        if self.scope == "fullframe":
            return st["loc"], st["scale"], asinh
        idx = _ring_index(_radius_map(h, w), self.n_rings)
        loc, scale = np.asarray(st["loc"])[idx], np.asarray(st["scale"])[idx]
        return loc, scale, None if asinh is None else np.asarray(asinh)[idx]

    def _band_index(self, band):
        if band is None:
            if len(self.bands) != 1:
                raise ValueError("band is required for a multi-band normalizer")
            return 0
        return int(band) if isinstance(band, (int, np.integer)) else self.bands.index(band)

    # -- transform / inverse ---------------------------------------------------------------------------

    def _check(self):
        if not self.fitted:
            raise RuntimeError("the normalizer is not fitted")

    def transform_array(self, x, band):
        """Normalise frames ``(T, H, W)`` or ``(H, W)`` of one band (name or index). Returns float32."""
        self._check()
        x = np.asarray(x)
        loc, scale, asinh = self._maps(self.bands[self._band_index(band)], *x.shape[-2:])
        return ((forward(x, self.kind, asinh) - loc) / (np.asarray(scale) + self.eps)).astype(np.float32)

    def inverse_array(self, z, band):
        """Raw units of normalised frames ``(T, H, W)`` or ``(H, W)`` of one band. Returns float32."""
        self._check()
        z = np.asarray(z, dtype=np.float64)
        loc, scale, asinh = self._maps(self.bands[self._band_index(band)], *z.shape[-2:])
        return backward(z * (np.asarray(scale) + self.eps) + loc, self.kind, asinh).astype(np.float32)

    def transform(self, adi):
        """A copy of ``adi`` with every band normalised; ``meta["normalized"]`` records how."""
        self._check()
        if tuple(adi.bands) != self.bands:
            raise ValueError(f"bands {adi.bands} differ from the fitted {self.bands}")
        cube = np.stack([self.transform_array(adi.cube[c], c) for c in range(adi.n_bands)])
        return adi.with_cube(cube, normalized={"kind": self.kind, "scope": self.scope, "stat": self.stat})

    def inverse(self, adi_or_array, band=None):
        """Undo :meth:`transform`.

        An ADICube gives an ADICube in raw units. An array is ``(C, T, H, W)`` or ``(C, H, W)`` for
        every band (``band=None``), or ``(T, H, W)`` / ``(H, W)`` of the band ``band`` (name or index).
        Torch tensors on any device are accepted and returned as numpy.
        """
        self._check()
        if isinstance(adi_or_array, ADICube):
            adi = adi_or_array
            cube = np.stack([self.inverse_array(adi.cube[c], c) for c in range(adi.n_bands)])
            meta = {k: v for k, v in adi.meta.items() if k != "normalized"}
            out = adi.with_cube(cube)
            out.meta = meta
            return out
        x = adi_or_array
        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        x = np.asarray(x)
        if band is not None:
            return self.inverse_array(x, band)
        if x.ndim in (3, 4) and x.shape[0] == len(self.bands):
            return np.stack([self.inverse_array(x[c], c) for c in range(x.shape[0])])
        if len(self.bands) == 1:
            return self.inverse_array(x, 0)
        raise ValueError(f"array of shape {x.shape} needs band= for a {len(self.bands)}-band normalizer")

    # -- persistence ----------------------------------------------------------------------------------

    def to_dict(self):
        """JSON-able description, including the fitted statistics."""
        return {"kind": self.kind, "scope": self.scope, "stat": self.stat, "eps": self.eps,
                "robust_frames_per_cube": self.robust_frames_per_cube, "seed": self.seed,
                "bands": None if self.bands is None else list(self.bands), "fwhm": self.fwhm, "n_rings": self.n_rings,
                "stats": self.stats}

    @classmethod
    def from_dict(cls, d):
        obj = cls(kind=d["kind"], scope=d["scope"], stat=d["stat"], eps=d.get("eps", 1e-8),
                  robust_frames_per_cube=d.get("robust_frames_per_cube", 8), seed=d.get("seed", 0))
        obj.bands = None if d.get("bands") is None else tuple(d["bands"])
        obj.fwhm = d.get("fwhm")
        obj.n_rings = d.get("n_rings")
        obj.stats = d.get("stats")
        return obj
