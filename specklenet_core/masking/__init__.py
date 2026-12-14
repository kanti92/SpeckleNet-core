#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    What is hidden from the network and how the whole field gets covered. The speckle field of a
    coronagraphic frame is a function of the radius first and of the azimuth second, so the unit that
    is hidden is an annulus of the width of the PSF (or an arc of it, a wedge, or a square patch for the
    patch networks, or free-form shapes of any size and position). MaskSampler draws the training masks and the stratified inference passes of one
    geometry, for one or two spectral bands hidden together, apart, or in complementary regions. Masks
    are boolean (B, C, H, W) tensors, True where the pixel is hidden; pixels outside the working field
    (``valid``) are never hidden.
"""

import math

import torch

from .bands import BAND_MODES, band_item_masks, check_band_mode, draw_mode, most_probable_mode, strata_item_masks
from .coverage import coverage, pixel_to_token_mask, token_to_pixel_mask, tube_mask
from .shapes import (
    GOLDEN,
    annulus_field,
    centre_disc_mask,
    cyclic_ring_starts,
    freeform_pixels,
    n_rings,
    patch_grid,
    patches_to_pixels,
    polar_grid,
    rings_to_pixels,
    wedge_pixels,
)

__all__ = ["MaskSampler", "SHAPES", "BAND_MODES", "coverage", "pixel_to_token_mask", "token_to_pixel_mask",
           "tube_mask", "centre_disc_mask"]

SHAPES = ("annulus", "arc", "wedge", "grid", "disc", "freeform")


class MaskSampler:
    """Random training masks and stratified inference masks of one geometry.

    Parameters
    ----------
    size : int or (int, int)
        Frame size; the masks never assume another one.
    shape : str
        ``annulus`` (whole annuli of ``width_px`` at random radii), ``arc`` (an arc of angular fraction
        ``arc`` of every annulus, ``n_arcs`` arcs spread evenly), ``wedge`` (one sector of fraction ``arc``
        at every radius), ``grid`` (square patches of ``patch_px``, for the patch U-Net and the MAE) or
        ``disc`` (the centre disc of a patch, for U-Net++ and ConStruct) or ``freeform`` (random blobs,
        brush strokes, arcs and rotated rectangles of any size and position, a new combination at every
        draw, sized by ``width_px``).
    band_mode : str
        ``shared`` (the same region hidden in every band), ``independent`` (one draw per band),
        ``complementary`` (two bands, disjoint regions: what is hidden in one is visible in the other),
        ``band`` (one whole band hidden) or ``mixed`` (one of them per batch, with ``band_probs``).
    width_px : float
        Width of the annuli (the PSF width, 8 px for a 4-px FWHM at twice the sampling); for ``disc`` the
        diameter of the hidden disc.
    ratio : float
        Fraction of the radial range hidden per band (``annulus``, ``arc``), of the patches (``grid``) or,
        on average, of the working field (``freeform``).
    gap_px : float
        Minimum visible gap between two hidden annuli of the same band.
    arc, n_arcs : float, int
        Angular fraction of an arc or wedge (1 = the whole annulus) and number of arcs per annulus.
    r_in_px, r_out_px : float
        Radial range of the working field; 6 px is 1.5 FWHM of a 4-px PSF, the edge of the coronagraphic
        mask, and the default outer radius is the largest circle inside the frame.
    layout : str
        ``cyclic`` (every radius hidden with the same probability, the range closed on itself) or
        ``ordered`` (the annuli keep their order inside the range, which clusters them). Inference passes
        are always cyclic.
    patch_px : int
        Side of the square patches of the ``grid`` shape.
    arc_min_px : float
        Minimum length of an arc at any radius (a companion must fit in it), so arcs widen near the star.
    band_probs : dict
        Probabilities of the modes drawn by ``mixed``.
    ratio_spread : float
        ``freeform`` only: the hidden fraction of every draw is uniform in ``ratio +- ratio_spread``.

    Attributes
    ----------
    valid : torch.BoolTensor (H, W)
        The working field: the annulus between ``r_in_px`` and ``r_out_px`` (the disc itself for ``disc``).
    """

    def __init__(self, size, shape="annulus", band_mode="shared", width_px=8, ratio=0.5, gap_px=4, arc=1.0, n_arcs=1,
                 r_in_px=6, r_out_px=None, layout="cyclic", patch_px=16, arc_min_px=16.0, band_probs=None,
                 ratio_spread=0.15):
        self.size = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
        if shape not in SHAPES:
            raise ValueError(f"shape must be one of {SHAPES}, got {shape!r}")
        if layout not in ("cyclic", "ordered"):
            raise ValueError(f"layout must be 'cyclic' or 'ordered', got {layout!r}")
        self.shape = str(shape)
        self.band_mode, self.band_probs = check_band_mode(band_mode, band_probs, n_bands=2)
        self.width = float(width_px)
        self.ratio = float(ratio)
        self.gap = float(gap_px)
        self.arc = 1.0 if self.shape == "annulus" else float(arc)
        if not 0.0 < self.arc <= 1.0:
            raise ValueError(f"arc must be in (0, 1], got {arc}")
        self.n_arcs = int(n_arcs)
        self.r_in = float(r_in_px)
        self.r_out = float(r_out_px) if r_out_px is not None else min(self.size) / 2.0 - 1.0
        self.layout = str(layout)
        self.patch = int(patch_px)
        self.arc_min = float(arc_min_px)
        self.ratio_spread = float(ratio_spread)
        if self.shape == "freeform" and not (0.0 < self.ratio - self.ratio_spread and self.ratio + self.ratio_spread <= 1.0):
            raise ValueError(f"freeform needs 0 < ratio - ratio_spread and ratio + ratio_spread <= 1, got "
                             f"{self.ratio} +- {self.ratio_spread}")
        self.radius, self.theta = polar_grid(self.size)
        if self.shape == "disc":
            self.valid = centre_disc_mask(min(self.size), self.width / 2.0)
        else:
            self.valid = annulus_field(self.size, self.r_in, self.r_out)
        if self.shape == "grid":
            # candidate patches: the ones with at least one pixel of the working field
            h, w = patch_grid(self.size, self.patch)
            full = torch.zeros(h * self.patch, w * self.patch, dtype=torch.bool)
            full[: self.size[0], : self.size[1]] = self.valid
            cand = full.reshape(h, self.patch, w, self.patch).any(dim=3).any(dim=1).flatten()
            self._grid = (h, w)
            self._candidates = torch.nonzero(cand)[:, 0]

    # -- helpers ----------------------------------------------------------------------------------
    @property
    def length(self):
        """Length of the radial range in pixels."""
        return self.r_out - self.r_in

    def _gap(self, n_sharing):
        """Gap between consecutive annuli of a layout: ``gap`` within one band; in the complementary
        layout consecutive annuli alternate between the bands, so only every second gap must reach it."""
        return self.gap if n_sharing == 1 else max(0.0, self.gap - self.width)

    def n_annuli(self, n_sharing=1):
        """Annuli of one layout (per band times ``n_sharing``)."""
        return n_rings(self.length, self.width, self._gap(n_sharing), self.ratio, n_sharing)

    @staticmethod
    def _check_band_mode(mode, n_bands):
        if mode != "shared" and int(n_bands) < 2:
            raise ValueError(f"band_mode {mode!r} needs at least two bands, got {n_bands}")
        if mode == "complementary" and int(n_bands) != 2:
            raise ValueError(f"band_mode {mode!r} is defined for two bands, got {n_bands}")

    def _starts(self, batch, n, n_sharing, generator, phase=None, gaps_u=None):
        """Offsets (B, n) of the annuli from ``r_in``; cyclic unless the training layout is ordered."""
        L, w, g = self.length, self.width, self._gap(n_sharing)
        if phase is not None or self.layout == "cyclic":
            return cyclic_ring_starts(batch, n, L, w, g, generator, phase, gaps_u)
        slack = L - n * w - (n - 1) * g
        if slack < 0:
            raise ValueError(f"{n} annuli of {w} px with gaps of {g} px do not fit in {L:.1f} px")
        cuts = torch.rand(batch, n, generator=generator).sort(dim=1).values * slack
        return cuts + torch.arange(n, dtype=torch.float32)[None] * (w + g)

    def _arcs(self, batch, n, generator, angle=None):
        """Arc specification of ``n`` annuli, or None for whole annuli."""
        if self.arc >= 1.0:
            return None
        frac = torch.full((batch, n), self.arc)
        if angle is None:
            angle = torch.rand(batch, n, generator=generator)
        return (frac, angle, self.n_arcs, self.arc_min, self.theta)

    def _pixels(self, starts, arcs, cols=None):
        """Annuli -> (B, H, W); ``cols`` selects a subset of the annuli (the complementary layout)."""
        if cols is not None:
            starts = starts[:, cols]
            if arcs is not None:
                arcs = (arcs[0][:, cols], arcs[1][:, cols], arcs[2], arcs[3], arcs[4])
        return rings_to_pixels(self.radius, self.r_in, self.r_out, starts, self.width, arcs)

    def _wedge(self, batch, generator, angle=None):
        frac = torch.full((batch,), self.arc)
        if angle is None:
            angle = torch.rand(batch, generator=generator)
        return wedge_pixels(self.radius, self.theta, self.r_in, self.r_out, frac, angle, self.n_arcs, self.arc_min)

    def _grid_pixels(self, items):
        """(B, C, n_candidates) item masks -> (B, C, H, W) pixel masks inside the field."""
        h, w = self._grid
        B, C, _ = items.shape
        full = torch.zeros(B, C, h * w, dtype=torch.bool)
        full[:, :, self._candidates] = items
        return patches_to_pixels(full.reshape(B, C, h, w), self.patch, self.size) & self.valid

    def _freeform(self, batch, generator):
        """(B, H, W) free-form masks, each hiding its own random fraction around ``ratio``."""
        lo, hi = self.ratio - self.ratio_spread, self.ratio + self.ratio_spread
        targets = lo + (hi - lo) * torch.rand(batch, generator=generator)
        return torch.stack([freeform_pixels(self.radius, self.theta, self.valid, float(t), self.width, generator)
                            for t in targets])

    def _freeform_bands(self, masks, mode, n_bands, generator, swap=None):
        """(B, H, W) masks of band 0 -> (B, C, H, W) in band ``mode``; ``independent`` draws the other
        bands anew, ``complementary`` hides in the other band the rest of the field."""
        if mode == "shared":
            return masks[:, None].expand(-1, n_bands, -1, -1).clone()
        if mode == "independent":
            return torch.stack([masks] + [self._freeform(masks.shape[0], generator) for _ in range(n_bands - 1)], 1)
        rest = self.valid[None] & ~masks
        if swap is None:
            swap = torch.rand(masks.shape[0], generator=generator) < 0.5
        swap = swap.reshape(-1, 1, 1)
        return torch.stack([torch.where(swap, rest, masks), torch.where(swap, masks, rest)], dim=1)

    def _band_only(self, idx, n_bands):
        """(B, C, H, W): the whole working field of band ``idx[b]`` hidden, nothing else."""
        m = torch.zeros(len(idx), n_bands, *self.size, dtype=torch.bool)
        m[torch.arange(len(idx)), idx] = self.valid
        return m

    # -- training masks ---------------------------------------------------------------------------
    def sample(self, batch, n_bands, generator=None):
        """Random training masks ``(batch, n_bands, H, W)``, True where hidden.

        Parameters
        ----------
        batch, n_bands : int
        generator : torch.Generator, optional
            Source of every random number (CPU generator); the global state is never used.
        """
        B, C = int(batch), int(n_bands)
        mode = draw_mode(self.band_probs, generator) if self.band_mode == "mixed" else self.band_mode
        self._check_band_mode(mode, C)
        if mode == "band":
            return self._band_only(torch.randint(0, C, (B,), generator=generator), C)
        if self.shape == "disc":
            return self.valid[None, None].expand(B, C, -1, -1).clone()
        if self.shape == "freeform":
            return self._freeform_bands(self._freeform(B, generator), mode, C, generator)
        if self.shape == "grid":
            items = band_item_masks(len(self._candidates), self.ratio, B, mode, C, generator=generator)
            return self._grid_pixels(items)
        if self.shape == "wedge":
            if mode == "shared":
                return self._wedge(B, generator)[:, None].expand(-1, C, -1, -1).clone()
            if mode == "independent":
                return torch.stack([self._wedge(B, generator) for _ in range(C)], dim=1)
            angle = torch.rand(B, generator=generator)  # complementary: the second band half a period away
            return torch.stack([self._wedge(B, None, angle), self._wedge(B, None, (angle + 0.5 / self.n_arcs) % 1.0)], 1)
        # annuli and arcs
        if mode == "shared":
            n = self.n_annuli()
            starts = self._starts(B, n, 1, generator)
            return self._pixels(starts, self._arcs(B, n, generator))[:, None].expand(-1, C, -1, -1).clone()
        if mode == "independent":
            n = self.n_annuli()
            out = []
            for _ in range(C):
                starts = self._starts(B, n, 1, generator)
                out.append(self._pixels(starts, self._arcs(B, n, generator)))
            return torch.stack(out, dim=1)
        # complementary: one layout of 2n annuli, alternately assigned to the bands; which band takes the
        # even ones is drawn per sample so that both bands see the same distribution of radii
        n = self.n_annuli(2)
        starts = self._starts(B, n, 2, generator)
        arcs = self._arcs(B, n, generator)
        even, odd = self._pixels(starts, arcs, slice(0, None, 2)), self._pixels(starts, arcs, slice(1, None, 2))
        swap = (torch.rand(B, generator=generator) < 0.5)[:, None, None]
        return torch.stack([torch.where(swap, odd, even), torch.where(swap, even, odd)], dim=1)

    # -- inference masks ----------------------------------------------------------------------------
    def strata(self, K, n_bands, generator=None):
        """``K`` stratified inference masks ``(K, n_bands, H, W)`` for one frame.

        The passes are spread evenly instead of drawn at random, so that every pixel of the working field
        is hidden about the same number of times. The annuli turn by ``1 / K_r`` of the radial range at
        every radial stratum (the gaps between them are drawn once and kept), the arcs or the wedge turn by
        ``1 / K_a`` of a period at every angular stratum, and the ``K_r x K_a`` passes run through both
        (``K_a = ceil(1 / (n_arcs arc))`` so that the arcs tile the circle, ``K_r = K // K_a``); the passes
        left over take new random offsets. Every pixel of the field is hidden at least once as soon as the
        radial step ``length / K_r`` is at most the annulus width (``K_r >= length / width_px``), for the
        grid as soon as ``K >= 1 / ratio``, for the wedge as soon as ``K >= 1 / (n_arcs arc)``.

        Band modes: ``independent`` gives every band its own phase and gaps and turns it the other way,
        ``complementary`` keeps its two disjoint sets of annuli over the passes, ``band`` alternates the
        bands (``K >= n_bands`` to cover both), ``mixed`` uses its most probable mode.
        """
        K, C = int(K), int(n_bands)
        mode = most_probable_mode(self.band_mode, self.band_probs)
        self._check_band_mode(mode, C)
        if mode == "band":
            return self._band_only(torch.arange(K) % C, C)
        if self.shape == "disc":
            return self.valid[None, None].expand(K, C, -1, -1).clone()
        if self.shape == "freeform":
            return self._freeform_strata(K, C, mode, generator)
        if self.shape == "grid":
            return self._grid_pixels(strata_item_masks(len(self._candidates), self.ratio, K, mode, C, generator))
        if self.shape == "wedge":
            a0 = torch.rand(1, generator=generator)
            angles = (a0 + torch.arange(K, dtype=torch.float32) / K) % 1.0
            if mode == "shared":
                return self._wedge(K, None, angles)[:, None].expand(-1, C, -1, -1).clone()
            if mode == "independent":
                offs = torch.rand(C, generator=generator)
                return torch.stack([self._wedge(K, None, (angles + offs[c] * (c > 0)) % 1.0) for c in range(C)], 1)
            return torch.stack([self._wedge(K, None, angles), self._wedge(K, None, (angles + 0.5 / self.n_arcs) % 1.0)], 1)
        # annuli and arcs: the product of radial and angular strata
        K_a = int(math.ceil(1.0 / (self.n_arcs * self.arc) - 1e-9)) if self.arc < 1.0 else 1
        K_a = max(1, min(K_a, K))
        K_r = max(1, K // K_a)
        n_sharing = 2 if mode == "complementary" else 1
        n = self.n_annuli(n_sharing)
        n_pass = K_r * K_a
        i = torch.arange(n_pass) // K_a  # radial stratum of every pass
        j = torch.arange(n_pass) % K_a  # angular stratum of every pass
        phase = torch.cat([(torch.rand(1, generator=generator) + i / K_r) % 1.0, torch.rand(K - n_pass, generator=generator)])
        gaps_u = torch.rand(1, 64, generator=generator).expand(K, -1)
        a0 = torch.rand(1, n, generator=generator)
        angle = torch.cat([(a0 + (j / K_a + i * GOLDEN)[:, None]) % 1.0, torch.rand(K - n_pass, n, generator=generator)])
        swap = bool(torch.rand(1, generator=generator) < 0.5)

        def band_layout(c):
            # band 0 keeps the strata; the other bands get their own phase and gaps and turn the other way,
            # so that their annuli sit at changing radii relative to those of band 0
            if c == 0:
                return phase, gaps_u, angle
            ph = (phase[0] * 9973.0 + 0.37 * c - (phase - phase[0])) % 1.0
            return ph, gaps_u.flip(1), (angle + 0.5 / (c + 1)) % 1.0

        if mode == "independent":
            out = []
            for c in range(C):
                ph, gu, an = band_layout(c)
                starts = self._starts(K, n, 1, None, ph, gu)
                out.append(self._pixels(starts, self._arcs(K, n, None, an)))
            return torch.stack(out, dim=1)
        starts = self._starts(K, n, n_sharing, None, phase, gaps_u)
        arcs = self._arcs(K, n, None, angle)
        if mode == "shared":
            return self._pixels(starts, arcs)[:, None].expand(-1, C, -1, -1).clone()
        even, odd = self._pixels(starts, arcs, slice(0, None, 2)), self._pixels(starts, arcs, slice(1, None, 2))
        return torch.stack([odd, even] if swap else [even, odd], dim=1)

    def _freeform_strata(self, K, C, mode, generator, candidates=6):
        """``K`` free-form inference passes that hide every pixel of the field at least once in every band.

        Each pass keeps, among ``candidates`` draws, the one that hides the most pixels not hidden yet; the
        pixels still never hidden after the ``K`` passes are added to the pass that hides the fewest. In the
        complementary mode the other band hides the rest of the field, and the pixels hidden in every pass
        are made visible in the pass that hides the most, so both bands are covered as soon as ``K >= 2``.
        """
        def greedy(n):
            out, covered = [], torch.zeros(self.size, dtype=torch.bool)
            for _ in range(n):
                draws = self._freeform(candidates, generator)
                best = draws[int(((draws & ~covered).flatten(1).sum(1)).argmax())]
                out.append(best)
                covered |= best
            out = torch.stack(out)
            missing = self.valid & ~covered
            if missing.any():
                out[int(out.flatten(1).sum(1).argmin())] |= missing
            return out

        if mode == "independent":
            return torch.stack([greedy(K) for _ in range(C)], dim=1)
        if mode == "complementary":
            base = greedy(K)
            always = base.all(dim=0)
            if K > 1 and always.any():
                base[int(base.flatten(1).sum(1).argmax())] &= ~always
            return self._freeform_bands(base, mode, C, generator, swap=torch.zeros(K, dtype=torch.bool))
        return self._freeform_bands(greedy(K), "shared", C, generator)

    def __repr__(self):
        return (f"MaskSampler(size={self.size}, shape={self.shape!r}, band_mode={self.band_mode!r}, width_px={self.width}, "
                f"ratio={self.ratio}, gap_px={self.gap}, arc={self.arc}, n_arcs={self.n_arcs}, r_in_px={self.r_in}, "
                f"r_out_px={self.r_out}, layout={self.layout!r}, patch_px={self.patch}, ratio_spread={self.ratio_spread})")
