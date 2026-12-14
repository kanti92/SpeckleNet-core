#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The masks: shape and type, nothing hidden outside the working field, the hidden fraction near the
    requested ratio, disjoint bands in the complementary mode, every valid pixel covered by the
    stratified inference passes, reproducible draws from a generator, and the token and tube masks of
    the transformer models consistent with the pixel masks.
"""

import pytest
import torch

from specklenet_core.masking import (
    SHAPES,
    MaskSampler,
    centre_disc_mask,
    coverage,
    pixel_to_token_mask,
    token_to_pixel_mask,
    tube_mask,
)

SIZE = 64
# width 4 with a 25-px radial range: three annuli, 12 / 25 = 0.48 of the range, close to the ratio 0.5
KW = {"annulus": dict(width_px=4, gap_px=4), "arc": dict(width_px=4, gap_px=4, arc=0.5), "wedge": dict(arc=0.25),
      "grid": dict(patch_px=8), "disc": dict(width_px=8),
      "freeform": dict(width_px=4)}
MODES = ("shared", "independent", "complementary", "band")


def sampler(shape, mode="shared", **over):
    kw = dict(KW[shape])
    kw.update(over)
    return MaskSampler(SIZE, shape=shape, band_mode=mode, **kw)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("mode", MODES)
def test_sample_shape_dtype_and_valid(shape, mode):
    s = sampler(shape, mode)
    m = s.sample(6, 2, gen())
    assert m.shape == (6, 2, SIZE, SIZE) and m.dtype == torch.bool
    assert not (m & ~s.valid).any(), "a pixel outside the working field was hidden"
    assert m.any(), "nothing hidden"
    if mode == "band":
        hidden_bands = m.flatten(2).any(dim=2)
        assert (hidden_bands.sum(dim=1) == 1).all(), "the band mode hides exactly one band"


@pytest.mark.parametrize("shape, expected, tol", [("annulus", 0.48, 0.08), ("arc", 0.24, 0.08), ("wedge", 0.25, 0.06),
                                                  ("grid", 0.5, 0.06),
                                                  ("freeform", 0.5, 0.06)])
def test_hidden_fraction_near_ratio(shape, expected, tol):
    s = sampler(shape, "shared")
    m = s.sample(64, 2, gen(1))
    frac = float((m[:, 0] & s.valid).sum()) / float(s.valid.sum() * 64)
    assert abs(frac - expected) < tol, f"{shape}: hidden fraction {frac:.3f}, expected {expected}"


@pytest.mark.parametrize("shape", ("annulus", "arc", "wedge", "grid", "freeform"))
def test_complementary_bands_are_disjoint(shape):
    s = sampler(shape, "complementary")
    m = s.sample(16, 2, gen(2))
    assert not (m[:, 0] & m[:, 1]).any()
    assert m[:, 0].any() and m[:, 1].any()
    # both bands hide about the same amount over the batch
    f0, f1 = float(m[:, 0].sum()), float(m[:, 1].sum())
    assert abs(f0 - f1) / max(f0, f1) < 0.25


@pytest.mark.parametrize("shape", ("annulus", "arc", "wedge", "grid", "freeform"))
def test_independent_bands_differ(shape):
    m = sampler(shape, "independent").sample(8, 2, gen(3))
    assert (m[:, 0] != m[:, 1]).any()


@pytest.mark.parametrize("shape", ("annulus", "arc", "wedge", "grid", "disc", "freeform"))
@pytest.mark.parametrize("mode", ("shared", "independent", "complementary"))
def test_strata_cover_every_valid_pixel(shape, mode):
    s = sampler(shape, mode)
    st = s.strata(8, 2, gen(4))
    assert st.shape == (8, 2, SIZE, SIZE) and st.dtype == torch.bool
    assert not (st & ~s.valid).any()
    cov = coverage(st)  # minimum over the bands
    assert cov.shape == (SIZE, SIZE)
    assert int(((cov == 0) & s.valid).sum()) == 0, f"{shape}/{mode}: pixels of the field never hidden"
    if mode == "complementary" and shape != "disc":  # the disc is the same in every band whatever the mode
        assert not (st[:, 0] & st[:, 1]).any()


def test_strata_band_mode_alternates_bands():
    s = sampler("annulus", "band")
    st = s.strata(4, 2, gen())
    assert (st[0, 0] == s.valid).all() and not st[0, 1].any()
    assert (st[1, 1] == s.valid).all() and not st[1, 0].any()
    assert (coverage(st, per_band=True)[:, s.valid] == 2).all()


def test_strata_leftover_passes_and_single_band():
    s = sampler("arc")  # K_a = 2 angular strata; 7 passes = 3 x 2 + one extra random pass
    st = s.strata(7, 1, gen())
    assert st.shape == (7, 1, SIZE, SIZE)
    assert not (st & ~s.valid).any()


def test_generator_makes_draws_reproducible():
    s = sampler("arc", "independent")
    a, b = s.sample(4, 2, gen(7)), s.sample(4, 2, gen(7))
    assert torch.equal(a, b)
    assert not torch.equal(a, s.sample(4, 2, gen(8)))
    assert torch.equal(s.strata(6, 2, gen(7)), s.strata(6, 2, gen(7)))


def test_ordered_layout_and_mixed_mode():
    s = sampler("annulus", "mixed", layout="ordered", band_probs={"shared": 0.7, "complementary": 0.3})
    g = gen(0)
    for _ in range(4):
        m = s.sample(5, 2, g)
        assert m.shape == (5, 2, SIZE, SIZE) and not (m & ~s.valid).any()
    st = s.strata(8, 2, g)  # the most probable mode, shared, cyclic whatever the training layout
    assert torch.equal(st[:, 0], st[:, 1])


def test_disc_sampler_hides_the_centre_disc():
    s = sampler("disc")
    assert torch.equal(s.valid, centre_disc_mask(SIZE, 4))
    m = s.sample(3, 1)
    assert torch.equal(m[0, 0], s.valid)
    c = (SIZE - 1) / 2
    assert m[0, 0, int(c), int(c)] and not m[0, 0, 0, 0]


def test_centre_disc_mask():
    from specklenet_core.data.patches import centre_disc_mask as data_disc

    d = centre_disc_mask(32, 5)
    assert d.shape == (32, 32) and d.dtype == torch.bool
    assert d[16, 16] and d[15, 15] and not d[0, 0]
    assert torch.equal(d, d.T)  # symmetric about the diagonal, centred on VIP's (16, 16)
    # the same disc as the data stage, for even and odd sizes
    for size in (32, 33):
        assert torch.equal(centre_disc_mask(size, 5), torch.from_numpy(data_disc(size, 5)))


def test_valid_field_is_the_annulus():
    s = sampler("annulus", r_in_px=6, r_out_px=20)
    c = (SIZE - 1) / 2
    assert not s.valid[int(c), int(c)]
    assert s.valid[int(c), int(c) + 10] and not s.valid[int(c), int(c) + 25]


def test_errors():
    with pytest.raises(ValueError):
        MaskSampler(SIZE, shape="square")
    with pytest.raises(ValueError):
        MaskSampler(SIZE, band_mode="both")
    with pytest.raises(ValueError):
        MaskSampler(SIZE, layout="random")
    with pytest.raises(ValueError):
        MaskSampler(SIZE, band_mode="complementary").sample(2, 3)
    with pytest.raises(ValueError):
        MaskSampler(SIZE, band_mode="independent").sample(2, 1)


def test_pixel_to_token_mask_and_back():
    s = sampler("annulus")
    m = s.sample(3, 2, gen())
    tok = pixel_to_token_mask(m, 8)
    assert tok.shape == (3, 2, 8, 8) and tok.dtype == torch.bool
    manual = m.reshape(3, 2, 8, 8, 8, 8).any(dim=5).any(dim=3)
    assert torch.equal(tok, manual)
    back = token_to_pixel_mask(tok, 8)
    assert back.shape == m.shape
    assert (back | ~m).all(), "a hidden pixel must lie in a hidden token"
    with pytest.raises(ValueError):
        pixel_to_token_mask(m, 12)


def test_tube_mask_from_spatial_pattern_and_from_frames():
    s = sampler("grid")
    m = s.sample(2, 2, gen())
    tube = tube_mask(m, 8, 2, 6)
    assert tube.shape == (2, 2, 3, 8, 8) and tube.dtype == torch.bool
    assert torch.equal(tube[:, :, 0], pixel_to_token_mask(m, 8))
    assert torch.equal(tube[:, :, 0], tube[:, :, 2])
    frames = s.sample(12, 2, gen(1)).reshape(2, 6, 2, SIZE, SIZE)
    tube2 = tube_mask(frames, 8, 2, 6)
    assert tube2.shape == (2, 2, 3, 8, 8)
    t0 = pixel_to_token_mask(frames[:, 0], 8) | pixel_to_token_mask(frames[:, 1], 8)
    assert torch.equal(tube2[:, :, 0], t0)
    with pytest.raises(ValueError):
        tube_mask(m, 8, 4, 6)


def test_coverage_counts():
    s = sampler("annulus")
    st = s.strata(5, 2, gen())
    per_band = coverage(st, per_band=True)
    assert per_band.shape == (2, SIZE, SIZE) and per_band.dtype == torch.int64
    assert torch.equal(per_band[0], st[:, 0].long().sum(dim=0))
    assert torch.equal(coverage(st), per_band.amin(dim=0))
    assert torch.equal(coverage(st[:, 0]), per_band[0])


def test_freeform_masks_change_and_are_reproducible():
    s = sampler("freeform")
    a, b = s.sample(4, 2, gen(5)), s.sample(4, 2, gen(5))
    assert torch.equal(a, b)
    assert not torch.equal(a[0], a[1]), "every draw is a new mask"
    frac = (a[:, 0] & s.valid).flatten(1).sum(1).float() / float(s.valid.sum())
    assert ((frac >= 0.35 - 1e-6) & (frac < 0.9)).all(), f"hidden fractions {frac.tolist()}"
    assert torch.equal(s.strata(6, 2, gen(5)), s.strata(6, 2, gen(5)))


def test_freeform_rebuilds_from_its_kwargs_and_checks_its_ratio():
    from specklenet_core.training.trainer import sampler_kwargs

    s = sampler("freeform", ratio=0.4, ratio_spread=0.1)
    t = MaskSampler(**sampler_kwargs(s))
    assert t.shape == "freeform" and t.ratio_spread == 0.1
    assert torch.equal(s.sample(2, 2, gen(9)), t.sample(2, 2, gen(9)))
    with pytest.raises(ValueError):
        MaskSampler(SIZE, shape="freeform", ratio=0.1, ratio_spread=0.2)
