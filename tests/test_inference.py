#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The inference stage on the synthetic cube: the K-pass prediction returns the contracted shapes with
    full coverage of the working field, is reproducible from a generator and leaves the model as it was;
    an oracle model that returns the temporal mean of its batch gives exactly that mean, so the chain
    (residual, derotation, S/N) can be checked against the raw cube minus its median; the ridge gain
    shrinks a residual correlated with the prediction; derotation and collapse of the raw cube minus its
    median recovers the companion of the fixture; and the reference, window and patch families of models
    run for shape. Everything uses opencv derotation and single-process S/N maps for speed.
"""

import numpy as np
import pytest
import torch

from specklenet_core.data.context import cube_context, reference_frames
from specklenet_core.data.normalize import Normalizer
from specklenet_core.evaluation import companion_position
from specklenet_core.inference import (
    baseline_reduce,
    derotate_collapse,
    predict_cube,
    predict_patches,
    reduce,
    residual,
    ridge_gain,
    snr_map,
    tile_centres,
    working_annulus,
)
from specklenet_core.masking import MaskSampler
from specklenet_core.masking.shapes import annulus_field
from specklenet_core.models import MaskedModel, build_model

SIZE, R_IN, R_OUT = 64, 6, 31
SMALL_UNET = dict(base_channels=8, depth=2, blocks_per_level=1)
SMALL_MAE = dict(patch=8, embed_dim=32, depth=1, heads=4, decoder_dim=32, decoder_depth=1, decoder_heads=4, grid=8)


class MeanOracle(MaskedModel):
    """Returns the mean over the frames of the batch for every band: with the whole cube in one batch, the
    temporal mean of the cube, whatever is hidden."""

    def forward(self, x, mask, ref=None, valid=None):
        bands, _ = self.split(x)
        return bands.mean(dim=0, keepdim=True).expand_as(bands)


class ZeroOracle(MaskedModel):
    def forward(self, x, mask, ref=None, valid=None):
        return torch.zeros_like(self.split(x)[0])


@pytest.fixture(scope="module")
def normalizer(clean_cube):
    return Normalizer().fit([clean_cube])


@pytest.fixture(scope="module")
def x(cube, normalizer):
    """Normalised fixture cube with its five context channels, (2 + 5, T, H, W)."""
    norm = normalizer.transform(cube)
    return np.concatenate([norm.cube, cube_context(norm)], axis=0)


@pytest.fixture(scope="module")
def sampler():
    return MaskSampler(SIZE, width_px=4, gap_px=4, r_in_px=R_IN, r_out_px=R_OUT)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def at(img, yx):
    return float(img[int(round(yx[0])), int(round(yx[1]))])


# -- predict_cube, frame models -----------------------------------------------------------------------------

def test_predict_cube_shapes_and_coverage(x, sampler):
    torch.manual_seed(0)
    model = build_model("unet", n_bands=2, n_context=5, **SMALL_UNET)
    pred, cov = predict_cube(model, x, sampler, K=8, generator=gen())
    assert pred.shape == (2, 24, SIZE, SIZE) and pred.dtype == np.float32
    assert cov.shape == (SIZE, SIZE) and cov.dtype.kind == "i"
    field = sampler.valid.numpy()
    assert cov[field].min() >= 1
    assert (cov[~field] == 0).all() and (pred[:, :, ~field] == 0).all()  # nothing predicted outside the field
    assert np.isfinite(pred).all()
    assert model.training and next(model.parameters()).device.type == "cpu"  # left as it was


def test_predict_cube_deterministic_with_generator(x, sampler):
    torch.manual_seed(0)
    model = build_model("unet", n_bands=2, n_context=5, **SMALL_UNET)
    a, ca = predict_cube(model, x, sampler, K=6, generator=gen(3))
    b, cb = predict_cube(model, x, sampler, K=6, generator=gen(3))
    c, _ = predict_cube(model, x, sampler, K=6, generator=gen(3), batch_size=5)
    d, _ = predict_cube(model, x, sampler, K=6, generator=gen(4))
    assert np.array_equal(a, b) and np.array_equal(ca, cb)
    assert np.allclose(a, c, atol=1e-4)  # the batch size only changes the rounding
    assert not np.allclose(a, d)  # other strata offsets, other prediction


def test_predict_cube_min_coverage_adds_passes(x, sampler):
    model = ZeroOracle(2, 5)
    _, cov = predict_cube(model, x, sampler, K=2, generator=gen(), min_coverage=1)
    assert cov[sampler.valid.numpy()].min() >= 1  # two passes of 4-px annuli cannot cover 25 px: passes were added
    _, cov3 = predict_cube(model, x, sampler, K=8, generator=gen(), min_coverage=3)
    assert cov3[sampler.valid.numpy()].min() >= 3


def test_predict_cube_rejects_wrong_channels(x, sampler):
    model = ZeroOracle(2, 5)
    with pytest.raises(ValueError):
        predict_cube(model, x[:6], sampler, K=4, generator=gen())
    with pytest.raises(ValueError):
        predict_cube(model, x[:, 0], sampler, K=4, generator=gen())


def test_mean_oracle_gives_temporal_mean(x, sampler):
    pred, cov = predict_cube(MeanOracle(2, 5), x, sampler, K=8, generator=gen())
    field = sampler.valid.numpy()
    mean = np.broadcast_to(x[:2].mean(axis=1, keepdims=True), pred.shape)
    assert np.allclose(pred[:, :, field], mean[:, :, field], atol=1e-5)


# -- residual, ridge gain, derotation, S/N ------------------------------------------------------------------

def test_residual_zero_outside_annulus_and_ridge_shrinks(cube):
    rng = np.random.default_rng(0)
    pred = rng.normal(size=cube.cube.shape).astype(np.float32)
    raw = (1.4 * pred + 0.1 * rng.normal(size=cube.cube.shape)).astype(np.float32)  # residual correlated with pred
    r0 = residual(raw, pred, r_in_px=R_IN, r_out_px=R_OUT)
    r1, beta = residual(raw, pred, gain="ridge", alpha=0.1, r_in_px=R_IN, r_out_px=R_OUT, return_gain=True)
    field = working_annulus(raw.shape, R_IN, R_OUT)
    assert r0.shape == r1.shape == cube.cube.shape and r0.dtype == np.float32
    assert (r0[:, :, ~field] == 0).all() and (r1[:, :, ~field] == 0).all()
    assert np.allclose(r0[:, :, field], (raw - pred)[:, :, field])
    assert np.std(r1[:, :, field]) < 0.5 * np.std(r0[:, :, field])
    assert beta.shape == (2, SIZE, SIZE) and abs(np.median(beta[:, field]) - 0.4) < 0.05  # the true gain
    assert np.allclose(ridge_gain(pred, raw, 0.1)[:, field], beta[:, field])
    with pytest.raises(ValueError):
        residual(raw, pred, gain="lasso")
    assert residual(cube, pred, r_in_px=R_IN, r_out_px=R_OUT).shape == cube.cube.shape  # an ADICube is accepted


def test_derotate_collapse_recovers_companion(cube):
    res = cube.cube - np.median(cube.cube, axis=1, keepdims=True)
    final = derotate_collapse(res, cube.angles, imlib="opencv")
    assert final.shape == (2, SIZE, SIZE) and np.isfinite(final).all()
    one = derotate_collapse(res[0], cube.angles, imlib="opencv")
    assert one.shape == (SIZE, SIZE) and np.allclose(one, final[0])
    snr = snr_map(final, cube.fwhm, R_IN, R_OUT)
    pos = companion_position(cube, 300, 40)
    field = working_annulus(final.shape, R_IN, R_OUT)
    assert snr.shape == final.shape and (snr[:, ~field] == 0).all()
    assert at(snr[0], pos) > 4 and at(snr[1], pos) > 4
    peak = np.unravel_index(np.argmax(snr[0]), snr[0].shape)
    assert np.hypot(peak[0] - pos[0], peak[1] - pos[1]) < cube.fwhm
    approx = snr_map(final[0], cube.fwhm, R_IN, R_OUT, exclude_candidate=False)
    assert approx.shape == (SIZE, SIZE) and at(approx, pos) > 3
    with pytest.raises(ValueError):
        derotate_collapse(res, cube.angles[:-1])


# -- the whole chain ----------------------------------------------------------------------------------------

def test_reduce_with_oracle_matches_manual_chain(cube, normalizer, sampler):
    out = reduce(MeanOracle(2, 5), cube, normalizer, sampler, K=8, imlib="opencv", generator=gen())
    assert set(out) >= {"pred", "residual", "final", "snr", "coverage", "gain"}
    assert out["pred"].shape == out["residual"].shape == cube.cube.shape
    assert out["final"].shape == out["snr"].shape == (2, SIZE, SIZE)
    assert out["coverage"][sampler.valid.numpy()].min() >= 1
    # the oracle predicts the mean of the normalised cube: the residual is the raw cube minus its inverse
    norm = normalizer.transform(cube)
    expected = normalizer.inverse(np.broadcast_to(norm.cube.mean(axis=1, keepdims=True), cube.cube.shape).copy())
    # the masks are centred on (H - 1) / 2 and VIP's annulus on H // 2: the pixels of the annulus that no
    # pass hid carry no prediction and are zero in the residual, so the comparison runs on the covered ones
    field = working_annulus(cube.cube.shape, R_IN, R_OUT) & (out["coverage"] > 0)
    assert np.allclose(out["pred"][:, :, field], expected[:, :, field], rtol=1e-3, atol=1e-2)
    assert (out["residual"][:, :, ~field] == 0).all()
    expected[:, :, ~field] = 0
    manual = derotate_collapse(residual(cube, expected, r_in_px=R_IN, r_out_px=R_OUT) * field, cube.angles,
                               imlib="opencv")
    assert np.allclose(out["final"], manual, atol=1e-2 * np.abs(manual).max())
    assert at(out["snr"][0], companion_position(cube, 300, 40)) > 4


def test_reduce_checks_context_and_runs_without_snr(cube, normalizer, sampler):
    with pytest.raises(ValueError):
        reduce(MeanOracle(2, 5), cube, normalizer, sampler, K=4, context=False, imlib="opencv")
    out = reduce(MeanOracle(2, 0), cube, normalizer, sampler, K=4, context=False, imlib="opencv", snr=False,
                 gain="ridge")
    assert out["snr"] is None and out["final"].shape == (2, SIZE, SIZE) and out["gain"].shape == (2, SIZE, SIZE)


def test_baseline_reduce_dict_shape(cube):
    for algo, kw in (("median", {}), ("pca_annular", {"ncomp": 3}), ("pca", {"ncomp": 3})):
        out = baseline_reduce(cube, algo, imlib="opencv", snr=(algo == "median"), **kw)
        assert out["pred"] is None and out["coverage"] is None and out["algo"] == algo
        assert out["final"].shape == (2, SIZE, SIZE) and np.isfinite(out["final"]).all()
        assert (out["snr"] is None) == (algo != "median")
    assert baseline_reduce(cube, "median", imlib="opencv", snr=False)["residual"].shape == cube.cube.shape
    with pytest.raises(ValueError):
        baseline_reduce(cube, "loci")


# -- the other model families, for shape --------------------------------------------------------------------

@pytest.mark.parametrize("name", ("unet_frame_attention", "unet_sym_attention", "unet_convlstm", "unet3d"))
def test_predict_cube_reference_models(name, x, cube, normalizer, sampler):
    torch.manual_seed(0)
    model = build_model(name, n_bands=2, n_context=5, n_ref=2, **SMALL_UNET)
    ref, _ = reference_frames(normalizer.transform(cube), n=2)
    assert ref.shape == (24, 2, 5, SIZE, SIZE)
    pred, cov = predict_cube(model, x, sampler, K=3, ref=ref, generator=gen())
    assert pred.shape == (2, 24, SIZE, SIZE) and np.isfinite(pred).all() and cov[sampler.valid.numpy()].min() >= 1
    with pytest.raises(ValueError):
        predict_cube(model, x, sampler, K=3, generator=gen())  # ref is required


def test_reduce_builds_references_for_mae_cross(cube, normalizer, sampler):
    torch.manual_seed(0)
    model = build_model("mae_cross", n_bands=2, n_context=5, n_ref=2, ref_depth=1, **SMALL_MAE)
    out = reduce(model, cube, normalizer, sampler, K=3, reference=2, imlib="opencv", snr=False, generator=gen())
    assert out["final"].shape == (2, SIZE, SIZE) and np.isfinite(out["final"]).all()
    with pytest.raises(ValueError):
        reduce(model, cube, normalizer, sampler, K=3, reference=4, imlib="opencv", snr=False)  # 4 slots, 2-slot model


def test_predict_cube_videomae_windows(x):
    torch.manual_seed(0)
    model = build_model("videomae", n_bands=2, n_context=5, window=4, tubelet=2, **SMALL_MAE)
    grid = MaskSampler(SIZE, shape="grid", patch_px=8, ratio=0.5, r_in_px=R_IN, r_out_px=R_OUT)
    pred, cov = predict_cube(model, x, grid, K=4, generator=gen())
    assert pred.shape == (2, 24, SIZE, SIZE) and np.isfinite(pred).all()
    assert cov[grid.valid.numpy()].min() >= 1
    short, cov_short = predict_cube(model, x[:, :3], grid, K=2, generator=gen())  # shorter than the window
    assert short.shape == (2, 3, SIZE, SIZE) and cov_short[grid.valid.numpy()].min() >= 1


@pytest.mark.parametrize("name", ("unetpp", "construct"))
def test_predict_cube_patch_models(name, x):
    torch.manual_seed(0)
    model = build_model(name, n_bands=2, n_context=0, filters=4)
    disc = MaskSampler(SIZE, shape="disc", width_px=8, r_in_px=R_IN, r_out_px=R_OUT)
    pred, cov = predict_cube(model, x[:2], disc, patch=32, batch_size=64)
    field = annulus_field(SIZE, R_IN, R_OUT).numpy()
    assert pred.shape == (2, 24, SIZE, SIZE) and np.isfinite(pred).all() and cov[field].min() >= 1
    centres = tile_centres(field, 4.0)
    assert centres.ndim == 2 and centres.shape[1] == 2
    p2, count = predict_patches(model, x[:2, :2], centres[:5], patch=32, radius=4.0)
    assert p2.shape == (2, 2, SIZE, SIZE) and count.shape == p2.shape and count.max() >= 1
