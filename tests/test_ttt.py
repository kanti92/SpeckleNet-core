#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Test-time training on a synthetic cube: only the selected parameters move and the prior stays as it
    was, the trajectory carries the hold-out loss, the hold-out stop returns the weights of the best
    evaluation, the parameter groups are defined for every family of the registry, the models with
    reference frames adapt with references built on the fly, and the families that cannot be fed whole
    frames are refused with a clear error.
"""

import numpy as np
import pytest
import torch

from specklenet_core.data.normalize import Normalizer
from specklenet_core.losses import estimate_sigma
from specklenet_core.masking import MaskSampler
from specklenet_core.models import MODELS, build_model
from specklenet_core.synthetic import make_synthetic_cube
from specklenet_core.training import (adapt, cube_frames, evaluate_holdout, holdout_split, parameter_counts,
                                      select_parameters)

SIZE = 48
SMALL = dict(base_channels=8, depth=2, blocks_per_level=1)
SMALL_MAE = dict(patch=8, embed_dim=32, depth=1, heads=4, decoder_dim=32, decoder_depth=1, decoder_heads=4, grid=6)
TINY = {
    "unet": dict(n_bands=2, n_context=5, **SMALL),
    "unet_diffusion": dict(n_bands=2, n_context=5, timesteps=100, sample_steps=2, **SMALL),
    "unet_frame_attention": dict(n_bands=2, n_context=5, n_ref=2, **SMALL),
    "unet_sym_attention": dict(n_bands=2, n_context=5, n_ref=2, **SMALL),
    "unet_convlstm": dict(n_bands=2, n_context=5, n_ref=2, **SMALL),
    "unet3d": dict(n_bands=2, n_context=5, n_ref=2, **SMALL),
    "mae": dict(n_bands=2, n_context=5, **SMALL_MAE),
    "mae_cross": dict(n_bands=2, n_context=5, n_ref=2, ref_depth=1, **SMALL_MAE),
    "resnet_dilated": dict(n_bands=2, n_context=5, width=8, n_blocks=2),
    "unetpp": dict(n_bands=2, filters=4),
    "construct": dict(n_bands=2, filters=4),
    "videomae": dict(n_bands=2, n_context=5, window=4, tubelet=2, **SMALL_MAE),
    "video_diffusion": dict(n_bands=2, n_context=5, window=4, hidden_channels=(8, 16), blocks_per_layer=(1, 1),
                            time_emb=16, attn_head_dim=8),
    "vae": dict(n_bands=2, size=32, latent_dim=8, base_channels=8, hidden=32),
}


@pytest.fixture(scope="module")
def cube_norm():
    cube = make_synthetic_cube(n_frames=12, size=SIZE, n_bands=2, seed=5)
    return Normalizer().fit([cube]).transform(cube)


@pytest.fixture(scope="module")
def prior():
    torch.manual_seed(0)
    return build_model("unet", **TINY["unet"]).eval()


def sampler():
    return MaskSampler(SIZE, width_px=4, gap_px=4)


def names_of(model, params):
    ids = {id(p) for p in params}
    return {n for n, p in model.named_parameters() if id(p) in ids}


def test_adapt_norm_moves_only_the_selected_parameters(prior, cube_norm):
    before = {k: v.clone() for k, v in prior.state_dict().items()}
    selected = names_of(prior, select_parameters(prior, "norm"))
    m, traj = adapt(prior, cube_norm, sampler(), params="norm", steps=10, lr=1e-2, eval_every=5,
                    generator=torch.Generator().manual_seed(0), device="cpu")
    for k, v in prior.state_dict().items():
        assert torch.equal(v, before[k]), f"the prior changed at {k}"
    after = m.state_dict()
    changed = {k for k in after if not torch.equal(after[k], before[k])}
    assert changed and changed <= selected, changed - selected
    assert len(changed) > 0.5 * len(selected)
    assert not m.training and m is not prior
    assert list(traj.columns) == ["step", "loss", "lr", "grad_norm", "delta_norm", "holdout_loss"]
    assert len(traj) == 11 and traj["holdout_loss"].notna().sum() == 3 and traj["loss"].iloc[1:].notna().all()
    assert traj["delta_norm"].iloc[-1] > 0 and traj["lr"].iloc[1] == pytest.approx(1e-2)
    assert traj.attrs["n_params_adapted"] == sum(p.numel() for p in select_parameters(prior, "norm"))
    assert traj.attrs["n_holdout"] == 6 and traj.attrs["n_fit"] == 6 and traj.attrs["stopped_at"] == 10


def test_stop_holdout_returns_best_weights(prior, cube_norm):
    s = sampler()
    seed = 3
    m, traj = adapt(prior, cube_norm, s, params="all", steps=30, lr=5e-2, eval_every=5, stop="holdout", patience=1,
                    generator=torch.Generator().manual_seed(seed), device="cpu")
    g = torch.Generator().manual_seed(seed)
    fit_idx, hold_idx = holdout_split(cube_norm.n_frames, "half")
    masks = s.sample(len(hold_idx), 2, g)                                         # the first draw of the generator
    x = torch.as_tensor(cube_frames(cube_norm, 5))
    sigma = estimate_sigma(x[:, :2], s.valid.numpy())
    h = evaluate_holdout(m, x, hold_idx, masks, 32, s.valid, sigma)
    assert h == pytest.approx(traj.attrs["best_holdout_loss"], rel=1e-5)
    assert traj.attrs["best_holdout_loss"] == pytest.approx(traj["holdout_loss"].min())
    stop = traj.attrs["stop_step_holdout"]
    assert stop is None or (traj["step"].iloc[-1] == stop and stop <= 30)
    fixed_m, fixed = adapt(prior, cube_norm, s, params="all", steps=30, lr=5e-2, eval_every=5, stop="fixed", patience=1,
                           generator=torch.Generator().manual_seed(seed), device="cpu")
    assert fixed.attrs["stopped_at"] == 30 and len(fixed) == 31
    if stop is not None and stop < 30:
        assert fixed.attrs["stop_step_holdout"] == stop


def test_holdout_none_and_const_sgd_and_inject(prior, cube_norm):
    m, traj = adapt(prior, cube_norm, sampler(), params="last", steps=4, lr=1e-3, optimizer="sgd", schedule="const",
                    holdout=None, eval_every=2, inject=True, generator=torch.Generator().manual_seed(1), device="cpu")
    assert traj.attrs["n_fit"] == 12 and traj.attrs["n_holdout"] == 6
    assert (traj["lr"].iloc[1:] == 1e-3).all() and np.isfinite(traj["loss"].iloc[1:]).all()
    fit_idx, hold_idx = holdout_split(3, "half")
    assert list(fit_idx) == list(hold_idx) == [0, 1, 2]
    with pytest.raises(ValueError):
        holdout_split(12, "third")


@pytest.mark.parametrize("name", sorted(MODELS))
def test_select_parameters_counts_per_family(name):
    torch.manual_seed(0)
    model = build_model(name, **TINY[name])
    counts = parameter_counts(model)
    assert set(counts) == {"norm", "last", "decoder", "all"}
    assert all(c > 0 for c in counts.values()), counts
    assert counts["norm"] < counts["all"] and counts["last"] <= counts["decoder"] < counts["all"]
    last, dec = names_of(model, select_parameters(model, "last")), names_of(model, select_parameters(model, "decoder"))
    assert last <= dec
    with pytest.raises(ValueError):
        select_parameters(model, "encoder")


@pytest.mark.parametrize("name", ("unet_frame_attention", "unet_sym_attention", "mae_cross"))
def test_adapt_reference_models_build_their_references(name, cube_norm):
    torch.manual_seed(0)
    model = build_model(name, **TINY[name])
    m, traj = adapt(model, cube_norm, sampler(), params="norm", steps=3, lr=1e-3, eval_every=3,
                    generator=torch.Generator().manual_seed(0), device="cpu")
    assert np.isfinite(traj["loss"].iloc[1:]).all() and np.isfinite(traj["holdout_loss"].iloc[0])


@pytest.mark.parametrize("name", ("unetpp", "construct", "videomae", "video_diffusion", "vae"))
def test_adapt_refuses_the_families_it_cannot_feed(name, cube_norm):
    torch.manual_seed(0)
    model = build_model(name, **TINY[name])
    with pytest.raises(NotImplementedError):
        adapt(model, cube_norm, sampler(), steps=1, device="cpu")
    with pytest.raises(ValueError):
        adapt(build_model("unet", **TINY["unet"]), cube_norm, sampler(), steps=1, stop="never", device="cpu")
