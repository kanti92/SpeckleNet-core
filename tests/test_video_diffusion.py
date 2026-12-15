#! /usr/bin/env python

__author__ = "Omer Rochman, Carles Cantero Mitjans"

"""
    The video diffusion prior sampled under the visible pixels: the contract of a window model, the ends of
    the variance-preserving schedule, the preconditioned denoiser returning its input at t = 0, the prior
    loss that never looks at the mask, a projection that brings the denoised window closer to the visible
    pixels, a reproducible sampler whose draws differ between seeds, unconditional generation, training
    with the Trainer on windows of the synthetic cubes, the K-pass prediction of a cube, and the refusal of
    the test-time adaptation, which feeds single frames.
"""

import math

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from specklenet_core.data.build import DatasetBuilder
from specklenet_core.data.loader import WindowDataset
from specklenet_core.masking import MaskSampler
from specklenet_core.models import VideoDiffusion, build_model
from specklenet_core.synthetic import make_synthetic_cube
from specklenet_core.training import TrainConfig, Trainer, adapt
from specklenet_core.training.steps import reconstruction_loss

SIZE, T = 32, 4
TINY = dict(n_bands=2, n_context=2, window=T, hidden_channels=(8, 16), blocks_per_layer=(1, 1), time_emb=16,
            attn_head_dim=8, sample_steps=3)


def model(seed=0, **over):
    torch.manual_seed(seed)
    return build_model("video_diffusion", **{**TINY, **over})


@pytest.fixture(scope="module")
def window():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, T, 4, SIZE, SIZE, generator=g)                 # 2 bands + 2 context channels
    mask = MaskSampler(SIZE, width_px=4, gap_px=4).sample(2, 2, g)
    return x, mask


def test_registry_and_contract(window):
    x, mask = window
    m = model()
    assert isinstance(m, VideoDiffusion) and m.window_based and m.prior and not m.needs_ref
    out = m.predict_batch(x, mask)
    assert out.shape == (2, T, 2, SIZE, SIZE) and torch.isfinite(out).all() and not out.requires_grad
    px = m.predicted_mask(mask, T)
    assert px.shape == (2, T, 2, SIZE, SIZE) and torch.equal(px[:, 0], mask) and torch.equal(px[:, -1], mask)
    per_frame = torch.rand(2, T, 2, SIZE, SIZE) > 0.5
    assert torch.equal(m.predicted_mask(per_frame, T), per_frame)
    with pytest.raises(ValueError):
        m(x[:, 0], mask)                                                # a frame, not a window
    with pytest.raises(ValueError):
        model(hidden_channels=(8, 16, 32), blocks_per_layer=(1, 1, 1)).predict_batch(x[..., :20, :20], mask[..., :20, :20])


def test_schedule_ends():
    m = model(alpha_min=1e-3, sigma_min=1e-3)
    a0, s0 = m.schedule(torch.tensor(0.0))
    a1, s1 = m.schedule(torch.tensor(1.0))
    assert math.isclose(float(a0), 1.0) and math.isclose(float(s0), 1e-3, rel_tol=1e-3)
    assert math.isclose(float(a1), 1e-3, rel_tol=1e-4) and math.isclose(float(s1), 1.0, rel_tol=1e-4)


def test_denoiser_returns_its_input_at_no_noise(window):
    m = model().eval()
    x0 = window[0][:, :, :2].transpose(1, 2)
    with torch.no_grad():
        out = m.denoise(x0, torch.zeros(2), m._times(2, T, x0))
    assert float((out - x0).abs().max()) < 0.05 * float(x0.abs().max())   # c_skip -> 1, c_out -> sigma_min


def test_prior_loss_ignores_the_mask(window):
    x, mask = window
    m = model()
    target = x[:, :, :2]
    field = torch.ones(SIZE, SIZE, dtype=torch.bool)
    a, pred = reconstruction_loss(m, x, mask, target, field, generator=torch.Generator().manual_seed(3))
    b, _ = reconstruction_loss(m, x, ~mask, target, field, generator=torch.Generator().manual_seed(3))
    c = m.prior_loss(target, field, torch.Generator().manual_seed(3))
    assert pred is None and torch.isfinite(a) and float(a) == float(b) == float(c)
    a.backward()
    assert m.net.encoder[0].weight.grad is not None


def test_projection_moves_towards_the_visible_pixels(window):
    x, mask = window
    m = model(proj_lr=0.05, opt_steps=5).eval()
    y = x[:, :, :2].transpose(1, 2)
    vis = (~m.predicted_mask(mask, T)).transpose(1, 2).float()
    times = m._times(2, T, y)
    s = torch.full((2,), 0.3)
    xs = torch.randn_like(y)

    def err(state):
        with torch.no_grad():
            return float((((m.denoise(state, s, times) - y) * vis) ** 2).mean())

    assert err(m._project(xs, s, times, y, vis)) < err(xs)


def test_sampler_is_reproducible_and_draws_differ(window):
    x, mask = window
    m = model()
    m.reset_sampler()
    a = m.predict_batch(x, mask)
    m.reset_sampler()
    b = m.predict_batch(x, mask)
    m.reset_sampler(seed=1)
    c = m.predict_batch(x, mask)
    assert torch.equal(a, b) and not torch.allclose(a, c)
    gen = m.generate(3, SIZE, steps=2, generator=torch.Generator().manual_seed(0))
    assert gen.shape == (3, T, 2, SIZE, SIZE) and torch.isfinite(gen).all()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    cubes = [make_synthetic_cube(n_frames=12, size=SIZE, n_bands=2, seed=s, name=f"syn{s}") for s in range(3)]
    out = tmp_path_factory.mktemp("vdiff") / "ds.h5"
    DatasetBuilder(cleaner=None, context=True, max_frames=12, val_frac=0.34, test_frac=0.0, seed=0).build(cubes, out)
    return out


def test_trains_on_windows_and_learns(dataset, tmp_path):
    train = WindowDataset(dataset, "train", window=T, stride=2, context=True)
    valid = WindowDataset(dataset, "valid", window=T, stride=2, context=True)
    n_context = train[0]["x"].shape[1] - 2
    spec = {"name": "video_diffusion", **TINY, "n_context": n_context}
    torch.manual_seed(0)
    m = build_model(**spec)
    tl = DataLoader(train, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(0))
    vl = DataLoader(valid, batch_size=4, shuffle=False)
    cfg = TrainConfig(epochs=4, batch_size=4, lr=3e-3, warmup_epochs=0.0, schedule="cosine", grad_clip=1.0, seed=0,
                      checkpoint_dir=str(tmp_path / "run"))
    hist = Trainer(m, MaskSampler(SIZE, width_px=4, gap_px=4), tl, vl, cfg, device="cpu", model_spec=spec).fit()
    assert np.isfinite(hist["train_loss"]).all() and np.isfinite(hist["val_loss"]).all()
    assert hist["train_loss"][-1] < hist["train_loss"][0]


def test_predict_cube_and_no_adaptation():
    from specklenet_core.inference import predict_cube

    m = model(sample_steps=2)
    x = np.random.default_rng(0).normal(size=(4, 6, SIZE, SIZE)).astype(np.float32)   # 2 bands + 2 context
    s = MaskSampler(SIZE, width_px=4, gap_px=4, r_in_px=4, r_out_px=14)
    pred, cov = predict_cube(m, x, s, K=2, generator=torch.Generator().manual_seed(0))
    assert pred.shape == (2, 6, SIZE, SIZE) and np.isfinite(pred).all()
    assert cov[s.valid.numpy()].min() >= 1
    with pytest.raises(NotImplementedError):
        adapt(m, None, s, steps=1, device="cpu")
