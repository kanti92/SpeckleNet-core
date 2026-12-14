#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The region-aware diffusion U-Net: noise enters only the hidden pixels, the training step noises the
    clean target and not the input (an injected companion under the mask never reaches the network), the
    last step of the schedule is pure noise, one sampler step is one pass from pure noise, the sampler is
    reproducible and its fills differ from each other, ``t_group`` shares the step inside a group, and the
    model trains end to end with the Trainer and adapts with the test-time adaptation.
"""

import numpy as np
import pytest
import torch

from specklenet_core.data import DatasetBuilder, FrameDataset, Normalizer, make_loader
from specklenet_core.masking import MaskSampler
from specklenet_core.models import DiffusionUNet, build_model
from specklenet_core.synthetic import make_synthetic_cube
from specklenet_core.training import TrainConfig, Trainer, adapt
from specklenet_core.training.steps import reconstruction_loss

SIZE = 48
TINY = dict(n_bands=2, n_context=2, base_channels=8, depth=2, blocks_per_level=1, timesteps=100, sample_steps=3)


def model(seed=0, **over):
    torch.manual_seed(seed)
    return build_model("unet_diffusion", **{**TINY, **over})


@pytest.fixture(scope="module")
def batch():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 4, SIZE, SIZE, generator=g)                       # 2 bands + 2 context channels
    mask = MaskSampler(SIZE, width_px=4, gap_px=4).sample(4, 2, g)
    return x, mask


def test_registry_and_contract(batch):
    x, mask = batch
    m = model()
    assert isinstance(m, DiffusionUNet) and m.denoising and not m.needs_ref and not m.fills_all_frames
    assert m.train()(x, mask).shape == (4, 2, SIZE, SIZE)
    assert m.eval()(x, mask).shape == (4, 2, SIZE, SIZE)


def test_last_step_is_pure_noise_and_first_is_clean():
    m = model(timesteps=1000)
    assert float(m.abar[-1]) < 1e-3 and float(m.abar[0]) > 0.999


def test_noise_only_in_the_hidden_pixels(batch):
    x, mask = batch
    m = model().eval()
    noisy = torch.randn(4, 2, SIZE, SIZE)
    level = torch.full((4,), 0.5)
    a = m.denoise(x, mask, noisy, level)
    other = torch.where(mask, noisy, torch.randn_like(noisy))           # only the visible values change
    b = m.denoise(x, mask, other, level)
    assert torch.equal(a, b)


def test_training_step_noises_the_target_not_the_input(batch):
    x, mask = batch
    m = model().train()
    target = x[:, :2].clone()
    with_companion = x.clone()
    with_companion[:, :2] += 50.0 * mask                                  # something bright under the mask
    a = m(x, mask, target=target, generator=torch.Generator().manual_seed(1))
    b = m(with_companion, mask, target=target, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a, b)
    loss, pred = reconstruction_loss(m, with_companion, mask, target)     # the training step passes the target
    assert torch.isfinite(loss) and pred.shape == (4, 2, SIZE, SIZE)


def test_one_step_is_one_pass_from_pure_noise(batch):
    x, mask = batch
    m = model().eval()
    with torch.no_grad():
        one = m.sample(x, mask, steps=1, generator=torch.Generator().manual_seed(3))
        eps = torch.randn(x[:, :2].shape, generator=torch.Generator().manual_seed(3))
        ref = m.denoise(x, mask, eps, (1.0 - m.abar[-1]).expand(4))
    assert torch.allclose(one, ref)


def test_sampler_reproducible_and_samples_differ(batch):
    x, mask = batch
    m = model(samples=3).eval()
    with torch.no_grad():
        m.reset_sampler()
        a, b = m(x, mask), m(x, mask)                                     # the generator advances
        m.reset_sampler()
        a2 = m(x, mask)                                                   # rewound: the same prediction
        fills = m.sample(x, mask, return_samples=True, generator=torch.Generator().manual_seed(4))
        mean = m.sample(x, mask, generator=torch.Generator().manual_seed(4))
        stoch = m.sample(x, mask, eta=1.0)
    assert torch.equal(a, a2) and not torch.equal(a, b)
    assert torch.allclose(mean, fills.mean(dim=0)) and fills.shape == (3, 4, 2, SIZE, SIZE)
    hidden = mask.expand_as(fills[0])
    assert (fills[0] - fills[1])[hidden].abs().max() > 0                 # independent first noises
    assert torch.isfinite(stoch).all()


def test_t_group_shares_the_step(batch, monkeypatch):
    x, mask = batch
    m = model(t_group=2).train()
    seen = {}

    def spy(x0, t, generator=None):
        seen["t"] = t.clone()
        return DiffusionUNet.add_noise(m, x0, t, generator)

    monkeypatch.setattr(m, "add_noise", spy)
    m(x, mask, generator=torch.Generator().manual_seed(0))
    t = seen["t"]
    assert t[0] == t[1] and t[2] == t[3]


def test_trains_with_the_trainer_and_adapts(tmp_path):
    cubes = [make_synthetic_cube(n_frames=12, size=SIZE, n_bands=2, seed=s, name=f"syn{s}") for s in range(3)]
    path = tmp_path / "ds.h5"
    DatasetBuilder(cleaner=None, context=True, max_frames=12, val_frac=0.34, test_frac=0.0, seed=0).build(cubes, path)
    train, valid = FrameDataset(path, "train"), FrameDataset(path, "valid")
    n_context = train[0]["x"].shape[0] - 2
    spec = {"name": "unet_diffusion", **{**TINY, "n_context": n_context}}
    torch.manual_seed(0)
    net = build_model(**spec)
    sampler = MaskSampler(SIZE, width_px=4, gap_px=4)
    cfg = TrainConfig(epochs=3, batch_size=8, lr=3e-3, warmup_epochs=0.0, schedule="cosine", seed=0,
                      checkpoint_dir=str(tmp_path / "run"))
    loaders = make_loader(train, 8, shuffle=True, generator=torch.Generator().manual_seed(0)), make_loader(valid, 8, shuffle=False)
    hist = Trainer(net, sampler, *loaders, cfg, device="cpu", model_spec=spec).fit()
    assert all(np.isfinite(hist["train_loss"])) and all(np.isfinite(hist["val_loss"]))
    cube = Normalizer().fit(cubes).transform(make_synthetic_cube(n_frames=12, size=SIZE, n_bands=2, seed=9))
    _, traj = adapt(net, cube, sampler, params="all", steps=3, lr=1e-4, eval_every=3,
                    generator=torch.Generator().manual_seed(0), device="cpu")
    assert np.isfinite(traj["loss"].iloc[1:]).all()


def test_inference_rewinds_the_sampler_so_a_prediction_repeats():
    from specklenet_core.inference.predict import predict_cube

    x = np.random.default_rng(0).standard_normal((4, 6, SIZE, SIZE)).astype(np.float32)
    s = MaskSampler(SIZE, width_px=4, gap_px=4)
    m = model().eval()
    a, _ = predict_cube(m, x, s, K=6, batch_size=4, generator=torch.Generator().manual_seed(0))
    b, _ = predict_cube(m, x, s, K=6, batch_size=4, generator=torch.Generator().manual_seed(0))
    assert np.array_equal(a, b)


def test_training_noise_comes_from_the_given_generator(batch):
    x, mask = batch
    m = model().train()
    a = m(x, mask, generator=torch.Generator().manual_seed(2))
    torch.manual_seed(123)                                                # the global state plays no role
    b = m(x, mask, generator=torch.Generator().manual_seed(2))
    assert torch.equal(a, b)
