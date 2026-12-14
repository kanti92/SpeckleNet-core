#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The trainer on a tiny dataset built from synthetic cubes: the U-Net learns and leaves the contracted
    files, the validation loss is the same at every call (fixed masks), a run interrupted and resumed is
    the uninterrupted run, the temporal and flux terms run with their ramps, mixed precision does not break
    on the CPU, and every model family of the registry trains for an epoch through the flags of the model
    contract (reference frames, every frame of a group, windows, patches, the denoising VAE).
"""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from specklenet_core.data.build import DatasetBuilder
from specklenet_core.data.loader import FrameDataset, PatchDataset, WindowDataset, make_loader
from specklenet_core.masking import MaskSampler
from specklenet_core.models import build_model
from specklenet_core.synthetic import make_synthetic_cube
from specklenet_core.training import (LRSchedule, TrainConfig, Trainer, augment_batch, cosine_lr, inject_companions,
                                      load_checkpoint, read_json)

SIZE, N_FRAMES = 48, 16
SMALL = dict(base_channels=8, depth=2, blocks_per_level=1)
SMALL_MAE = dict(patch=8, embed_dim=32, depth=1, heads=4, decoder_dim=32, decoder_depth=1, decoder_heads=4, grid=6)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    cubes = [make_synthetic_cube(n_frames=N_FRAMES, size=SIZE, n_bands=2, seed=s, name=f"syn{s}") for s in range(3)]
    out = tmp_path_factory.mktemp("train") / "ds.h5"
    DatasetBuilder(cleaner=None, context=True, patches={"size": 32, "n_per_frame": 4, "r_in_fwhm": 1.0},
                   max_frames=N_FRAMES, val_frac=0.34, test_frac=0.0, seed=0).build(cubes, out)
    return out


def frame_loaders(path, batch=8, reference=None, seed=0):
    train = FrameDataset(path, "train", reference=reference)
    valid = FrameDataset(path, "valid", reference=reference)
    g = torch.Generator().manual_seed(seed)
    return make_loader(train, batch, shuffle=True, generator=g), make_loader(valid, batch, shuffle=False)


def build(name, **kwargs):
    """A tiny model and the spec that rebuilds it."""
    torch.manual_seed(0)
    spec = {"name": name, **kwargs}
    return build_model(**spec), spec


def sampler():
    return MaskSampler(SIZE, width_px=4, gap_px=4)


def config(tmp_path, **over):
    base = dict(epochs=3, batch_size=8, lr=3e-3, warmup_epochs=0.0, schedule="cosine", grad_clip=5.0, seed=0,
                checkpoint_dir=str(tmp_path / "run"))
    base.update(over)
    return TrainConfig(**base)


# -- configuration and helpers ----------------------------------------------------------------------------

def test_config_defaults_merge_and_roundtrip():
    cfg = TrainConfig(temporal={"weight": 0.3}, flux={"weight": 0.1, "n_companions": 3})
    assert cfg.temporal["weight"] == 0.3 and cfg.temporal["seq_frames"] == 8 and cfg.temporal["where"] == "all"
    assert cfg.flux["n_companions"] == 3 and cfg.flux["frac"] == 0.5 and cfg.loss == {"kind": "huber", "delta": 1.0}
    again = TrainConfig.from_dict(cfg.to_dict())
    assert again == cfg
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"epochs": 1, "nope": 2})
    with pytest.raises(ValueError):
        TrainConfig(schedule="linear")
    with pytest.raises(ValueError):
        TrainConfig(loss={"kind": "cauchy"})


def test_schedule_cosine_and_plateau():
    assert cosine_lr(0, 1e-3, 1e-6, 10) == pytest.approx(1e-3)
    assert cosine_lr(10, 1e-3, 1e-6, 10) == pytest.approx(1e-6)
    assert cosine_lr(2, 1e-3, 1e-6, 10, warmup_epochs=2) == pytest.approx(1e-3)
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([p], lr=1e-3)
    sch = LRSchedule(opt, "cosine", 1e-3, 1e-6, epochs=4, warmup_steps=4, steps_per_epoch=4)
    assert sch.step_batch(0) and opt.param_groups[0]["lr"] == pytest.approx(0.25e-3)
    assert not sch.step_batch(4)
    sch.step_epoch(4)
    assert sch.current == pytest.approx(1e-6) and sch.reductions == 0            # the cosine is no reduction
    opt2 = torch.optim.SGD([p], lr=1e-3)
    plateau = LRSchedule(opt2, "plateau", 1e-3, 1e-6, epochs=10, plateau={"patience": 0, "factor": 0.5})
    plateau.step_epoch(1, 1.0)
    plateau.step_epoch(2, 1.0)
    plateau.step_epoch(3, 1.0)
    assert plateau.reductions == 2 and plateau.current == pytest.approx(0.25e-3)
    state = plateau.state_dict()
    fresh = LRSchedule(torch.optim.SGD([p], lr=1e-3), "plateau", 1e-3, 1e-6, epochs=10)
    fresh.load_state_dict(state)
    assert fresh.reductions == 2


def test_augment_batch_sequences_and_angles():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(8, 3, 16, 16, generator=g)
    ref = torch.randn(8, 2, 5, 16, 16, generator=g)
    ref[:, :, 2] = 1.0                                                           # a signed tag channel
    angles = torch.arange(8.0)
    xa, ra, aa = augment_batch(x, g, ref, angles, group=4, sign_channels=(2,))
    for s in range(2):
        seq = slice(4 * s, 4 * s + 4)
        mirrored = bool((aa[seq] == -angles[seq]).all()) if angles[seq].abs().sum() else None
        assert (aa[seq] == angles[seq]).all() or (aa[seq] == -angles[seq]).all()     # one draw per sequence
        if mirrored:
            assert torch.equal(ra[seq][:, :, 2], torch.full((4, 2, 16, 16), -1.0))
    assert torch.allclose(xa.abs().sum(), x.abs().sum())                         # a permutation of the pixels
    same, _, _ = augment_batch(x, g, flips=False, rot90=False)
    assert torch.equal(same, x)


def test_inject_companions_positions_and_target():
    g = torch.Generator().manual_seed(1)
    x = torch.zeros(6, 4, SIZE, SIZE)
    valid = sampler().valid
    out, pos = inject_companions(x, 2, 4.0, g, valid, sigma=[1.0, 2.0], n_companions=2, frac=0.5, snr=(5, 5))
    active = torch.isfinite(pos[..., 0])
    assert pos.shape == (6, 2, 2) and active.any() and not active.all()
    assert torch.equal(out[:, 2:], x[:, 2:])                                     # context channels untouched
    added = (out[:, :2] - x[:, :2]).abs().sum(dim=(1, 2, 3)) > 0
    assert torch.equal(added, active.any(dim=1))
    assert (out[:, :2][:, :, ~valid] == 0).all()                                 # nothing outside the field
    # every source sits at its position in both bands (the colour only scales the second one)
    for b, k in active.nonzero().tolist():
        yy, xx = pos[b, k].round().long().tolist()
        assert out[b, 0, yy, xx] > 0 and out[b, 1, yy, xx] > 0


# -- the U-Net end to end ----------------------------------------------------------------------------------

def test_unet_fits_and_writes_files(dataset, tmp_path):
    model, spec = build("unet", n_bands=2, n_context=5, **SMALL)
    tl, vl = frame_loaders(dataset)
    trainer = Trainer(model, sampler(), tl, vl, config(tmp_path, epochs=4), device="cpu", model_spec=spec)
    hist = trainer.fit()
    assert hist["epoch"] == [1, 2, 3, 4] and all(np.isfinite(hist["train_loss"]))
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    run = tmp_path / "run"
    for name in ("best.pt", "last.pt", "resume.pt", "history.json", "config.json"):
        assert (run / name).is_file()
    cfg = read_json(run / "config.json")
    assert cfg["model"] == spec and len(cfg["sigma"]) == 2 and cfg["bands"] == ["band0", "band1"]
    assert cfg["sampler"]["shape"] == "annulus" and cfg["normalizer"]["kind"] == "signed_log"
    assert cfg["channel_names"][:2] == ["band0", "band1"] and cfg["fwhm_px"] > 3
    assert MaskSampler(**cfg["sampler"]).valid.sum() == sampler().valid.sum()
    rebuilt = build_model(**cfg["model"])
    ck = load_checkpoint(run / "best.pt")
    rebuilt.load_state_dict(ck["model"])
    assert ck["epoch"] == read_json(run / "history.json")["best_epoch"] and ck["sigma"] == cfg["sigma"]
    h = read_json(run / "history.json")
    assert h["last_epoch"] == 4 and not h["stopped_by_budget"] and h["lr_reductions"] == 0
    assert hist["lr"][-1] == pytest.approx(1e-6)                                 # the cosine reached its floor


def test_validate_is_deterministic(dataset, tmp_path):
    model, spec = build("unet", n_bands=2, n_context=5, **SMALL)
    tl, vl = frame_loaders(dataset)
    trainer = Trainer(model, sampler(), tl, vl, config(tmp_path, epochs=1), device="cpu", model_spec=spec)
    trainer.sigma = np.ones(2, np.float32)
    a, b = trainer.validate(), trainer.validate()
    assert a == b and np.isfinite(a["val_loss"]) and "val_temporal" not in a


def test_resume_reproduces_uninterrupted_run(dataset, tmp_path):
    def run(folder, epochs, resume_from=None, seed=1):
        model, spec = build("unet", n_bands=2, n_context=5, **SMALL)
        tl, vl = frame_loaders(dataset, seed=seed)
        tr = Trainer(model, sampler(), tl, vl, config(tmp_path / folder, epochs=epochs, schedule="constant"), device="cpu",
                     model_spec=spec)
        if resume_from is not None:
            tr.resume(resume_from)
        return tr, tr.fit()

    tr_a, hist_a = run("A", 4)
    tr_b, hist_b = run("B", 2)
    assert hist_b["epoch"] == [1, 2] and hist_b["train_loss"] == hist_a["train_loss"][:2]
    tr_c, hist_c = run("B", 4, resume_from=tmp_path / "B" / "run" / "resume.pt")
    assert hist_c["epoch"] == [1, 2, 3, 4]
    assert np.allclose(hist_c["train_loss"], hist_a["train_loss"], rtol=1e-6, atol=1e-7)
    assert np.allclose(hist_c["val_loss"], hist_a["val_loss"], rtol=1e-6, atol=1e-7)
    for (k, va), vc in zip(tr_a.model.state_dict().items(), tr_c.model.state_dict().values()):
        assert torch.allclose(va, vc, rtol=1e-6, atol=1e-7), k
    assert read_json(tmp_path / "B" / "run" / "history.json")["last_epoch"] == 4


def test_temporal_loss_with_ramp(dataset, tmp_path):
    model, spec = build("unet", n_bands=2, n_context=5, **SMALL)
    tl, vl = frame_loaders(dataset)
    cfg = config(tmp_path, epochs=2, temporal={"weight": 0.5, "seq_frames": 4, "ramp_epochs": 2})
    trainer = Trainer(model, sampler(), tl, vl, cfg, device="cpu", model_spec=spec)
    assert trainer.train_loader is not tl and trainer.train_loader.batch_size % 4 == 0
    hist = trainer.fit()
    assert hist["temporal_weight"] == [0.25, 0.5]
    assert all(np.isfinite(hist["train_temporal"])) and all(np.isfinite(hist["val_temporal"]))
    assert hist["train_loss"][0] != hist["train_recon"][0]                       # the term entered the loss


def test_temporal_loss_shares_the_diffusion_step_per_sequence(dataset, tmp_path):
    model, spec = build("unet_diffusion", n_bands=2, n_context=5, timesteps=50, sample_steps=2, **SMALL)
    assert model.t_group == 1
    tl, vl = frame_loaders(dataset)
    cfg = config(tmp_path, epochs=1, temporal={"weight": 0.5, "seq_frames": 4, "ramp_epochs": 0})
    trainer = Trainer(model, sampler(), tl, vl, cfg, device="cpu", model_spec=spec)
    assert trainer.model.t_group == 4                                           # one noise step per sequence
    hist = trainer.fit()
    assert all(np.isfinite(hist["train_temporal"])) and all(np.isfinite(hist["train_loss"]))


def test_flux_loss_path(dataset, tmp_path):
    model, spec = build("unet", n_bands=2, n_context=5, **SMALL)
    tl, vl = frame_loaders(dataset)
    cfg = config(tmp_path, epochs=1, flux={"weight": 0.5, "n_companions": 2, "frac": 1.0, "snr": [5, 20]})
    hist = Trainer(model, sampler(), tl, vl, cfg, device="cpu", model_spec=spec).fit()
    assert hist["flux_weight"] == [0.5] and np.isfinite(hist["train_flux"][0]) and np.isfinite(hist["train_loss"][0])


def test_amp_flag_on_cpu(dataset, tmp_path):
    model, spec = build("unet", n_bands=2, n_context=5, **SMALL)
    tl, vl = frame_loaders(dataset)
    hist = Trainer(model, sampler(), tl, vl, config(tmp_path, epochs=1, amp=True), device="cpu", model_spec=spec).fit()
    assert np.isfinite(hist["train_loss"][0]) and np.isfinite(hist["val_loss"][0])


def test_time_budget_stops_cleanly(dataset, tmp_path):
    model, spec = build("unet", n_bands=2, n_context=5, **SMALL)
    tl, vl = frame_loaders(dataset)
    hist = Trainer(model, sampler(), tl, vl, config(tmp_path, epochs=50, time_budget_h=1e-9), device="cpu",
                   model_spec=spec).fit()
    assert hist["epoch"] == [1]
    h = read_json(tmp_path / "run" / "history.json")
    assert h["stopped_by_budget"] and h["last_epoch"] == 1 and (tmp_path / "run" / "resume.pt").is_file()


# -- the other families -------------------------------------------------------------------------------------

def test_frame_attention_trains_with_reference(dataset, tmp_path):
    model, spec = build("unet_frame_attention", n_bands=2, n_context=5, n_ref=2, **SMALL)
    tl, vl = frame_loaders(dataset, reference=2)
    hist = Trainer(model, sampler(), tl, vl, config(tmp_path, epochs=2), device="cpu", model_spec=spec).fit()
    assert len(hist["train_loss"]) == 2 and all(np.isfinite(hist["val_loss"]))
    assert read_json(tmp_path / "run" / "config.json")["reference"]["n"] == 2


def test_fills_all_frames_model_trains(dataset, tmp_path):
    model, spec = build("unet_sym_attention", n_bands=2, n_context=5, n_ref=2, **SMALL)
    assert model.fills_all_frames
    tl, vl = frame_loaders(dataset, reference=2)
    hist = Trainer(model, sampler(), tl, vl, config(tmp_path, epochs=1), device="cpu", model_spec=spec).fit()
    assert np.isfinite(hist["train_loss"][0]) and np.isfinite(hist["val_loss"][0])


def test_videomae_trains_on_windows(dataset, tmp_path):
    model, spec = build("videomae", n_bands=2, n_context=5, window=4, tubelet=2, **SMALL_MAE)
    train = WindowDataset(dataset, "train", window=4, stride=4, context=True)
    valid = WindowDataset(dataset, "valid", window=4, stride=4, context=True)
    g = torch.Generator().manual_seed(0)
    tl = DataLoader(train, batch_size=4, shuffle=True, generator=g)
    vl = DataLoader(valid, batch_size=4, shuffle=False)
    s = MaskSampler(SIZE, shape="grid", patch_px=8)
    hist = Trainer(model, s, tl, vl, config(tmp_path, epochs=1), device="cpu", model_spec=spec).fit()
    assert np.isfinite(hist["train_loss"][0]) and np.isfinite(hist["val_loss"][0])


@pytest.mark.parametrize("name", ("unetpp", "construct"))
def test_patch_models_train_on_patches(dataset, tmp_path, name):
    model, spec = build(name, n_bands=2, filters=4)
    train, valid = PatchDataset(dataset, "train"), PatchDataset(dataset, "valid")
    g = torch.Generator().manual_seed(0)
    tl, vl = make_loader(train, 16, shuffle=True, generator=g), make_loader(valid, 16, shuffle=False)
    s = MaskSampler(32, shape="disc", width_px=8)
    hist = Trainer(model, s, tl, vl, config(tmp_path, epochs=1), device="cpu", model_spec=spec).fit()
    assert np.isfinite(hist["train_loss"][0]) and np.isfinite(hist["val_loss"][0])
    assert len(read_json(tmp_path / "run" / "config.json")["sigma"]) == 2


def test_vae_trains_as_denoiser(dataset, tmp_path):
    model, spec = build("vae", n_bands=2, size=32, latent_dim=8, base_channels=8, hidden=32)
    train, valid = PatchDataset(dataset, "train"), PatchDataset(dataset, "valid")
    g = torch.Generator().manual_seed(0)
    tl, vl = make_loader(train, 16, shuffle=True, generator=g), make_loader(valid, 16, shuffle=False)
    cfg = config(tmp_path, epochs=2, denoise={"noise_sigma": 0.5, "beta": 0.1})
    trainer = Trainer(model, None, tl, vl, cfg, device="cpu", model_spec=spec)
    assert trainer.cfg.task == "denoise"
    hist = trainer.fit()
    assert len(hist["train_loss"]) == 2 and all(np.isfinite(hist["val_loss"]))
    assert trainer.validate() == trainer.validate()
    assert (tmp_path / "run" / "best.pt").is_file()
