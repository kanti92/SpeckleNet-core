#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The networks at tiny sizes on the synthetic cube: every model of the registry builds, runs a forward
    pass on CPU with a sampled mask and returns the contracted shape, is reproducible from a seed, and
    learns (the loss on the hidden pixels of a fixed batch decreases after a few steps); the time models
    accept reference frames and padded slots and ignore the content of a padded slot; the MAE takes
    pixel masks with a different count of hidden patches per sample; VideoMAE takes windows; the patch
    networks take 32-px patches with the centre disc hidden; the VAE returns (recon, mu, logvar).
"""

import numpy as np
import pytest
import torch

from specklenet_core.masking import MaskSampler, centre_disc_mask, pixel_to_token_mask, token_to_pixel_mask
from specklenet_core.models import MODELS, MaskedModel, build_model, default_kwargs

SIZE, N_REF, N_TAGS = 64, 2, 3
SMALL_UNET = dict(base_channels=8, depth=2, blocks_per_level=1)
SMALL_MAE = dict(patch=8, embed_dim=32, depth=1, heads=4, decoder_dim=32, decoder_depth=1, decoder_heads=4, grid=8)
TINY = {
    "unet": dict(**SMALL_UNET, bottleneck_attention=True, attention_grid=4),
    "unet_diffusion": dict(**SMALL_UNET, timesteps=100, sample_steps=3),
    "unet_frame_attention": dict(n_ref=N_REF, **SMALL_UNET),
    "unet_sym_attention": dict(n_ref=N_REF, **SMALL_UNET),
    "unet_convlstm": dict(n_ref=N_REF, **SMALL_UNET),
    "unet3d": dict(n_ref=N_REF, **SMALL_UNET),
    "mae": dict(**SMALL_MAE),
    "mae_cross": dict(n_ref=N_REF, ref_depth=1, **SMALL_MAE),
    "resnet_dilated": dict(width=8, n_blocks=2),
}
FRAME_MODELS = tuple(TINY)
TIME_MODELS = ("unet_frame_attention", "unet_sym_attention", "unet_convlstm", "unet3d", "mae_cross")


@pytest.fixture(scope="module")
def frames(clean_cube):
    """Normalised frames (T, C, H, W) with their context channels (median and std per band) and angles."""
    cube = clean_cube.cube.astype(np.float32)  # (C, T, H, W)
    cube = (cube - cube.mean(axis=(1, 2, 3), keepdims=True)) / cube.std(axis=(1, 2, 3), keepdims=True)
    x = torch.from_numpy(np.transpose(cube, (1, 0, 2, 3)))  # (T, C, H, W)
    ctx = torch.cat([x.median(dim=0).values, x.std(dim=0)], dim=0)  # (2C, H, W)
    return x, ctx, torch.from_numpy(clean_cube.angles.astype(np.float32))


def make_ref(x, angles, idx, offsets=(5, -5)):
    """Reference frames of frames ``idx``: the frames ``offsets`` away with the three tags of the data
    stage (rotation / 30 deg, time / 50 frames, slot filled)."""
    T = x.shape[0]
    slots = []
    for off in offsets:
        j = (idx + off) % T
        bands = x[j]
        B, _, H, W = bands.shape
        rot = ((angles[j] - angles[idx]) / 30.0)[:, None, None, None].expand(B, 1, H, W)
        dt = torch.full((B, 1, H, W), off / 50.0)
        filled = torch.ones(B, 1, H, W)
        slots.append(torch.cat([bands, rot, dt, filled], dim=1))
    return torch.stack(slots, dim=1)  # (B, n, C + 3, H, W)


@pytest.fixture(scope="module")
def batch(frames):
    x, ctx, angles = frames
    idx = torch.tensor([3, 10])
    g = torch.Generator().manual_seed(0)
    mask = MaskSampler(SIZE, width_px=4, gap_px=4).sample(2, 2, g)
    inp = torch.cat([x[idx], ctx[None].expand(2, -1, -1, -1)], dim=1)  # (B, 2 + 4, H, W)
    ref = make_ref(x, angles, idx)
    valid = torch.ones(2, N_REF, dtype=torch.bool)
    return dict(x=inp, mask=mask, ref=ref, valid=valid, target=x[idx])


def build(name, seed=0, **over):
    torch.manual_seed(seed)
    kw = dict(n_bands=2, n_context=4, **TINY[name])
    kw.update(over)
    return build_model(name, **kw)


def prediction(model, out):
    """The prediction of the frame itself, whatever the output convention."""
    return out[:, 0] if model.fills_all_frames else out


def hidden_loss(pred, target, mask):
    return ((pred - target) ** 2 * mask).sum() / mask.sum()


@pytest.mark.parametrize("name", FRAME_MODELS)
def test_builds_and_forward_shape(name, batch):
    model = build(name)
    assert isinstance(model, MaskedModel)
    out = model(batch["x"], batch["mask"], ref=batch["ref"], valid=batch["valid"])
    if model.fills_all_frames:
        assert out.shape == (2, N_REF + 1, 2, SIZE, SIZE)
    else:
        assert out.shape == (2, 2, SIZE, SIZE)
    assert torch.isfinite(out).all()
    assert model.needs_ref == (name in TIME_MODELS)
    assert not model.patch_based


@pytest.mark.parametrize("name", FRAME_MODELS)
def test_deterministic_with_seed(name, batch):
    a, b = build(name, seed=1).eval(), build(name, seed=1).eval()
    with torch.no_grad():
        oa = a(batch["x"], batch["mask"], ref=batch["ref"], valid=batch["valid"])
        ob = b(batch["x"], batch["mask"], ref=batch["ref"], valid=batch["valid"])
        if hasattr(a, "reset_sampler"):  # a diffusion model advances its sampler generator at every call
            a.reset_sampler()
        oa2 = a(batch["x"], batch["mask"], ref=batch["ref"], valid=batch["valid"])
    assert torch.equal(oa, ob) and torch.equal(oa, oa2)


@pytest.mark.parametrize("name", FRAME_MODELS)
def test_backprop_decreases_hidden_loss(name, batch):
    model = build(name).train()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    m = batch["mask"].float()
    losses = []
    for _ in range(8):
        out = prediction(model, model(batch["x"], batch["mask"], ref=batch["ref"], valid=batch["valid"]))
        loss = hidden_loss(out, batch["target"], m)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert all(np.isfinite(losses))
    assert losses[-1] < losses[0], f"{name}: loss did not decrease {losses[0]:.4f} -> {losses[-1]:.4f}"
    if not getattr(model, "denoising", False):  # the diffusion model fills with noise, not the token
        assert model.mask_token.grad is not None  # the token is learned


@pytest.mark.parametrize("name", TIME_MODELS)
def test_time_models_ignore_padded_slots(name, batch):
    model = build(name).eval()
    valid = torch.tensor([[True, False], [True, True]])
    ref_a = batch["ref"].clone()
    ref_b = batch["ref"].clone()
    ref_b[0, 1] = torch.randn_like(ref_b[0, 1])  # the padded slot of sample 0 changes content
    with torch.no_grad():
        oa = model(batch["x"], batch["mask"], ref=ref_a, valid=valid)
        ob = model(batch["x"], batch["mask"], ref=ref_b, valid=valid)
    if model.fills_all_frames:
        assert torch.allclose(oa[:, 0], ob[:, 0], atol=1e-5)  # the frame
        assert torch.allclose(oa[0, 1], ob[0, 1], atol=1e-5)  # the valid slot of sample 0
    else:
        assert torch.allclose(oa, ob, atol=1e-5)
    with pytest.raises(ValueError):
        model(batch["x"], batch["mask"])  # ref is required
    with pytest.raises(ValueError):
        model(batch["x"], batch["mask"], ref=batch["ref"][:, :1])


@pytest.mark.parametrize("name", ("unet_sym_attention", "unet_convlstm", "unet3d"))
def test_group_models_take_one_mask_per_frame(name, batch):
    model = build(name).eval()
    B, C, H, W = batch["mask"].shape
    masks = torch.zeros(B, N_REF + 1, C, H, W, dtype=torch.bool)
    masks[:, 0] = batch["mask"]  # only the frame is hidden, the reference frames stay visible
    with torch.no_grad():
        out = model(batch["x"], masks, ref=batch["ref"], valid=batch["valid"])
        shared = model(batch["x"], batch["mask"], ref=batch["ref"], valid=batch["valid"])
    assert out.shape == shared.shape == (B, N_REF + 1, C, H, W)
    assert not torch.allclose(out, shared)
    with pytest.raises(ValueError):
        model(batch["x"], masks[:, :2], ref=batch["ref"])


def test_group_model_all_slots_padded_runs(batch):
    model = build("unet_sym_attention").eval()
    valid = torch.zeros(2, N_REF, dtype=torch.bool)
    with torch.no_grad():
        out = model(batch["x"], batch["mask"], ref=batch["ref"], valid=valid)
    assert torch.isfinite(out).all()


def test_mae_accepts_pixel_masks_with_variable_hidden_counts(batch):
    model = build("mae").eval()
    s = MaskSampler(SIZE, width_px=4, gap_px=4)
    mask = batch["mask"].clone()
    mask[0] = s.valid  # sample 0: the whole field hidden; sample 1: three annuli
    with torch.no_grad():
        out = model(batch["x"], mask)
    assert out.shape == (2, 2, SIZE, SIZE) and torch.isfinite(out).all()
    # a (B, H, W) mask is used for every band; a frame that is not a multiple of the patch is refused
    with torch.no_grad():
        out2 = model(batch["x"], batch["mask"][:, 0])
    assert out2.shape == out.shape
    with pytest.raises(ValueError):
        model(batch["x"][..., :60, :60], batch["mask"][..., :60, :60])


def test_mae_cross_without_valid_and_with_all_padded(batch):
    model = build("mae_cross").eval()
    with torch.no_grad():
        a = model(batch["x"], batch["mask"], ref=batch["ref"])
        b = model(batch["x"], batch["mask"], ref=batch["ref"], valid=torch.zeros(2, N_REF, dtype=torch.bool))
    assert a.shape == b.shape == (2, 2, SIZE, SIZE) and torch.isfinite(b).all()


def test_videomae_window(frames):
    x, ctx, _ = frames
    torch.manual_seed(0)
    model = build_model("videomae", n_bands=2, n_context=4, window=4, tubelet=2, patch=8, embed_dim=32, depth=1, heads=4,
                        decoder_dim=32, decoder_depth=1, decoder_heads=4, grid=8)
    win = torch.stack([torch.cat([x[t], ctx], dim=0) for t in range(4)], dim=0)[None].repeat(2, 1, 1, 1, 1)
    g = torch.Generator().manual_seed(0)
    s = MaskSampler(SIZE, shape="grid", patch_px=8)
    mask = s.sample(2, 2, g)
    out = model(win, mask)
    assert out.shape == (2, 4, 2, SIZE, SIZE) and torch.isfinite(out).all()
    px = model.predicted_mask(mask, 4)
    assert px.shape == (2, 4, 2, SIZE, SIZE) and torch.equal(px[:, 0], px[:, 3])  # one tube pattern along the window
    assert (px[:, 0] | ~mask).all()  # whole tokens: a superset of the pixel mask (which is clipped to the field)
    assert torch.equal(px[:, 0], token_to_pixel_mask(pixel_to_token_mask(mask, 8), 8))
    per_frame = s.sample(8, 2, g).reshape(2, 4, 2, SIZE, SIZE)
    out2 = model(win, per_frame)
    assert out2.shape == out.shape
    px2 = model.predicted_mask(per_frame, 4)
    assert (px2 | ~per_frame).all()  # every hidden pixel lies in a hidden tubelet
    assert torch.equal(px2[:, 0], px2[:, 1])  # a tubelet spans two frames
    # learns
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    target = win[:, :, :2]
    losses = []
    for _ in range(6):
        pred = model(win, mask)
        loss = hidden_loss(pred, target, px.float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0]
    with pytest.raises(ValueError):
        model(win[:, 0], mask)


@pytest.mark.parametrize("name", ("unetpp", "construct"))
def test_patch_models_on_centre_disc(name):
    torch.manual_seed(0)
    model = build_model(name, n_bands=1, filters=4)
    assert model.patch_based and not model.needs_ref
    x = torch.randn(4, 1, 32, 32)
    x = torch.nn.functional.avg_pool2d(x, 5, stride=1, padding=2)  # smooth, so the centre is predictable
    mask = centre_disc_mask(32, 4)[None, None].expand(4, 1, -1, -1)
    out = model(x, mask)
    assert out.shape == (4, 1, 32, 32) and torch.isfinite(out).all()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(8):
        loss = hidden_loss(model(x, mask), x, mask.float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0]
    with pytest.raises(ValueError):
        model(x, mask[:, :, :16, :16])


def test_vae_returns_recon_mu_logvar():
    torch.manual_seed(0)
    vae = build_model("vae", n_bands=1, latent_dim=8, base_channels=8, hidden=32)
    x = torch.randn(4, 1, 32, 32)
    recon, mu, logvar = vae(x)
    assert recon.shape == (4, 1, 32, 32) and mu.shape == (4, 8) and logvar.shape == (4, 8)
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    assert torch.equal(vae(x, generator=g1)[0], vae(x, generator=g2)[0])
    vae.eval()
    with torch.no_grad():
        a, b = vae(x)[0], vae(x)[0]
    assert torch.equal(a, b)  # the mean at inference
    assert torch.equal(vae.predict_batch(x), a)
    with pytest.raises(ValueError):
        vae(torch.randn(2, 1, 16, 16))


def test_prepare_input_and_predict_batch(batch):
    model = build("unet")
    with torch.no_grad():
        model.mask_token.fill_(0.5)
    inp = model.prepare_input(batch["x"], batch["mask"])
    assert inp.shape == (2, 2 + 4 + 2, SIZE, SIZE)
    m = batch["mask"]
    assert torch.equal(inp[:, :2][m], torch.full((int(m.sum()),), 0.5))
    assert torch.equal(inp[:, :2][~m], batch["x"][:, :2][~m])
    assert torch.equal(inp[:, 2:6], batch["x"][:, 2:])
    assert torch.equal(inp[:, 6:], m.float())
    model.train()
    out = model.predict_batch(batch["x"], batch["mask"])
    assert model.training and out.shape == (2, 2, SIZE, SIZE) and not out.requires_grad
    with pytest.raises(ValueError):
        model(batch["x"][:, :5], batch["mask"])


def test_registry_and_default_kwargs():
    assert set(MODELS) >= {"unet", "unet_frame_attention", "unet_sym_attention", "unet_convlstm", "unet3d", "mae",
                           "mae_cross", "resnet_dilated", "unetpp", "construct", "videomae", "vae",
                           "unet_diffusion", "video_diffusion"}
    d = default_kwargs("unet")
    assert d["n_bands"] == 2 and d["base_channels"] == 32 and d["depth"] == 4
    d3 = default_kwargs("unet3d")
    assert d3["n_ref"] == 4 and d3["n_tags"] == 3 and "mix" not in d3 and "heads" not in d3
    assert "heads" in default_kwargs("unet_sym_attention")
    assert default_kwargs("mae")["patch"] == 8 and default_kwargs("videomae")["tubelet"] == 2
    with pytest.raises(KeyError):
        build_model("resnet")
    with pytest.raises(KeyError):
        default_kwargs("resnet")


def test_parameter_counts_at_default_sizes():
    counts = {}
    for name in MODELS:
        torch.manual_seed(0)
        model = build_model(name)
        counts[name] = model.count_parameters()
        print(f"{name:22s} {counts[name] / 1e6:8.2f} M parameters")
    assert all(c > 1e5 for c in counts.values())
    assert counts["unet_frame_attention"] > counts["unet"]
    assert counts["mae_cross"] > counts["mae"]
