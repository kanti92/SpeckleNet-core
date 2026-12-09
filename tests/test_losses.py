#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

import numpy as np
import torch
from vip_hci.preproc import cube_derotate
from vip_hci.var import frame_center

from specklenet_core.losses import (LossBalancer, derotate_torch, estimate_sigma, flux_loss, kl_warmup, masked_loss,
                                    temporal_variance_loss, vae_loss)


def _field(size):
    cy, cx = frame_center(np.zeros((size, size)))
    y, x = np.mgrid[:size, :size]
    r = np.hypot(y - cy, x - cx)
    return (cy, cx), torch.as_tensor(r, dtype=torch.float32), torch.as_tensor((r >= 6) & (r < size / 2 - 2))


def test_masked_loss_counts_hidden_pixels_only():
    g = torch.Generator().manual_seed(0)
    target = torch.randn(2, 2, 16, 16, generator=g)
    mask = torch.zeros(2, 2, 16, 16, dtype=torch.bool)
    mask[:, :, :8] = True
    pred = target.clone()
    pred[:, :, 8:] += 100                                   # visible pixels, must not count
    assert float(masked_loss(pred, target, mask)) == 0.0
    pred = target + 1.0                                      # 1 sigma everywhere
    assert abs(float(masked_loss(pred, target, mask, kind="mse")) - 0.5) < 1e-6
    assert abs(float(masked_loss(pred, target, mask, sigma=[2.0, 2.0], kind="mse")) - 0.125) < 1e-6
    assert abs(float(masked_loss(pred, target, mask, kind="l1")) - 1.0) < 1e-6
    # the valid field excludes pixels
    valid = torch.zeros(16, 16, dtype=torch.bool)
    valid[:4] = True
    assert float(masked_loss(pred + 5, target, mask, valid=valid, kind="l1")) == 6.0


def test_estimate_sigma_recovers_scale():
    rng = np.random.default_rng(0)
    frames = rng.normal(0, [[[[1.0]], [[3.0]]]], (50, 2, 16, 16)).astype(np.float32)
    s = estimate_sigma(frames)
    assert np.allclose(s, [1.0, 3.0], rtol=0.1)


def test_derotate_torch_matches_vip(size=64):
    (cy, cx), _, _ = _field(size)
    frame = np.zeros((size, size), np.float32)
    frame[int(cy) + 14, int(cx) + 3] = 1.0                   # a point away from the centre
    angles = np.array([0.0, 25.0, -40.0, 90.0])
    cube = np.repeat(frame[None], len(angles), 0)
    ref = cube_derotate(cube, angles, imlib="opencv", interpolation="lanczos4")
    out = derotate_torch(torch.as_tensor(cube)[:, None], torch.as_tensor(angles), (cy, cx))[:, 0].numpy()
    for k in range(len(angles)):
        p_ref = np.unravel_index(np.argmax(ref[k]), ref[k].shape)
        p_out = np.unravel_index(np.argmax(out[k]), out[k].shape)
        assert abs(p_ref[0] - p_out[0]) <= 1 and abs(p_ref[1] - p_out[1]) <= 1, (angles[k], p_ref, p_out)
    # the centre itself does not move
    centre = np.zeros((size, size), np.float32)
    centre[int(cy), int(cx)] = 1.0
    moved = derotate_torch(torch.as_tensor(centre)[None, None], torch.tensor([37.0]), (cy, cx))[0, 0]
    assert int(moved.argmax()) == int(cy) * size + int(cx)


def test_temporal_variance_separates_speckle_from_companion(size=48, T=8):
    (cy, cx), radius, valid = _field(size)
    angles = torch.linspace(-30, 30, T)
    y, x = torch.meshgrid(torch.arange(size, dtype=torch.float32), torch.arange(size, dtype=torch.float32), indexing="ij")
    blob = lambda py, px: torch.exp(-((y - py) ** 2 + (x - px) ** 2) / (2 * 1.5**2))  # noqa: E731
    # a detector-fixed speckle: the same residual in every frame
    speckle = blob(cy + 12, cx + 2)[None, None].repeat(T, 1, 1, 1)
    # a companion fixed on the sky: it rotates with the parallactic angle in the detector frame
    sky = torch.stack([blob(cy + 14 * torch.sin(torch.deg2rad(60 - a)), cx + 14 * torch.cos(torch.deg2rad(60 - a))) for a in angles])[:, None]
    l_speckle, _ = temporal_variance_loss(speckle, angles, (cy, cx), valid, radius, T, fwhm_px=3.5)
    l_sky, _ = temporal_variance_loss(sky, angles, (cy, cx), valid, radius, T, fwhm_px=3.5)
    assert float(l_sky) < 0.1 * float(l_speckle)
    # the loss has a gradient
    speckle.requires_grad_(True)
    loss, w = temporal_variance_loss(speckle, angles, (cy, cx), valid, radius, T, fwhm_px=3.5)
    loss.backward()
    assert speckle.grad is not None and 0 < w <= 1


def test_flux_loss_zero_when_flux_preserved():
    g = torch.Generator().manual_seed(0)
    target = torch.randn(2, 1, 32, 32, generator=g)
    mask = torch.ones(2, 1, 32, 32, dtype=torch.bool)
    pos = torch.tensor([[[16.0, 16.0], [float("nan"), float("nan")]], [[10.0, 20.0], [20.0, 10.0]]])
    loss, n = flux_loss(target.clone(), target, mask, pos, fwhm_px=4.0)
    assert float(loss) == 0.0 and n == 3
    loss2, _ = flux_loss(target - 2.0, target, mask, pos, fwhm_px=4.0)   # recovers too much flux everywhere
    assert float(loss2) > 1.0
    none, n0 = flux_loss(target, target, mask, None, fwhm_px=4.0)
    assert float(none) == 0.0 and n0 == 0


def test_vae_loss_and_warmup():
    recon = torch.zeros(4, 3)
    mu, logvar = torch.zeros(4, 2), torch.zeros(4, 2)
    total, rec, kl = vae_loss(recon, torch.ones(4, 3), mu, logvar)
    assert abs(float(total) - 3.0) < 1e-6 and float(kl) == 0.0
    assert kl_warmup(0, 100) == 0.0 and kl_warmup(30, 100) == 1.0 and 0 < kl_warmup(15, 100) < 1


def test_balancer_brings_terms_to_scale():
    b = LossBalancer(momentum=0.0)
    assert b.factor == 1.0
    assert abs(b.update(1.0, 0.01) - 100.0) < 1e-9
    d = b.state_dict()
    b2 = LossBalancer()
    b2.load_state_dict(d)
    assert b2.factor == b.factor
