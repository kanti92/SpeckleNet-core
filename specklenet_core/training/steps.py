#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    One training or evaluation step for every kind of network, shared by the trainer and the test-time
    adaptation. The networks differ in what they take (a frame, a frame with reference frames, a patch,
    a window) and in what they return (the frame, the frame and every reference slot, the window), and the
    flags of the model contract say which; this module turns a loader batch and a mask into the
    reconstruction loss of the hidden pixels and the prediction of the frame, so the callers never branch
    on the model family themselves.
"""

import contextlib

import numpy as np
import torch

from ..losses import masked_loss


def pick_device(device=None):
    """``device`` or the default: CUDA when available, otherwise the CPU (MPS is chosen explicitly, as a
    few operations the losses use are not supported there)."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device, amp):
    """Mixed-precision context and gradient scaler for ``device``: float16 autocast with a scaler on CUDA,
    bfloat16 autocast without one on the CPU or MPS when supported, nothing when ``amp`` is off."""
    if not amp:
        return contextlib.nullcontext(), None
    kind = torch.device(device).type
    if kind == "cuda":
        return torch.autocast("cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")
    try:
        ctx = torch.autocast(kind, dtype=torch.bfloat16)
        with ctx:
            pass
    except (RuntimeError, ValueError, TypeError):
        return contextlib.nullcontext(), None
    return torch.autocast(kind, dtype=torch.bfloat16), None


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def slot_valid(ref, n_bands):
    """``(B, n)`` bool, which reference slots hold data: from the ``ok`` tag (the last channel of a slot, 1
    where the slot was filled) when the slots carry tags, every slot otherwise."""
    if ref.shape[2] <= int(n_bands):
        return torch.ones(ref.shape[0], ref.shape[1], dtype=torch.bool, device=ref.device)
    return ref[:, :, -1].amax(dim=(-2, -1)) > 0


def unpack(batch, n_bands):
    """A loader batch as ``(x, target, ref, valid, angles)``: the input with its context channels, the data
    bands (the clean target), the reference frames and their slot validity (None without them), and the
    angles (``angle`` of a frame batch, ``angles`` of a window batch)."""
    x = batch["x"]
    C = int(n_bands)
    target = x[:, :, :C] if x.ndim == 5 else x[:, :C]
    ref = batch.get("ref")
    valid = slot_valid(ref, C) if ref is not None else None
    angles = batch.get("angle", batch.get("angles"))
    return x, target, ref, valid, angles


def reconstruction_loss(model, x, mask, target, field=None, sigma=None, kind="huber", delta=1.0, ref=None, valid=None,
                        autocast_ctx=None, generator=None):
    """Loss of the hidden pixels for any masked network, and the prediction of the frame.

    Parameters
    ----------
    model : MaskedModel
    x : tensor (B, Cin, H, W) or (B, T, Cin, H, W) for a window model
    mask : bool tensor (B, C, H, W)
    target : tensor (B, C, H, W) or (B, T, C, H, W)
        The clean data bands (``x`` may carry injected companions).
    field : bool tensor (H, W), optional
        Working field; pixels outside it never count.
    sigma, kind, delta
        As :func:`losses.masked_loss`.
    ref, valid : tensors, optional
        Reference frames ``(B, n, S, H, W)`` and slot validity ``(B, n)`` for the time models.
    autocast_ctx : context manager, optional
        Mixed-precision context of the forward pass; the loss itself is always computed in float32.
    generator : torch.Generator, optional
        Source of the noise of a denoising model (``model.denoising``); ignored by the other networks.

    Returns
    -------
    (loss, pred): ``pred`` is the prediction of the frame ``(B, C, H, W)`` in float32, or None for a window
    model (whose prediction is the whole window).
    """
    C = int(model.n_bands)
    ctx = contextlib.nullcontext() if autocast_ctx is None else autocast_ctx
    if getattr(model, "prior", False):
        # an unconditional prior (VideoDiffusion) learns whole clean windows: no mask, its own denoising loss
        with ctx:
            loss = model.prior_loss(target, field, generator)
        return loss, None
    if getattr(model, "window_based", False):
        with ctx:
            out = model(x, mask)
        T = x.shape[1]
        px = model.predicted_mask(mask, T)                                          # (B, T, C, H, W)
        loss = masked_loss(out.flatten(0, 1).float(), target.flatten(0, 1), px.flatten(0, 1), field, sigma, kind, delta)
        return loss, None
    extra = {"target": target, "generator": generator} if getattr(model, "denoising", False) else {}  # noise the clean target
    with ctx:
        out = model(x, mask, ref=ref, valid=valid, **extra)
    if getattr(model, "fills_all_frames", False):
        # the frame and every slot are filled; slot j counts only where it holds data
        B, F_ = out.shape[:2]
        ok = torch.ones(B, F_, dtype=torch.bool, device=out.device)
        if valid is not None:
            ok[:, 1:] = valid.to(torch.bool)
        targets = torch.cat([target[:, None], ref[:, :, :C].to(target.dtype)], dim=1)
        weight = ok[:, :, None, None, None].expand(B, F_, C, *out.shape[-2:])
        if field is not None:
            weight = weight & field.to(out.device)[None, None, None]
        masks = mask[:, None].expand(B, F_, -1, -1, -1)
        loss = masked_loss(out.flatten(0, 1).float(), targets.flatten(0, 1), masks.flatten(0, 1), weight.flatten(0, 1),
                           sigma, kind, delta)
        return loss, out[:, 0].float()
    pred = out.float()
    return masked_loss(pred, target, mask, field, sigma, kind, delta), pred


def sample_frames(dataset, n=256):
    """Up to ``n`` items of ``dataset`` evenly spread, as a ``(N, C, H, W)`` float32 array of the data bands
    only (windows contribute all their frames), for the noise estimate."""
    C = len(dataset.bands)
    idx = np.unique(np.linspace(0, len(dataset) - 1, min(int(n), len(dataset))).astype(int))
    out = []
    for i in idx:
        x = np.asarray(dataset[int(i)]["x"].float().numpy(), dtype=np.float32)
        out.append(x[:, :C] if x.ndim == 4 else x[None, :C])
    return np.concatenate(out, axis=0)
