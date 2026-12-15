#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Test-time training, the adaptation of the prior to one cube. The frames of the cube to reduce are
    the only training set, the task is the same as in training (hide, predict, compare on the hidden
    pixels), and only a chosen group of parameters moves: the normalisation gains and biases, the last
    stage of the decoder, the whole decoder, or everything. Half of the frames can be held out with
    fixed masks to watch the loss where the model does not train, either to stop at its minimum or only
    to record where it would have stopped. The prior is copied and never modified, so the same prior
    serves every cube of a survey.
"""

import copy
import math
import time

import numpy as np
import torch

from ..data.context import cube_context, reference_frames
from ..losses import estimate_sigma
from ..models import (MAE, VAE, ConStruct, DiffusionUNet, DilatedResNet, FrameAttentionUNet, GroupUNet, UNet, UNetPlusPlus,
                      VideoDiffusion, VideoMAE)
from .augment import inject_companions
from .schedule import cosine_lr
from .steps import pick_device, reconstruction_loss, slot_valid

PARAM_GROUPS = ("norm", "last", "decoder", "all")
NORM_TYPES = (torch.nn.GroupNorm, torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d, torch.nn.LayerNorm)


def _collect(items):
    """Unique parameters of a list of modules and parameters, in order."""
    out, seen = [], set()
    for item in items:
        params = [item] if isinstance(item, torch.nn.Parameter) else item.parameters()
        for p in params:
            if id(p) not in seen:
                out.append(p)
                seen.add(id(p))
    return out


def stage_modules(model):
    """``(last, decoder)`` module lists of a network of the registry.

    ``last`` is the stage that produces the output, ``decoder`` everything after the bottleneck or the
    encoder: for the U-Nets (plain, frame attention, the group models) the finest up-convolution, decoder
    block and head versus every up-convolution, decoder block and the head; for the dilated ResNet the last
    residual block and the head versus the second half of the blocks and the head; for the MAE family
    (MAE, cross-attention MAE, VideoMAE) the last decoder block, its norm and the head versus the whole
    decoder (projection, hidden token, side and positional embeddings, blocks, norm, head); for U-Net++ the
    output node and its up-convolution versus every nested node; for ConStruct the finest level versus every
    up-convolution and decoder block; for the video diffusion model the finest up-path level and the 1x1 decoder
    versus the whole up path and the decoder; for the VAE the last transposed convolution versus the decoder.
    """
    if isinstance(model, (UNet, DiffusionUNet, FrameAttentionUNet, GroupUNet)):
        net = model.net
        return [net.up[-1], net.dec[-1], net.head], list(net.up) + list(net.dec) + [net.head]
    if isinstance(model, DilatedResNet):
        blocks = list(model.blocks)
        return [blocks[-1], model.head], blocks[len(blocks) // 2 :] + [model.head]
    if isinstance(model, (MAE, VideoMAE)):
        dec = [model.proj, model.hidden_token, model.dec_pos, model.side_embed, model.dec_blocks, model.dec_norm, model.head]
        if isinstance(model, VideoMAE):
            dec.append(model.dec_time_pos)
        return [model.dec_blocks[-1], model.dec_norm, model.head], dec
    if isinstance(model, UNetPlusPlus):
        return [model.up["0_4"], model.node["0_4"], model.out], list(model.up.values()) + list(model.node.values()) + [model.out]
    if isinstance(model, ConStruct):
        return [model.up[-1], model.dec[-1], model.out], list(model.up) + list(model.dec) + [model.out]
    if isinstance(model, VideoDiffusion):
        net = model.net
        return ([net.up_attn[-1], net.up_res[-1], net.decoder],
                list(net.up) + list(net.up_attn) + list(net.up_res) + [net.decoder])
    if isinstance(model, VAE):
        return [model.deconv2], [model.dfc1, model.dfc2, model.deconv1, model.deconv2]
    raise ValueError(f"no parameter stages are defined for {type(model).__name__}; use params='norm' or 'all'")


def select_parameters(model, params="norm"):
    """The parameters moved by the adaptation.

    ``all`` every parameter; ``norm`` the gains and biases of the normalisation layers plus every bias of
    the network (the cheapest group, a per-channel recalibration); ``last`` and ``decoder`` the stages of
    :func:`stage_modules`. Returns a list of ``nn.Parameter``.
    """
    if params not in PARAM_GROUPS:
        raise ValueError(f"params must be one of {PARAM_GROUPS}, got {params!r}")
    if params == "all":
        return list(model.parameters())
    if params == "norm":
        items = [m for m in model.modules() if isinstance(m, NORM_TYPES)]
        items += [p for name, p in model.named_parameters() if name.endswith(".bias")]
        return _collect(items)
    last, decoder = stage_modules(model)
    return _collect(last if params == "last" else decoder)


def count_parameters(params):
    return int(sum(p.numel() for p in params))


def parameter_counts(model):
    """``{group: count}`` for every group that is defined for ``model``."""
    out = {}
    for g in PARAM_GROUPS:
        try:
            out[g] = count_parameters(select_parameters(model, g))
        except ValueError:
            continue
    return out


def cube_frames(adi_norm, n_context, context=None):
    """The model input of every frame of a normalised cube, ``(T, C + R, H, W)`` float32: the bands and the
    ``R`` context channels (``context`` ``(R, T, H, W)``, else ``adi_norm.meta["context"]``, else computed
    with :func:`data.context.cube_context`)."""
    x = np.transpose(np.asarray(adi_norm.cube, np.float32), (1, 0, 2, 3))
    R = int(n_context)
    if R == 0:
        return x
    ctx = context if context is not None else adi_norm.meta.get("context")
    ctx = cube_context(adi_norm) if ctx is None else np.asarray(ctx, np.float32)
    if ctx.ndim != 4 or ctx.shape[0] != R or ctx.shape[1] != x.shape[0]:
        raise ValueError(f"context of shape {ctx.shape} for a model with {R} context channels and {x.shape[0]} frames")
    return np.concatenate([x, np.transpose(ctx, (1, 0, 2, 3))], axis=1)


def holdout_split(n_frames, holdout="half"):
    """``(fit, hold)`` frame indices: the even frames train and the odd ones are held out (``half``), or
    every frame trains and the odd ones are watched in-sample (None). Cubes of fewer than four frames
    train on everything and are watched on everything."""
    idx = np.arange(int(n_frames))
    if n_frames < 4:
        return idx, idx
    if holdout == "half":
        return idx[::2], idx[1::2]
    if holdout is None:
        return idx, idx[1::2]
    raise ValueError(f"holdout must be 'half' or None, got {holdout!r}")


def _check_family(model):
    if isinstance(model, VAE):
        raise NotImplementedError("adapt is defined for the masked models; the VAE is not one")
    if getattr(model, "patch_based", False):
        raise NotImplementedError("adapt feeds whole frames; the patch models are not supported")
    if getattr(model, "window_based", False):
        raise NotImplementedError("adapt feeds single frames; the window model is not supported")


def adapt(model, adi_norm, sampler, params="norm", steps=200, lr=1e-4, optimizer="adamw", schedule="cos", batch_size=32,
          inject=None, holdout="half", stop="fixed", eval_every=20, generator=None, device=None, ref=None, valid=None,
          sigma=None, fwhm_px=None, context=None, loss_kind="huber", delta=1.0, patience=3, min_delta=0.0, grad_clip=5.0,
          weight_decay=0.0, momentum=0.9):
    """Adapt a copy of ``model`` to one cube.

    Parameters
    ----------
    model : MaskedModel
        The prior; deep-copied, never modified.
    adi_norm : ADICube
        The normalised cube; its frames are the training set. Context channels come from ``context``,
        ``adi_norm.meta["context"]`` or are computed.
    sampler : MaskSampler
        Training masks, fixed hold-out masks and the working field.
    params : {"norm", "last", "decoder", "all"}
        See :func:`select_parameters`.
    steps, lr, optimizer, schedule, batch_size
        Optimisation steps, learning rate, ``adamw`` or ``sgd`` (with ``momentum``), ``cos`` (half a cosine
        to zero over the steps) or ``const``, frames per step.
    inject : dict or bool, optional
        Inject fake companions in the training frames (:func:`augment.inject_companions` keyword arguments,
        True for its defaults); the clean frame stays the target.
    holdout : {"half", None}
        Hold the odd frames out with fixed masks (see :func:`holdout_split`).
    stop : {"fixed", "holdout"}
        Run every step and record where the hold-out rule would have stopped, or stop there and return the
        weights of the best hold-out evaluation.
    eval_every, patience, min_delta
        Steps between hold-out evaluations, evaluations without a relative improvement of ``min_delta`` before
        the rule fires.
    generator : torch.Generator, optional
        CPU generator of the masks, the batches and the injections (seeded with 0 by default).
    device : str, optional
    ref, valid : arrays, optional
        Reference frames ``(T, n, S, H, W)`` and slot validity ``(T, n)`` for the models that need them;
        built with :func:`data.context.reference_frames` when missing.
    sigma : sequence, optional
        Noise per band in the units of the cube; estimated on its frames by default.
    fwhm_px : float, optional
        PSF width for the injections (``adi_norm.fwhm`` by default).
    loss_kind, delta, grad_clip, weight_decay

    Returns
    -------
    (adapted model in evaluation mode, trajectory)
        The trajectory is a ``pandas.DataFrame`` with one row per step (``step``, ``loss``, ``lr``,
        ``grad_norm``, ``delta_norm`` and ``holdout_loss``, NaN where not evaluated; row 0 is the hold-out
        loss of the prior) and the summary in ``attrs`` (``n_params_adapted``, ``n_params_total``,
        ``best_holdout_step``, ``best_holdout_loss``, ``stop_step_holdout``, ``stopped_at``, ``time_s``).
    """
    import pandas as pd

    _check_family(model)
    if stop not in ("fixed", "holdout"):
        raise ValueError(f"stop must be fixed or holdout, got {stop!r}")
    if optimizer not in ("adamw", "sgd"):
        raise ValueError(f"optimizer must be adamw or sgd, got {optimizer!r}")
    if schedule not in ("cos", "const"):
        raise ValueError(f"schedule must be cos or const, got {schedule!r}")
    t0 = time.time()
    device = pick_device(device)
    generator = generator if generator is not None else torch.Generator().manual_seed(0)
    m = copy.deepcopy(model).to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    selected = select_parameters(m, params)
    for p in selected:
        p.requires_grad_(True)
    C = int(m.n_bands)
    x = torch.as_tensor(cube_frames(adi_norm, m.n_context, context), device=device)
    T = x.shape[0]
    field = sampler.valid.to(device)
    fwhm = float(fwhm_px) if fwhm_px is not None else float(adi_norm.fwhm)
    if sigma is None:
        sigma = estimate_sigma(x[:, :C], sampler.valid.numpy())
    sigma = np.asarray(sigma, np.float32)
    if getattr(m, "needs_ref", False):
        if ref is None:
            ref, _ = reference_frames(adi_norm, n=int(m.n_ref))
        ref = torch.as_tensor(np.asarray(ref, np.float32), device=device)
        if ref.shape[0] != T:
            raise ValueError(f"ref has {ref.shape[0]} frames, the cube {T}")
        valid = slot_valid(ref, C) if valid is None else torch.as_tensor(np.asarray(valid), device=device).to(torch.bool)
    else:
        ref = valid = None
    fit_idx, hold_idx = holdout_split(T, holdout)
    bs = max(1, min(int(batch_size), len(fit_idx)))
    # the hold-out masks are the first draw of the generator, so they can be reproduced from the seed alone
    hold_masks = sampler.sample(len(hold_idx), C, generator).to(device)
    inject_kw = dict(inject) if isinstance(inject, dict) else ({} if inject else None)
    if optimizer == "sgd":
        opt = torch.optim.SGD(selected, lr=float(lr), momentum=float(momentum), weight_decay=float(weight_decay))
    else:
        opt = torch.optim.AdamW(selected, lr=float(lr), weight_decay=float(weight_decay))
    theta0 = [p.detach().clone() for p in selected]

    def holdout_loss():
        return evaluate_holdout(m, x, hold_idx, hold_masks, bs, field, sigma, loss_kind, delta, ref, valid)

    h0 = holdout_loss()
    rows = [{"step": 0, "loss": math.nan, "lr": math.nan, "grad_norm": math.nan, "delta_norm": 0.0, "holdout_loss": h0}]
    best_h, best_step, bad, stop_step = h0, 0, 0, None
    best_state = [p.detach().clone() for p in selected]
    clip = float(grad_clip) if grad_clip and grad_clip > 0 else math.inf
    m.train()
    done = 0
    for s in range(1, int(steps) + 1):
        lr_s = cosine_lr(s - 1, lr, 0.0, steps) if schedule == "cos" else float(lr)
        for g in opt.param_groups:
            g["lr"] = lr_s
        sel = torch.as_tensor(fit_idx)[torch.randperm(len(fit_idx), generator=generator)[:bs]]
        xb = x[sel.to(device)]
        target = xb[:, :C]
        x_in = xb
        if inject_kw is not None:
            x_in, _ = inject_companions(xb, C, fwhm, generator, sampler.valid, sigma, **inject_kw)
        mask = sampler.sample(len(sel), C, generator).to(device)
        rb = ref[sel.to(device)] if ref is not None else None
        vb = valid[sel.to(device)] if valid is not None else None
        loss, _ = reconstruction_loss(m, x_in, mask, target, field, sigma, loss_kind, delta, rb, vb, generator=generator)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(selected, clip))
        opt.step()
        done = s
        with torch.no_grad():
            dn = math.sqrt(sum(float(((p - q) ** 2).sum()) for p, q in zip(selected, theta0)))
        row = {"step": s, "loss": float(loss), "lr": lr_s, "grad_norm": gn, "delta_norm": dn, "holdout_loss": math.nan}
        if s % int(eval_every) == 0 or s == int(steps):
            h = holdout_loss()
            row["holdout_loss"] = h
            if h < best_h * (1.0 - float(min_delta)):
                best_h, best_step, bad = h, s, 0
                best_state = [p.detach().clone() for p in selected]
            else:
                bad += 1
                if bad >= int(patience) and stop_step is None:
                    stop_step = s
                    if stop == "holdout":
                        rows.append(row)
                        break
        rows.append(row)
    if stop == "holdout":
        with torch.no_grad():
            for p, q in zip(selected, best_state):
                p.copy_(q)
    for p in m.parameters():
        p.requires_grad_(True)
    m.eval()
    traj = pd.DataFrame(rows)
    traj.attrs = {"params": params, "n_params_adapted": count_parameters(selected),
                  "n_params_total": count_parameters(list(m.parameters())), "n_frames": int(T), "n_fit": int(len(fit_idx)),
                  "n_holdout": int(len(hold_idx)), "best_holdout_step": best_step, "best_holdout_loss": float(best_h),
                  "stop_step_holdout": stop_step, "stopped_at": done, "time_s": time.time() - t0}
    return m, traj


def evaluate_holdout(model, x, hold_idx, masks, batch_size, field, sigma, loss_kind="huber", delta=1.0, ref=None, valid=None):
    """Mean reconstruction loss of frames ``hold_idx`` of ``x`` with the given fixed ``masks``, in evaluation
    mode without gradients; the training flag is restored."""
    was_training = model.training
    model.eval()
    tot, n = 0.0, 0
    C = int(model.n_bands)
    idx = torch.as_tensor(np.asarray(hold_idx), device=x.device)
    try:
        with torch.no_grad():
            for i in range(0, len(hold_idx), int(batch_size)):
                sel = idx[i : i + int(batch_size)]
                xb = x[sel]
                rb = ref[sel] if ref is not None else None
                vb = valid[sel] if valid is not None else None
                loss, _ = reconstruction_loss(model, xb, masks[i : i + int(batch_size)].to(x.device), xb[:, :C], field, sigma,
                                              loss_kind, delta, rb, vb)
                tot, n = tot + float(loss) * xb.shape[0], n + xb.shape[0]
    finally:
        model.train(was_training)
    return tot / max(n, 1)
