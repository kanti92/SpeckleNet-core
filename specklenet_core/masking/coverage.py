#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Bookkeeping around pixel masks: how often each pixel was hidden over a set of passes (a pixel that
    is never hidden has no prediction at inference), and the conversions from pixel masks to the token
    masks of the transformer models (a token is hidden when any of its pixels is) and to the tube masks
    of the video model (the same spatial pattern along the frames of a window).
"""

import torch

from .shapes import patches_to_pixels


def coverage(masks, per_band=False):
    """How many times each pixel was hidden over the first axis of ``masks``.

    Parameters
    ----------
    masks : torch.BoolTensor (K, C, H, W) or (K, H, W)
    per_band : bool
        With a band axis, return the counts per band (C, H, W); otherwise the minimum over the bands,
        the count that matters for a prediction of every band.

    Returns
    -------
    torch.LongTensor (H, W) or (C, H, W)
    """
    m = torch.as_tensor(masks)
    if m.ndim == 3:
        return m.long().sum(dim=0)
    counts = m.long().sum(dim=0)
    return counts if per_band else counts.amin(dim=0)


def pixel_to_token_mask(mask, patch):
    """Pixel mask ``(B, C, H, W)`` -> token mask ``(B, C, H / patch, W / patch)`` bool, a token hidden
    when any of its pixels is. ``H`` and ``W`` must be multiples of ``patch``."""
    P = int(patch)
    B, C, H, W = mask.shape
    if H % P or W % P:
        raise ValueError(f"frame of {H} x {W} px is not a multiple of the patch {P}")
    m = mask.reshape(B, C, H // P, P, W // P, P)
    return m.any(dim=5).any(dim=3)


def token_to_pixel_mask(token_mask, patch, size=None):
    """Token mask ``(B, C, h, w)`` -> pixel mask ``(B, C, h patch, w patch)`` (cropped to ``size``)."""
    P = int(patch)
    if size is None:
        size = (token_mask.shape[-2] * P, token_mask.shape[-1] * P)
    return patches_to_pixels(token_mask, P, size)


def tube_mask(mask, patch, tubelet, n_frames):
    """Tube masks of a window for the video model.

    Parameters
    ----------
    mask : torch.BoolTensor (B, C, H, W) or (B, T, C, H, W)
        One spatial pattern per sample, repeated along the window (the tube masking of VideoMAE, which
        removes the shortcut of copying a hidden patch from the neighbouring frame), or one pixel mask
        per frame of the window.
    patch, tubelet : int
        Spatial and temporal side of a token.
    n_frames : int
        Frames of the window (a multiple of ``tubelet``).

    Returns
    -------
    torch.BoolTensor (B, C, n_frames / tubelet, H / patch, W / patch); a token is hidden when any pixel
    of any of its frames is.
    """
    T, S = int(n_frames), int(tubelet)
    if T % S:
        raise ValueError(f"window of {T} frames is not a multiple of the tubelet {S}")
    if mask.ndim == 4:
        tok = pixel_to_token_mask(mask, patch)
        return tok[:, :, None].expand(-1, -1, T // S, -1, -1).contiguous()
    B, Tm, C, H, W = mask.shape
    if Tm != T:
        raise ValueError(f"mask has {Tm} frames, the window {T}")
    tok = pixel_to_token_mask(mask.reshape(B * T, C, H, W), patch).reshape(B, T // S, S, C, -1)
    tok = tok.any(dim=2)  # (B, T/S, C, h*w)
    h = H // int(patch)
    return tok.permute(0, 2, 1, 3).reshape(B, C, T // S, h, -1)
