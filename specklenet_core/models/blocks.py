#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The building blocks shared by the networks, each defined once: the adaptive GroupNorm (independent of
    the batch size, so training and the K-pass inference behave the same), the residual convolutional
    block in two or three dimensions, stochastic depth, the pre-norm transformer block with optional key
    padding, its cross-attention variant, the global attention on the bottleneck of a U-Net, the patch
    embedding and a learned two-dimensional positional embedding that is interpolated to the size of the
    frame at hand, so that no network is tied to one frame size.
"""

import torch
import torch.nn.functional as F
from torch import nn


def norm_layer(norm, channels, dims=2):
    """Normalisation of a feature map: ``group`` (GroupNorm with the largest number of groups up to 8
    that divides the channels), ``batch`` or ``none``; ``dims`` = 2 or 3 selects BatchNorm2d/3d."""
    if norm == "group":
        groups = 8
        while channels % groups:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    if norm == "batch":
        return nn.BatchNorm2d(channels) if dims == 2 else nn.BatchNorm3d(channels)
    if norm in ("none", None):
        return nn.Identity()
    raise ValueError(f"norm must be group|batch|none, got {norm!r}")


def fit_heads(dim, heads):
    """The largest number of heads up to ``heads`` that divides ``dim``."""
    h = int(heads)
    while h > 1 and dim % h:
        h -= 1
    return max(h, 1)


def drop_path_rates(depth, drop_path):
    """Stochastic-depth rates growing linearly from 0 (first block) to ``drop_path`` (last block)."""
    return [float(drop_path) * i / max(int(depth) - 1, 1) for i in range(int(depth))]


class DropPath(nn.Module):
    """Stochastic depth (Huang et al. 2016): during training the residual branch of a block is dropped
    for a whole sample with probability ``p`` and the kept ones are scaled by ``1 / (1 - p)``, so a deep
    network trains as an ensemble of shallower ones. Identity at inference and for ``p = 0``."""

    def __init__(self, p=0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x):
        if self.p <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        gate = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * gate / keep


class ConvBlock(nn.Module):
    """``n_convs`` x (3x3 convolution -> normalisation -> GELU) with a residual connection from the input
    of the block (a 1x1 convolution adapts the channels when they change). ``dims`` = 3 gives 3x3x3
    convolutions over (frame, y, x). Keeps the spatial size."""

    def __init__(self, in_channels, out_channels, n_convs=2, norm="group", dropout=0.0, drop_path=0.0, dims=2):
        super().__init__()
        conv = nn.Conv2d if dims == 2 else nn.Conv3d
        drop = nn.Dropout2d if dims == 2 else nn.Dropout3d
        layers, ch = [], in_channels
        for _ in range(int(n_convs)):
            layers += [conv(ch, out_channels, kernel_size=3, padding=1, bias=norm in ("none", None)),
                       norm_layer(norm, out_channels, dims), nn.GELU()]
            if dropout and dropout > 0:
                layers.append(drop(dropout))
            ch = out_channels
        self.body = nn.Sequential(*layers)
        self.skip = nn.Identity() if in_channels == out_channels else conv(in_channels, out_channels, kernel_size=1)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        return self.drop_path(self.body(x)) + self.skip(x)


class PosEmbed2D(nn.Module):
    """Learned positional embedding on a ``grid x grid`` map of ``dim`` features, interpolated bilinearly
    to the size of the map at hand, so a network trained on one frame size also runs on another."""

    def __init__(self, dim, grid=12):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, int(dim), int(grid), int(grid)))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, h, w):
        """``(1, dim, h, w)``."""
        if tuple(self.pos.shape[-2:]) == (h, w):
            return self.pos
        return F.interpolate(self.pos, size=(h, w), mode="bilinear", align_corners=False)

    def tokens(self, h, w):
        """``(1, h * w, dim)``, row-major."""
        return self.forward(h, w).flatten(2).transpose(1, 2)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block, multi-head self-attention then an MLP, each with stochastic depth.
    ``key_padding_mask`` (B, N) True marks tokens that no query may attend to."""

    def __init__(self, dim, heads, mlp_ratio=4.0, dropout=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, fit_heads(dim, heads), dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim),
                                 nn.Dropout(dropout))
        self.drop_path = DropPath(drop_path)

    def forward(self, x, key_padding_mask=None):
        n = self.norm1(x)
        x = x + self.drop_path(self.attn(n, n, n, key_padding_mask=key_padding_mask, need_weights=False)[0])
        return x + self.drop_path(self.mlp(self.norm2(x)))


class CrossBlock(nn.Module):
    """Transformer block with cross-attention to a memory between the self-attention and the MLP: the
    decoder block of the cube-context MAE. ``memory_padding_mask`` (B, M) True marks memory tokens to
    ignore (padded reference slots)."""

    def __init__(self, dim, heads, mlp_ratio=4.0, dropout=0.0, drop_path=0.0):
        super().__init__()
        h = fit_heads(dim, heads)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, h, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_m = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, h, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim),
                                 nn.Dropout(dropout))
        self.drop_path = DropPath(drop_path)

    def forward(self, x, memory=None, memory_padding_mask=None):
        n = self.norm1(x)
        x = x + self.drop_path(self.attn(n, n, n, need_weights=False)[0])
        if memory is not None:
            m = self.norm_m(memory)
            x = x + self.drop_path(self.cross(self.norm_q(x), m, m, key_padding_mask=memory_padding_mask,
                                              need_weights=False)[0])
        return x + self.drop_path(self.mlp(self.norm2(x)))


class BottleneckAttention(nn.Module):
    """Global self-attention on the bottleneck map of a U-Net: every position attends to every other one,
    so the prediction of a hidden region can draw on the whole frame (the same radius on the other side
    of the star), which stacked 3x3 convolutions only reach through their receptive field."""

    def __init__(self, channels, grid=12, heads=8, mlp_ratio=2.0, drop_path=0.0):
        super().__init__()
        self.pos = PosEmbed2D(channels, grid)
        self.block = TransformerBlock(channels, heads, mlp_ratio, 0.0, drop_path)

    def forward(self, x):
        B, C, h, w = x.shape
        t = (x + self.pos(h, w)).flatten(2).transpose(1, 2)
        return self.block(t).transpose(1, 2).reshape(B, C, h, w)


class PatchEmbed(nn.Module):
    """Non-overlapping ``patch x patch`` patches of a ``(B, C, H, W)`` image, linearly projected to ``dim``:
    ``(B, N, dim)`` with the tokens in row-major order. Any size that is a multiple of the patch works."""

    def __init__(self, in_channels, dim, patch):
        super().__init__()
        self.patch = int(patch)
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=self.patch, stride=self.patch)

    def grid(self, H, W):
        if H % self.patch or W % self.patch:
            raise ValueError(f"frame of {H} x {W} px is not a multiple of the patch {self.patch}")
        return H // self.patch, W // self.patch

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)
