#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The convolutional U-Net that fills hidden annuli of a frame from the radii around them and from the
    other band. Residual blocks at every level, strided convolutions down, bilinear upsampling to the
    exact size of the skip map (so frames whose size is not a multiple of 2**depth need no padding),
    GroupNorm throughout and an optional global attention on the bottleneck. The backbone is reused by
    the time models, which add their frame mixing between its levels.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .base import MaskedModel
from .blocks import BottleneckAttention, ConvBlock


class UNetBackbone(nn.Module):
    """Plain U-Net ``(B, in_channels, H, W) -> (B, out_channels, H, W)``.

    Parameters
    ----------
    base_channels, depth, blocks_per_level, max_channels : int
        Widths start at ``base_channels`` and double at every level up to ``max_channels``.
    norm, dropout, drop_path : str, float, float
        Normalisation and regularisation of every block.
    bottleneck_attention : bool
        Global self-attention after the bottleneck block.
    attention_grid : int
        Side of the positional embedding of that attention (interpolated to the bottleneck size).
    """

    def __init__(self, in_channels, out_channels, base_channels=32, depth=4, blocks_per_level=2, max_channels=512,
                 norm="group", dropout=0.0, drop_path=0.0, bottleneck_attention=False, attention_grid=12):
        super().__init__()
        if int(depth) < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.depth = int(depth)
        self.widths = [min(int(base_channels) * 2**i, int(max_channels)) for i in range(self.depth + 1)]
        dp = float(drop_path)
        self.enc, self.down = nn.ModuleList(), nn.ModuleList()
        ch = in_channels
        for i in range(self.depth):
            self.enc.append(ConvBlock(ch, self.widths[i], blocks_per_level, norm, dropout, dp))
            self.down.append(nn.Conv2d(self.widths[i], self.widths[i], kernel_size=3, stride=2, padding=1))
            ch = self.widths[i]
        self.bottleneck = ConvBlock(ch, self.widths[self.depth], blocks_per_level, norm, dropout, dp)
        self.attn = BottleneckAttention(self.widths[self.depth], attention_grid, drop_path=dp) if bottleneck_attention else None
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        ch = self.widths[self.depth]
        for i in reversed(range(self.depth)):
            self.up.append(nn.Conv2d(ch, self.widths[i], kernel_size=3, padding=1))
            self.dec.append(ConvBlock(2 * self.widths[i], self.widths[i], blocks_per_level, norm, dropout, dp))
            ch = self.widths[i]
        self.head = nn.Conv2d(ch, out_channels, kernel_size=1)

    def decode(self, x, skips):
        """From the bottleneck map and the encoder maps (coarsest last) to the output."""
        for up, block in zip(self.up, self.dec):
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([up(x), skip], dim=1))
        return self.head(x)

    def forward(self, x):
        skips = []
        for block, down in zip(self.enc, self.down):
            x = block(x)
            skips.append(x)
            x = down(x)
        x = self.bottleneck(x)
        if self.attn is not None:
            x = self.attn(x)
        return self.decode(x, skips)


class UNet(MaskedModel):
    """The masked U-Net of one frame: ``forward(x, mask) -> (B, n_bands, H, W)``. ``ref`` and ``valid`` are
    accepted for the uniform call and ignored."""

    def __init__(self, n_bands=2, n_context=0, base_channels=32, depth=4, blocks_per_level=2, max_channels=512,
                 norm="group", dropout=0.0, drop_path=0.0, bottleneck_attention=False, attention_grid=12):
        super().__init__(n_bands, n_context)
        self.net = UNetBackbone(self.in_channels, self.n_bands, base_channels, depth, blocks_per_level, max_channels,
                                norm, dropout, drop_path, bottleneck_attention, attention_grid)

    def forward(self, x, mask, ref=None, valid=None):
        return self.net(self.prepare_input(x, mask))
