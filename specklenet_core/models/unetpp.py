#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    U-Net++ (Zhou et al. 2018) on small patches around a position, the centre disc of the patch hidden
    and reconstructed from its surroundings. Five resolutions (32 -> 2 px for a 32-px patch), nested
    dense skip connections between them, transposed convolutions up. The patch is fed like every other
    frame: hidden pixels replaced by the token and the mask appended, so the network knows what to fill.
    The output is unbounded, as the patches are normalised about zero.
"""

import torch
from torch import nn

from .base import MaskedModel
from .blocks import norm_layer


def conv_unit(in_channels, out_channels, norm="none", dropout=0.0):
    """3x3 convolution -> normalisation -> ReLU (-> dropout), the unit of the patch networks."""
    layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=norm in ("none", None)),
              norm_layer(norm, out_channels), nn.ReLU(inplace=True)]
    if dropout and dropout > 0:
        layers.append(nn.Dropout2d(dropout))
    return nn.Sequential(*layers)


def double_conv(in_channels, out_channels, norm="none", dropout=0.0):
    return nn.Sequential(conv_unit(in_channels, out_channels, norm, dropout), conv_unit(out_channels, out_channels, norm, dropout))


def up_conv(in_channels, out_channels, norm="none"):
    """2x transposed convolution -> normalisation -> ReLU."""
    return nn.Sequential(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2), norm_layer(norm, out_channels),
                         nn.ReLU(inplace=True))


class PatchEncoder(nn.Module):
    """Five levels of two convolutions with 2x2 max pooling between them: widths f, 2f, 4f, 8f, 16f."""

    def __init__(self, in_channels, filters=32, norm="none", dropout=0.0):
        super().__init__()
        self.widths = [int(filters) * 2**i for i in range(5)]
        self.pool = nn.MaxPool2d(2, 2)
        self.levels = nn.ModuleList()
        ch = in_channels
        for w in self.widths:
            self.levels.append(double_conv(ch, w, norm, dropout))
            ch = w

    def forward(self, x):
        feats = []
        for i, level in enumerate(self.levels):
            x = level(x if i == 0 else self.pool(x))
            feats.append(x)
        return feats


class UNetPlusPlus(MaskedModel):
    """Nested U-Net on patches: ``forward(x, mask) -> (B, n_bands, p, p)``; ``p`` must be a multiple of 16
    (32 by default, the patch size of the data stage).

    Parameters
    ----------
    filters : int
        Width of the first level (doubling at each of the five levels).
    norm, dropout : str, float
    """

    patch_based = True

    def __init__(self, n_bands=1, n_context=0, filters=32, norm="none", dropout=0.0):
        super().__init__(n_bands, n_context)
        self.encoder = PatchEncoder(self.in_channels, filters, norm, dropout)
        c = self.encoder.widths  # c[0] .. c[4]
        # X^{i,j}: level i (0 = full resolution), j-th node of the row; up[i][j] lifts X^{i+1,j-1}
        self.up = nn.ModuleDict()
        self.node = nn.ModuleDict()
        for i in range(4):
            for j in range(1, 5 - i):
                self.up[f"{i}_{j}"] = up_conv(c[i + 1], c[i], norm)
                self.node[f"{i}_{j}"] = double_conv(c[i] * (j + 1), c[i], norm, dropout)
        self.out = nn.Conv2d(c[0], self.n_bands, kernel_size=1)

    def forward(self, x, mask, ref=None, valid=None):
        feats = self.encoder(self.prepare_input(x, mask))
        X = {f"{i}_0": f for i, f in enumerate(feats)}
        for j in range(1, 5):
            for i in range(0, 5 - j):
                prev = [X[f"{i}_{k}"] for k in range(j)]
                X[f"{i}_{j}"] = self.node[f"{i}_{j}"](torch.cat(prev + [self.up[f"{i}_{j}"](X[f"{i + 1}_{j - 1}"])], dim=1))
        return self.out(X["0_4"])
