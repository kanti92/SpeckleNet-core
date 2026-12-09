#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The ConStruct U-Net (Wolf et al. 2024, table 2) on patches: four poolings from 32 to 2 px, widths
    32 to 512, two convolutions per level, transposed convolutions up and a skip concatenation at every
    level. The centre disc of the patch is hidden and reconstructed from the rest of the patch. As for
    U-Net++ the hidden pixels are replaced by the token and the mask is appended, and the output is
    unbounded.
"""

import torch
from torch import nn

from .base import MaskedModel
from .unetpp import PatchEncoder, double_conv, up_conv


class ConStruct(MaskedModel):
    """ConStruct U-Net on patches: ``forward(x, mask) -> (B, n_bands, p, p)``, ``p`` a multiple of 16.

    Parameters
    ----------
    filters : int
        Width of the first level (32 in the paper), doubling at each of the five levels.
    norm, dropout : str, float
    """

    patch_based = True

    def __init__(self, n_bands=1, n_context=0, filters=32, norm="none", dropout=0.0):
        super().__init__(n_bands, n_context)
        self.encoder = PatchEncoder(self.in_channels, filters, norm, dropout)
        c = self.encoder.widths
        self.up = nn.ModuleList([up_conv(c[i + 1], c[i], norm) for i in reversed(range(4))])
        self.dec = nn.ModuleList([double_conv(2 * c[i], c[i], norm, dropout) for i in reversed(range(4))])
        self.out = nn.Conv2d(c[0], self.n_bands, kernel_size=1)

    def forward(self, x, mask, ref=None, valid=None):
        feats = self.encoder(self.prepare_input(x, mask))
        h = feats[-1]
        for up, dec, skip in zip(self.up, self.dec, reversed(feats[:-1])):
            h = dec(torch.cat([skip, up(h)], dim=1))
        return self.out(h)
