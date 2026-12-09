#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    A flat residual network at full resolution, the third architecture next to the U-Net and the MAE.
    Pre-activation residual blocks whose dilations cycle through (1, 2, 4, 8), so the receptive field
    grows to the whole frame without any resampling, and a squeeze-and-excitation gate in every block,
    the only frame-wide information a flat network gets.
"""

from torch import nn

from .base import MaskedModel
from .blocks import DropPath, norm_layer


class SqueezeExcite(nn.Module):
    """Channel gate from the global average of every feature (Hu et al. 2018)."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(4, int(channels) // int(reduction))
        self.fc = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean(dim=(2, 3)))[:, :, None, None]


class ResBlock(nn.Module):
    """Pre-activation residual block (He et al. 2016): ``x + f(x)`` with ``f`` = [norm -> GELU -> 3x3 conv
    of dilation d] x 2 and an optional squeeze-and-excitation gate. A 3x3 kernel of dilation d spans
    2d + 1 px, so the receptive field grows at no cost."""

    def __init__(self, channels, dilation=1, norm="group", dropout=0.0, drop_path=0.0, se=True):
        super().__init__()
        d = int(dilation)
        bias = norm in ("none", None)
        layers = [norm_layer(norm, channels), nn.GELU(),
                  nn.Conv2d(channels, channels, kernel_size=3, padding=d, dilation=d, bias=bias),
                  norm_layer(norm, channels), nn.GELU()]
        if dropout and dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        layers.append(nn.Conv2d(channels, channels, kernel_size=3, padding=d, dilation=d, bias=bias))
        if se:
            layers.append(SqueezeExcite(channels))
        self.body = nn.Sequential(*layers)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        return x + self.drop_path(self.body(x))


class DilatedResNet(MaskedModel):
    """Masked flat ResNet: ``forward(x, mask) -> (B, n_bands, H, W)``.

    Parameters
    ----------
    width, n_blocks : int
        Feature channels and residual blocks; block i uses ``dilations[i % len(dilations)]``.
    dilations : tuple of int
    norm, dropout, drop_path, se
        Regularisation and the squeeze-and-excitation gate.

    The receptive field is ``3 + 4 * sum(dilations used)`` px: 183 px with 12 blocks and (1, 2, 4, 8).
    """

    def __init__(self, n_bands=2, n_context=0, width=64, n_blocks=12, dilations=(1, 2, 4, 8), norm="group", dropout=0.0,
                 drop_path=0.0, se=True):
        super().__init__(n_bands, n_context)
        if int(n_blocks) < 1:
            raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")
        self.dilations = [int(d) for d in (dilations or (1,))]
        if any(d < 1 for d in self.dilations):
            raise ValueError(f"dilations must be >= 1, got {dilations}")
        self.width, self.n_blocks = int(width), int(n_blocks)
        self.stem = nn.Conv2d(self.in_channels, self.width, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(*[ResBlock(self.width, self.dilations[i % len(self.dilations)], norm, dropout,
                                               float(drop_path), bool(se)) for i in range(self.n_blocks)])
        self.head = nn.Sequential(norm_layer(norm, self.width), nn.GELU(), nn.Conv2d(self.width, self.n_bands, kernel_size=1))

    @property
    def receptive_field(self):
        return 3 + 4 * sum(self.dilations[i % len(self.dilations)] for i in range(self.n_blocks))

    def forward(self, x, mask, ref=None, valid=None):
        return self.head(self.blocks(self.stem(self.prepare_input(x, mask))))
