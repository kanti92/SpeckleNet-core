#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The contract every inpainting network follows. A network receives a batch of frames whose first
    channels are the spectral bands and whose remaining channels are context (statistics of the cube),
    plus a boolean mask of the pixels hidden from it; it returns its prediction of the bands. The hidden
    pixels are replaced by a learned value per band and the mask itself is appended as one channel per
    band, so the network always knows what it is asked to fill. Networks know nothing about files,
    cubes, normalisation or losses.
"""

import torch
from torch import nn


class MaskedModel(nn.Module):
    """Base class of the masked networks.

    Parameters
    ----------
    n_bands : int
        Spectral bands, the data channels that are hidden and predicted.
    n_context : int
        Context channels that follow the bands in the input and are never hidden.

    Attributes
    ----------
    fills_all_frames : bool
        True when the output is ``(B, n + 1, n_bands, H, W)``, a prediction for the frame and for each of
        its ``n`` reference frames (the symmetric time models).
    needs_ref : bool
        True when ``forward`` requires the reference frames ``ref``.
    patch_based : bool
        True for the networks that work on small patches around a position instead of whole frames.
    """

    fills_all_frames = False
    needs_ref = False
    patch_based = False

    def __init__(self, n_bands=2, n_context=0):
        super().__init__()
        self.n_bands = int(n_bands)
        self.n_context = int(n_context)
        # value written in the hidden pixels of each band; zero at the start, the mean of normalised frames
        self.mask_token = nn.Parameter(torch.zeros(1, self.n_bands, 1, 1))

    @property
    def in_channels(self):
        """Channels after ``prepare_input``: bands, context, one mask channel per band."""
        return 2 * self.n_bands + self.n_context

    def expand_mask(self, mask, x):
        """Any mask as a boolean ``(B, n_bands, H, W)``: a ``(B, H, W)`` or ``(B, 1, H, W)`` mask hides the
        same pixels in every band."""
        m = mask.to(device=x.device, dtype=torch.bool)
        if m.ndim == 3:
            m = m[:, None]
        if m.shape[1] == 1 and self.n_bands > 1:
            m = m.expand(-1, self.n_bands, -1, -1)
        if m.shape[1] != self.n_bands or m.shape[-2:] != x.shape[-2:]:
            raise ValueError(f"mask of shape {tuple(m.shape)} for an input of shape {tuple(x.shape)}")
        return m

    def split(self, x):
        """``x`` as ``(bands (B, C, H, W), context (B, R, H, W))``, checking the channel count."""
        expected = self.n_bands + self.n_context
        if x.ndim != 4 or x.shape[1] != expected:
            raise ValueError(f"expected (B, {expected}, H, W) ({self.n_bands} bands + {self.n_context} context), "
                             f"got {tuple(x.shape)}")
        return x[:, : self.n_bands], x[:, self.n_bands :]

    def prepare_input(self, x, mask):
        """Network input ``(B, 2 n_bands + n_context, H, W)``: the bands with the hidden pixels replaced by
        the learned token, the context channels untouched, and the mask as one float channel per band."""
        bands, context = self.split(x)
        m = self.expand_mask(mask, x)
        data = torch.where(m, self.mask_token.to(bands.dtype).expand_as(bands), bands)
        return torch.cat([data, context, m.to(bands.dtype)], dim=1)

    def forward(self, x, mask, ref=None, valid=None):
        """Prediction of the bands of ``x`` with the pixels of ``mask`` hidden.

        Parameters
        ----------
        x : torch.Tensor (B, n_bands + n_context, H, W)
        mask : torch.BoolTensor (B, n_bands, H, W)
            True where the pixel is hidden from the network.
        ref : torch.Tensor (B, n, S, H, W), optional
            Reference frames of the same cube for the time models (``S`` = bands + tag channels).
        valid : torch.BoolTensor (B, n), optional
            False for padded reference slots.

        Returns
        -------
        torch.Tensor (B, n_bands, H, W), or (B, n + 1, n_bands, H, W) when ``fills_all_frames``.
        """
        raise NotImplementedError

    def predict_batch(self, x, mask, ref=None, valid=None):
        """``forward`` without gradients in evaluation mode, the training flag restored afterwards (so a
        prediction during training leaves the model as it was)."""
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                return self.forward(x, mask, ref=ref, valid=valid)
        finally:
            self.train(was_training)

    def count_parameters(self, trainable_only=True):
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)
