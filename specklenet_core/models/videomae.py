#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    VideoMAE (Tong et al. 2022) on a window of consecutive frames of a cube. A token is a tubelet, a few
    frames of one patch, embedded by a 3-D convolution; attention is joint over space and time. The masks
    are tubes, the same spatial pattern along the whole window, which removes the shortcut of copying a
    hidden patch from the neighbouring frame where the speckles have barely changed. The encoder and the
    decoder are those of the MAE, with the same handling of partially hidden tokens and of variable
    counts of hidden tokens.
"""

import torch
import torch.nn.functional as F
from torch import nn

from ..masking.coverage import token_to_pixel_mask, tube_mask
from .base import MaskedModel
from .blocks import PosEmbed2D, TransformerBlock, drop_path_rates
from .mae import encode_visible, fill_tokens


class TubeletEmbed(nn.Module):
    """``(B, C, T, H, W)`` -> ``(B, N, dim)`` tokens of ``tubelet x patch x patch`` voxels, time slowest."""

    def __init__(self, in_channels, dim, patch, tubelet):
        super().__init__()
        self.patch, self.tubelet = int(patch), int(tubelet)
        self.proj = nn.Conv3d(in_channels, dim, kernel_size=(self.tubelet, self.patch, self.patch),
                              stride=(self.tubelet, self.patch, self.patch))

    def grid(self, T, H, W):
        if T % self.tubelet or H % self.patch or W % self.patch:
            raise ValueError(f"window {T} x {H} x {W} is not a multiple of the tubelet {self.tubelet} and patch {self.patch}")
        return T // self.tubelet, H // self.patch, W // self.patch

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class VideoMAE(MaskedModel):
    """Masked autoencoder of a window of frames: ``forward(x, mask) -> (B, T, n_bands, H, W)``.

    Parameters
    ----------
    window, tubelet, patch : int
        Frames of a window (the temporal positional embedding is sized for it and interpolated
        otherwise), frames per token and side of a token.
    embed_dim, depth, heads, decoder_dim, decoder_depth, decoder_heads, mlp_ratio, dropout, drop_path, grid
        As for the MAE.

    ``x`` is ``(B, T, n_bands + n_context, H, W)``; ``mask`` is ``(B, n_bands, H, W)``, one spatial pattern
    repeated along the window (tube masking), or ``(B, T, n_bands, H, W)``, in which case a token is hidden
    when any pixel of any of its frames is. The pixels actually hidden, whole tubelets, are given by
    ``predicted_mask``. The whole window is predicted (``window_based``).
    """

    window_based = True

    def __init__(self, n_bands=1, n_context=0, window=16, tubelet=2, patch=16, embed_dim=384, depth=8, heads=6,
                 decoder_dim=192, decoder_depth=4, decoder_heads=6, mlp_ratio=4.0, dropout=0.0, drop_path=0.0, grid=12):
        super().__init__(n_bands, n_context)
        self.window, self.tubelet, self.patch = int(window), int(tubelet), int(patch)
        if self.window % self.tubelet:
            raise ValueError(f"window {window} is not a multiple of the tubelet {tubelet}")
        n_t = self.window // self.tubelet
        self.embed = TubeletEmbed(self.in_channels, embed_dim, self.patch, self.tubelet)
        self.pos = PosEmbed2D(embed_dim, grid)
        self.time_pos = nn.Parameter(torch.zeros(1, n_t, embed_dim))
        nn.init.trunc_normal_(self.time_pos, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, heads, mlp_ratio, dropout, r)
                                     for r in drop_path_rates(depth, drop_path)])
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, decoder_dim)
        self.hidden_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        nn.init.trunc_normal_(self.hidden_token, std=0.02)
        self.dec_pos = PosEmbed2D(decoder_dim, grid)
        self.dec_time_pos = nn.Parameter(torch.zeros(1, n_t, decoder_dim))
        nn.init.trunc_normal_(self.dec_time_pos, std=0.02)
        self.side_embed = TubeletEmbed(self.n_bands + self.n_context, decoder_dim, self.patch, self.tubelet)
        self.dec_blocks = nn.ModuleList([TransformerBlock(decoder_dim, decoder_heads, mlp_ratio, dropout)
                                         for _ in range(int(decoder_depth))])
        self.dec_norm = nn.LayerNorm(decoder_dim)
        self.head = nn.Linear(decoder_dim, self.n_bands * self.tubelet * self.patch * self.patch)

    @staticmethod
    def _space_time_pos(pos, time_pos, n_t, h, w):
        """``(1, n_t h w, D)``: spatial embedding plus temporal embedding (interpolated to ``n_t``)."""
        tp = time_pos
        if tp.shape[1] != n_t:
            tp = F.interpolate(tp.transpose(1, 2), size=n_t, mode="linear", align_corners=False).transpose(1, 2)
        sp = pos.tokens(h, w)  # (1, h w, D)
        return (tp[:, :, None, :] + sp[:, None, :, :]).reshape(1, n_t * h * w, -1)

    def token_mask(self, mask, T):
        """Boolean ``(B, n_bands, T / tubelet, h, w)`` token mask of a pixel mask."""
        return tube_mask(mask.to(torch.bool), self.patch, self.tubelet, T)

    def predicted_mask(self, mask, T):
        """Pixels hidden and predicted for ``mask``, as a boolean ``(B, T, n_bands, H, W)``."""
        tok = self.token_mask(mask, T)  # (B, C, n_t, h, w)
        B, C, n_t, h, w = tok.shape
        px = token_to_pixel_mask(tok.reshape(B, C * n_t, h, w), self.patch).reshape(B, C, n_t, h * self.patch, w * self.patch)
        return px.repeat_interleave(self.tubelet, dim=2).transpose(1, 2)

    def forward(self, x, mask, ref=None, valid=None):
        if x.ndim != 5:
            raise ValueError(f"expected a window (B, T, {self.n_bands + self.n_context}, H, W), got {tuple(x.shape)}")
        B, T, Cin, H, W = x.shape
        C = self.n_bands
        n_t, h, w = self.embed.grid(T, H, W)
        px = self.predicted_mask(mask, T)  # (B, T, C, H, W), whole tubelets
        inp = self.prepare_input(x.reshape(B * T, Cin, H, W), px.reshape(B * T, C, H, W))
        inp = inp.reshape(B, T, -1, H, W).transpose(1, 2)  # (B, 2C + R, T, H, W)
        tok = self.token_mask(mask, T)
        hidden_all = tok.all(dim=1).flatten(1)  # (B, N) in (t, i, j) order, as the embedding
        tokens = self.embed(inp) + self._space_time_pos(self.pos, self.time_pos, n_t, h, w)
        enc, ids_keep, pad = encode_visible(tokens, hidden_all, self.blocks, self.norm)
        d = fill_tokens(self.proj(enc), ids_keep, pad, self.hidden_token, n_t * h * w)
        side = torch.cat([px.reshape(B, T, C, H, W).to(d.dtype), x[:, :, C:]], dim=2).transpose(1, 2)
        d = d + self.side_embed(side) + self._space_time_pos(self.dec_pos, self.dec_time_pos, n_t, h, w)
        for block in self.dec_blocks:
            d = block(d)
        out = self.head(self.dec_norm(d))  # (B, N, S P P C)
        out = out.reshape(B, n_t, h, w, self.tubelet, self.patch, self.patch, C).permute(0, 1, 4, 7, 2, 5, 3, 6)
        return out.reshape(B, T, C, H, W)
