#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The masked autoencoder (He et al. 2022) adapted to frames with two bands and context channels. The
    frame is cut into patches; the patches hidden in every band are dropped from the encoder and the
    rest, hidden pixels replaced by the token and flagged by the mask channels, go through a ViT. The
    decoder puts a learned mask token at the dropped positions, adds to every token an embedding of the
    patch's own mask and context channels (a hidden patch still knows how it looks on average in the
    cube) and predicts the pixels of the bands. The number of hidden patches may differ between the
    samples of a batch (the stratified annular masks do), which the encoder handles with key padding.
    The cross-attention variant also encodes whole reference frames of the cube and lets the decoder
    look them up.
"""

import torch
from torch import nn

from ..masking.coverage import pixel_to_token_mask
from .base import MaskedModel
from .blocks import CrossBlock, PatchEmbed, PosEmbed2D, TransformerBlock, drop_path_rates


def encode_visible(tokens, hidden, blocks, norm):
    """Run the transformer ``blocks`` on the visible tokens only.

    The visible tokens of every sample are gathered first; since their number may differ between the
    samples, the sequence is padded to the largest count with hidden tokens that are excluded from the
    keys (``pad`` True) and whose outputs are discarded.

    Returns
    -------
    enc : (B, Nk, D) encoded tokens, ids_keep : (B, Nk) their positions, pad : (B, Nk) bool
    """
    B, N, D = tokens.shape
    order = hidden.to(torch.int64).argsort(dim=1, stable=True)  # visible first, original order kept
    n_keep = max(1, int((~hidden).sum(dim=1).max()))
    ids_keep = order[:, :n_keep]
    pad = hidden.gather(1, ids_keep)
    all_pad = pad.all(dim=1)  # a sample with nothing visible keeps one slot, or the attention has no key
    pad = pad & ~all_pad[:, None]
    x = tokens.gather(1, ids_keep[..., None].expand(-1, -1, D))
    for block in blocks:
        x = block(x, key_padding_mask=pad)
    return norm(x), ids_keep, pad


def fill_tokens(enc, ids_keep, pad, mask_token, n_tokens):
    """The full sequence ``(B, N, D)``: the learned ``mask_token`` everywhere, the encoded tokens at
    their positions (padded slots keep the mask token)."""
    B, Nk, D = enc.shape
    full = mask_token.expand(B, n_tokens, D).clone()
    enc = torch.where(pad[..., None], mask_token.expand(B, Nk, D), enc)
    return full.scatter(1, ids_keep[..., None].expand(-1, -1, D), enc)


def unpatchify(x, n_bands, patch, h, w):
    """``(B, h w, C P P)`` -> ``(B, C, h P, w P)``."""
    B = x.shape[0]
    x = x.reshape(B, h, w, n_bands, patch, patch).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(B, n_bands, h * patch, w * patch)


class RefTokenEncoder(nn.Module):
    """Encoder of whole reference frames, the memory of the cross-attention decoder: patch embedding of
    the ``S`` channels of every frame, positional embedding, a learned embedding per slot and ``depth``
    transformer blocks with shared weights. ``(B, n, S, H, W)`` -> ``(B, n N, D)``."""

    def __init__(self, in_channels, dim, patch, n_ref, depth=2, heads=8, mlp_ratio=4.0, dropout=0.0, grid=24):
        super().__init__()
        self.n_ref = int(n_ref)
        self.embed = PatchEmbed(in_channels, dim, patch)
        self.pos = PosEmbed2D(dim, grid)
        self.slot = nn.Parameter(torch.zeros(1, self.n_ref, 1, dim))
        nn.init.trunc_normal_(self.slot, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, mlp_ratio, dropout) for _ in range(int(depth))])
        self.norm = nn.LayerNorm(dim)

    def forward(self, ref):
        B, n, S, H, W = ref.shape
        h, w = self.embed.grid(H, W)
        x = self.embed(ref.reshape(B * n, S, H, W)) + self.pos.tokens(h, w)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x).reshape(B, n, h * w, -1) + self.slot
        return x.reshape(B, n * h * w, -1)


class MAE(MaskedModel):
    """Masked autoencoder of one frame: ``forward(x, mask) -> (B, n_bands, H, W)``.

    Parameters
    ----------
    patch : int
        Side of the patches; the frame size must be a multiple of it.
    embed_dim, depth, heads : int
        Encoder width, blocks and heads.
    decoder_dim, decoder_depth, decoder_heads : int
        Decoder width, blocks and heads.
    mlp_ratio, dropout, drop_path : float
        MLP width ratio, dropout and the final stochastic-depth rate of the encoder (linear schedule).
    grid : int
        Side of the positional embeddings (interpolated to the token grid at hand).
    """

    def __init__(self, n_bands=2, n_context=0, patch=8, embed_dim=256, depth=6, heads=8, decoder_dim=128, decoder_depth=4,
                 decoder_heads=8, mlp_ratio=4.0, dropout=0.0, drop_path=0.0, grid=24):
        super().__init__(n_bands, n_context)
        self.patch = int(patch)
        self.embed = PatchEmbed(self.in_channels, embed_dim, self.patch)
        self.pos = PosEmbed2D(embed_dim, grid)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, heads, mlp_ratio, dropout, r)
                                     for r in drop_path_rates(depth, drop_path)])
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, decoder_dim)
        self.hidden_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        nn.init.trunc_normal_(self.hidden_token, std=0.02)
        self.dec_pos = PosEmbed2D(decoder_dim, grid)
        # what every decoder token knows about its own patch: which bands are hidden and the context there
        self.side_embed = PatchEmbed(self.n_bands + self.n_context, decoder_dim, self.patch)
        self.dec_blocks = self.make_decoder_blocks(decoder_dim, decoder_depth, decoder_heads, mlp_ratio, dropout)
        self.dec_norm = nn.LayerNorm(decoder_dim)
        self.head = nn.Linear(decoder_dim, self.n_bands * self.patch * self.patch)

    def make_decoder_blocks(self, dim, depth, heads, mlp_ratio, dropout):
        return nn.ModuleList([TransformerBlock(dim, heads, mlp_ratio, dropout) for _ in range(int(depth))])

    def encode(self, x, mask):
        """Encoder: ``(enc, ids_keep, pad, token grid (h, w), mask (B, C, H, W), context)``."""
        m = self.expand_mask(mask, x)
        inp = self.prepare_input(x, m)
        H, W = x.shape[-2:]
        h, w = self.embed.grid(H, W)
        hidden_all = pixel_to_token_mask(m, self.patch).all(dim=1).flatten(1)  # dropped: hidden in every band
        tokens = self.embed(inp) + self.pos.tokens(h, w)
        enc, ids_keep, pad = encode_visible(tokens, hidden_all, self.blocks, self.norm)
        return enc, ids_keep, pad, (h, w), m, x[:, self.n_bands :]

    def decoder_input(self, enc, ids_keep, pad, grid, m, context):
        h, w = grid
        d = fill_tokens(self.proj(enc), ids_keep, pad, self.hidden_token, h * w)
        side = torch.cat([m.to(d.dtype), context], dim=1)
        return d + self.side_embed(side) + self.dec_pos.tokens(h, w)

    def decode(self, d, grid, memory=None, memory_pad=None):
        for block in self.dec_blocks:
            d = block(d) if memory is None else block(d, memory, memory_pad)
        return unpatchify(self.head(self.dec_norm(d)), self.n_bands, self.patch, *grid)

    def forward(self, x, mask, ref=None, valid=None):
        enc, ids_keep, pad, grid, m, context = self.encode(x, mask)
        return self.decode(self.decoder_input(enc, ids_keep, pad, grid, m, context), grid)


class MAECross(MAE):
    """MAE whose decoder cross-attends to the tokens of ``n_ref`` whole reference frames of the cube
    (``forward(x, mask, ref, valid)``); ``valid`` (B, n) removes padded slots from the memory. The
    reference frames are encoded independently of the frame and only the frame is predicted."""

    needs_ref = True

    def __init__(self, n_bands=2, n_context=0, n_ref=4, n_tags=3, ref_depth=2, patch=8, embed_dim=256, depth=6, heads=8,
                 decoder_dim=128, decoder_depth=4, decoder_heads=8, mlp_ratio=4.0, dropout=0.0, drop_path=0.0, grid=24):
        self.n_ref, self.n_tags = int(n_ref), int(n_tags)
        super().__init__(n_bands, n_context, patch, embed_dim, depth, heads, decoder_dim, decoder_depth, decoder_heads,
                         mlp_ratio, dropout, drop_path, grid)
        self.ref_encoder = RefTokenEncoder(self.n_bands + self.n_tags, decoder_dim, self.patch, self.n_ref, ref_depth,
                                           decoder_heads, mlp_ratio, dropout, grid)

    def make_decoder_blocks(self, dim, depth, heads, mlp_ratio, dropout):
        return nn.ModuleList([CrossBlock(dim, heads, mlp_ratio, dropout) for _ in range(int(depth))])

    def forward(self, x, mask, ref=None, valid=None):
        if ref is None:
            raise ValueError("this model needs the reference frames ref (B, n, S, H, W)")
        S = self.n_bands + self.n_tags
        if ref.ndim != 5 or ref.shape[1] != self.n_ref or ref.shape[2] != S:
            raise ValueError(f"ref must be (B, {self.n_ref}, {S}, H, W), got {tuple(ref.shape)}")
        enc, ids_keep, pad, grid, m, context = self.encode(x, mask)
        memory = self.ref_encoder(ref)
        memory_pad = None
        if valid is not None:
            n_tok = memory.shape[1] // self.n_ref
            ok = valid.to(torch.bool)
            memory_pad = (~ok)[:, :, None].expand(-1, -1, n_tok).reshape(ok.shape[0], -1)
            if bool(memory_pad.all(dim=1).any()):  # no valid slot at all: the memory is left out for everyone
                memory_pad = memory_pad & ~memory_pad.all(dim=1)[:, None]
                memory = memory * ok.any(dim=1)[:, None, None].to(memory.dtype)
        d = self.decoder_input(enc, ids_keep, pad, grid, m, context)
        return self.decode(d, grid, memory, memory_pad)
