#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The U-Nets that look at other frames of the same cube. A frame comes with ``n`` reference frames
    (chosen by the data stage so that a companion has moved by more than its width in them), each with
    its bands and a few tag channels (its rotation and time relative to the frame, whether the slot is
    filled). Four ways of using them. ``frame_attention`` hides only the frame and attends, pixel by
    pixel, to the features of the other frames at every level. ``sym_attention``, ``convlstm`` and
    ``conv3d`` send every frame of the group through the same U-Net and let them exchange information
    by attention among all of them, by a bidirectional ConvLSTM, or by 3-D convolutions; every frame is
    then filled. The context channels of the frame (statistics of the cube that leave out the frames
    near it in rotation) are given to the frame only and never to the other slots, because for slot j
    they can contain frame j itself, the very pixels that slot is asked to fill.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .base import MaskedModel
from .blocks import ConvBlock
from .unet import UNetBackbone

GROUP_MIXES = ("attention", "convlstm", "conv3d")


class RefEncoder(nn.Module):
    """Light copy of the U-Net encoder (one convolution per level) applied to every reference frame with
    the same weights: ``(N, S, H, W)`` -> feature maps of the ``depth`` levels and the bottleneck."""

    def __init__(self, in_channels, widths, norm="group"):
        super().__init__()
        self.enc, self.down = nn.ModuleList(), nn.ModuleList()
        ch = in_channels
        for w in widths[:-1]:
            self.enc.append(ConvBlock(ch, w, 1, norm))
            self.down.append(nn.Conv2d(w, w, kernel_size=3, stride=2, padding=1))
            ch = w
        self.bottleneck = ConvBlock(ch, widths[-1], 1, norm)

    def forward(self, x):
        feats = []
        for block, down in zip(self.enc, self.down):
            x = block(x)
            feats.append(x)
            x = down(x)
        feats.append(self.bottleneck(x))
        return feats


class FrameAttention(nn.Module):
    """Attention across the reference frames, pixel by pixel: at every position the feature of the frame
    is the query and the features of the ``n`` other frames at that position are the keys and values.
    A learned bias per slot, and a zero-initialised output so the network starts as the plain U-Net.
    ``valid`` (B, n) leaves the padded slots out; a position where no slot is valid receives nothing."""

    def __init__(self, channels, ref_channels, n_ref, heads=4, att_dim=None):
        super().__init__()
        self.n_ref, self.heads = int(n_ref), int(heads)
        a = int(att_dim or min(max(channels, 16), 128))
        self.att = max(self.heads, (a // self.heads) * self.heads)
        self.q = nn.Conv2d(channels, self.att, kernel_size=1)
        self.k = nn.Conv2d(ref_channels, self.att, kernel_size=1)
        self.v = nn.Conv2d(ref_channels, self.att, kernel_size=1)
        self.out = nn.Conv2d(self.att, channels, kernel_size=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.slot_bias = nn.Parameter(torch.zeros(1, self.n_ref, self.heads, 1, 1))

    def forward(self, x, ref, valid=None):
        B, _, h, w = x.shape
        n, H = self.n_ref, self.heads
        d = self.att // H
        q = self.q(x).reshape(B, 1, H, d, h, w)
        k = self.k(ref).reshape(B, n, H, d, h, w)
        v = self.v(ref).reshape(B, n, H, d, h, w)
        score = (q * k).sum(dim=3) / d**0.5 + self.slot_bias  # (B, n, H, h, w)
        if valid is not None:
            ok = valid[:, :, None, None, None]
            score = score.masked_fill(~ok, -1e4)
        wgt = torch.softmax(score, dim=1)
        if valid is not None:
            wgt = wgt * ok.to(wgt.dtype)
        return x + self.out((wgt.unsqueeze(3) * v).sum(dim=1).reshape(B, self.att, h, w))


class FrameAttentionUNet(MaskedModel):
    """U-Net of one frame whose skip maps and bottleneck are completed by attention to the reference
    frames: ``forward(x, mask, ref, valid) -> (B, n_bands, H, W)``.

    Parameters
    ----------
    n_ref : int
        Reference frames per sample.
    n_tags : int
        Tag channels per reference frame after its bands (``ref`` has ``n_bands + n_tags`` channels per slot).
    ref_width_div, heads : int
        Width of the reference encoder (U-Net widths divided by it) and heads of the attention.
    """

    needs_ref = True

    def __init__(self, n_bands=2, n_context=0, n_ref=4, n_tags=3, base_channels=32, depth=4, blocks_per_level=2,
                 max_channels=512, norm="group", dropout=0.0, drop_path=0.0, bottleneck_attention=False, attention_grid=12,
                 ref_width_div=2, heads=4):
        super().__init__(n_bands, n_context)
        self.n_ref, self.n_tags = int(n_ref), int(n_tags)
        self.net = UNetBackbone(self.in_channels, self.n_bands, base_channels, depth, blocks_per_level, max_channels,
                                norm, dropout, drop_path, bottleneck_attention, attention_grid)
        rw = [max(16, w // max(int(ref_width_div), 1)) for w in self.net.widths]
        self.ref_encoder = RefEncoder(self.n_bands + self.n_tags, rw, norm)
        self.fuse = nn.ModuleList([FrameAttention(w, r, self.n_ref, heads) for w, r in zip(self.net.widths, rw)])

    def check_ref(self, ref, x):
        if ref is None:
            raise ValueError("this model needs the reference frames ref (B, n, S, H, W)")
        S = self.n_bands + self.n_tags
        if ref.ndim != 5 or ref.shape[0] != x.shape[0] or ref.shape[1] != self.n_ref or ref.shape[2] != S:
            raise ValueError(f"ref must be (B, {self.n_ref}, {S}, H, W), got {tuple(ref.shape)}")

    def forward(self, x, mask, ref=None, valid=None):
        self.check_ref(ref, x)
        B, n, S, H, W = ref.shape
        feats = self.ref_encoder(ref.reshape(B * n, S, H, W))
        ok = None if valid is None else valid.to(torch.bool)
        h = self.prepare_input(x, mask)
        skips = []
        net = self.net
        for i, (block, down) in enumerate(zip(net.enc, net.down)):
            h = block(h)
            skips.append(self.fuse[i](h, feats[i], ok))
            h = down(h)
        h = self.fuse[net.depth](net.bottleneck(h), feats[net.depth], ok)
        if net.attn is not None:
            h = net.attn(h)
        return net.decode(h, skips)


class SymFrameAttention(nn.Module):
    """Attention among all the frames of a group, pixel by pixel: each frame is a query and the other
    frames are its keys and values, never itself (what a frame takes here comes from the rest of the
    cube). Zero-initialised output. ``valid`` (B, F): frames without data are no key."""

    def __init__(self, channels, heads=4, att_dim=None):
        super().__init__()
        self.heads = int(heads)
        a = int(att_dim or min(max(channels, 16), 128))
        self.att = max(self.heads, (a // self.heads) * self.heads)
        self.q = nn.Conv2d(channels, self.att, kernel_size=1)
        self.k = nn.Conv2d(channels, self.att, kernel_size=1)
        self.v = nn.Conv2d(channels, self.att, kernel_size=1)
        self.out = nn.Conv2d(self.att, channels, kernel_size=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, B, n, valid=None):
        _, _, h, w = x.shape
        H, d = self.heads, self.att // self.heads

        def tok(t):  # (B * n, a, h, w) -> (B, H, h * w, n, d)
            return t.reshape(B, n, H, d, h * w).permute(0, 2, 4, 1, 3)

        q, k, v = tok(self.q(x)), tok(self.k(x)), tok(self.v(x))
        score = q @ k.transpose(-1, -2) / d**0.5  # (B, H, h * w, n, n)
        keys = ~torch.eye(n, dtype=torch.bool, device=x.device)[None].expand(B, -1, -1)
        if valid is not None:
            keys = keys & valid[:, None, :]
        keys = keys[:, None, None]
        wgt = torch.softmax(score.masked_fill(~keys, -1e4), dim=-1) * keys.to(score.dtype)
        mix = (wgt @ v).permute(0, 3, 1, 4, 2).reshape(B * n, self.att, h, w)
        return x + self.out(mix)


class ConvLSTMMix(nn.Module):
    """Bidirectional convolutional LSTM along the frames of a group (which must come in time order): one
    pass forward and one backward over the feature maps, the hidden states projected back and added to
    the features (zero-initialised). Padded frames at the end of the sequence carry zeros."""

    def __init__(self, channels):
        super().__init__()
        self.hid = max(8, int(channels) // 2)
        self.fw = nn.Conv2d(channels + self.hid, 4 * self.hid, kernel_size=3, padding=1)
        self.bw = nn.Conv2d(channels + self.hid, 4 * self.hid, kernel_size=3, padding=1)
        self.out = nn.Conv2d(2 * self.hid, channels, kernel_size=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _run(self, cell, xs, keep):
        B, n = xs.shape[:2]
        h = xs.new_zeros(B, self.hid, *xs.shape[-2:])
        c = torch.zeros_like(h)
        out = []
        for t in range(n):
            i, f, o, g = cell(torch.cat([xs[:, t], h], dim=1)).chunk(4, dim=1)
            c_new = torch.sigmoid(f + 1.0) * c + torch.sigmoid(i) * torch.tanh(g)
            h_new = torch.sigmoid(o) * torch.tanh(c_new)
            k = keep[:, t, None, None, None].to(h.dtype)  # a padded frame leaves the state as it is
            c, h = k * c_new + (1 - k) * c, k * h_new + (1 - k) * h
            out.append(h)
        return torch.stack(out, dim=1)

    def forward(self, x, B, n, valid=None):
        xs = x.reshape(B, n, *x.shape[1:])
        keep = torch.ones(B, n, dtype=torch.bool, device=x.device) if valid is None else valid
        hs = torch.cat([self._run(self.fw, xs, keep), self._run(self.bw, xs.flip(1), keep.flip(1)).flip(1)], dim=2)
        return x + self.out(hs.reshape(B * n, 2 * self.hid, *x.shape[-2:]))


class _NoMix(nn.Module):
    def forward(self, x, B, n, valid=None):
        return x


class FrameMixUNet(UNetBackbone):
    """The 2-D U-Net applied to every frame of a group, the frames exchanging information after every
    encoder level and the bottleneck: ``(B, F, Cin, H, W) -> (B, F, Cout, H, W)``. ``mix`` = ``attention``
    (SymFrameAttention at every level) or ``convlstm`` (at the bottleneck and the two coarsest levels; a
    recurrent pass at full resolution would cost more than the U-Net itself)."""

    def __init__(self, in_channels, out_channels, mix="attention", heads=4, **kwargs):
        super().__init__(in_channels, out_channels, **kwargs)
        if mix == "attention":
            mixers = [SymFrameAttention(w, heads) for w in self.widths]
        elif mix == "convlstm":
            mixers = [ConvLSTMMix(w) if i >= self.depth - 2 else _NoMix() for i, w in enumerate(self.widths)]
        else:
            raise ValueError(f"mix must be attention|convlstm, got {mix!r}")
        self.mix = nn.ModuleList(mixers)

    def forward(self, x, valid=None):
        B, F_ = x.shape[:2]
        x = x.reshape(B * F_, *x.shape[2:])
        skips = []
        for i, (block, down) in enumerate(zip(self.enc, self.down)):
            x = self.mix[i](block(x), B, F_, valid)
            skips.append(x)
            x = down(x)
        x = self.mix[self.depth](self.bottleneck(x), B, F_, valid)
        if self.attn is not None:
            x = self.attn(x)
        x = self.decode(x, skips)
        return x.reshape(B, F_, *x.shape[1:])


class UNet3DBackbone(nn.Module):
    """U-Net with 3-D convolutions over (frame, y, x): ``(B, F, Cin, H, W) -> (B, F, Cout, H, W)``, the
    frames in time order along the depth axis. Only the image axes are halved and doubled."""

    def __init__(self, in_channels, out_channels, base_channels=32, depth=4, blocks_per_level=2, max_channels=512,
                 norm="group", dropout=0.0, drop_path=0.0):
        super().__init__()
        self.depth = int(depth)
        self.widths = [min(int(base_channels) * 2**i, int(max_channels)) for i in range(self.depth + 1)]
        dp = float(drop_path)
        self.enc, self.down = nn.ModuleList(), nn.ModuleList()
        ch = in_channels
        for i in range(self.depth):
            self.enc.append(ConvBlock(ch, self.widths[i], blocks_per_level, norm, dropout, dp, dims=3))
            self.down.append(nn.Conv3d(self.widths[i], self.widths[i], kernel_size=3, stride=(1, 2, 2), padding=1))
            ch = self.widths[i]
        self.bottleneck = ConvBlock(ch, self.widths[self.depth], blocks_per_level, norm, dropout, dp, dims=3)
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        ch = self.widths[self.depth]
        for i in reversed(range(self.depth)):
            self.up.append(nn.Conv3d(ch, self.widths[i], kernel_size=3, padding=1))
            self.dec.append(ConvBlock(2 * self.widths[i], self.widths[i], blocks_per_level, norm, dropout, dp, dims=3))
            ch = self.widths[i]
        self.head = nn.Conv3d(ch, out_channels, kernel_size=1)

    def forward(self, x, valid=None):
        x = x.transpose(1, 2)  # (B, C, F, H, W)
        skips = []
        for block, down in zip(self.enc, self.down):
            x = block(x)
            skips.append(x)
            x = down(x)
        x = self.bottleneck(x)
        for up, block in zip(self.up, self.dec):
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)
            x = block(torch.cat([up(x), skip], dim=1))
        return self.head(x).transpose(1, 2)


class GroupUNet(MaskedModel):
    """Base of the models that fill every frame of a group: ``forward(x, mask, ref, valid) ->
    (B, n + 1, n_bands, H, W)``, the frame first and its ``n`` reference frames in the order of ``ref``.

    Every slot enters the network with its bands (hidden pixels replaced by the token), its mask
    channels, its tags and the context channels; the frame carries a learned tag vector and the only
    non-zero context. ``mask`` is ``(B, n_bands, H, W)`` for the same pixels hidden in every frame, or
    ``(B, n + 1, n_bands, H, W)`` for one mask per frame (zeros in the reference slots hide the frame
    only). Padded slots (``valid`` False) have their input zeroed, are no key in the attention, leave the
    ConvLSTM state as it is and sit at the end of the sequence for the 3-D convolutions.

    Parameters
    ----------
    mix : str
        ``attention`` (symmetric frame attention), ``convlstm`` or ``conv3d``.
    time_tag : int or None
        Index of the tag channel that holds the time of a reference frame relative to the frame; the
        recurrent and 3-D networks sort the group by it (the frame at time 0). None keeps the slot order.
    """

    fills_all_frames = True
    needs_ref = True

    def __init__(self, n_bands=2, n_context=0, n_ref=4, n_tags=3, mix="attention", time_tag=1, base_channels=32, depth=4,
                 blocks_per_level=2, max_channels=512, norm="group", dropout=0.0, drop_path=0.0, heads=4):
        super().__init__(n_bands, n_context)
        if mix not in GROUP_MIXES:
            raise ValueError(f"mix must be one of {GROUP_MIXES}, got {mix!r}")
        self.n_ref, self.n_tags, self.mix = int(n_ref), int(n_tags), str(mix)
        self.time_tag = None if (time_tag is None or self.n_tags == 0) else int(time_tag)
        if self.time_tag is not None and not 0 <= self.time_tag < self.n_tags:
            raise ValueError(f"time_tag {time_tag} outside the {self.n_tags} tag channels")
        self.own_tag = nn.Parameter(torch.zeros(1, 1, self.n_tags, 1, 1))  # how the frame marks itself
        cin = self.in_channels + self.n_tags
        common = dict(base_channels=base_channels, depth=depth, blocks_per_level=blocks_per_level, max_channels=max_channels,
                      norm=norm, dropout=dropout, drop_path=drop_path)
        if self.mix == "conv3d":
            self.net = UNet3DBackbone(cin, self.n_bands, **common)
        else:
            self.net = FrameMixUNet(cin, self.n_bands, mix=self.mix, heads=heads, **common)

    def group_masks(self, mask, x, n_frames):
        """Masks of every frame of the group as a boolean ``(B, F, n_bands, H, W)``."""
        if mask.ndim == 5:
            if mask.shape[1] != n_frames:
                raise ValueError(f"mask has {mask.shape[1]} frames, the group {n_frames}")
            return torch.stack([self.expand_mask(mask[:, f], x) for f in range(n_frames)], dim=1)
        return self.expand_mask(mask, x)[:, None].expand(-1, n_frames, -1, -1, -1)

    def forward(self, x, mask, ref=None, valid=None):
        if ref is None:
            raise ValueError("this model needs the reference frames ref (B, n, S, H, W)")
        C, R = self.n_bands, self.n_context
        B, n, S, H, W = ref.shape
        if n != self.n_ref or S != C + self.n_tags:
            raise ValueError(f"ref must be (B, {self.n_ref}, {C + self.n_tags}, H, W), got {tuple(ref.shape)}")
        bands_x, ctx_x = self.split(x)
        F_ = n + 1
        bands = torch.cat([bands_x[:, None], ref[:, :, :C]], dim=1)  # (B, F, C, H, W)
        masks = self.group_masks(mask, x, F_)
        data = torch.where(masks, self.mask_token.to(bands.dtype)[:, None].expand_as(bands), bands)
        tags = torch.cat([self.own_tag.to(bands.dtype).expand(B, 1, -1, H, W), ref[:, :, C:]], dim=1)
        ctx = bands.new_zeros(B, F_, R, H, W)
        ctx[:, 0] = ctx_x  # the statistics belong to the frame; the other slots never see them
        inp = torch.cat([data, masks.to(bands.dtype), tags, ctx], dim=2)
        ok = torch.ones(B, F_, dtype=torch.bool, device=x.device)
        if valid is not None:
            ok[:, 1:] = valid.to(torch.bool)
        inp = inp * ok[:, :, None, None, None].to(inp.dtype)
        if self.mix in ("conv3d", "convlstm"):
            # time order, the frame at time 0 and the padded slots last
            key = torch.zeros(B, F_, device=x.device)
            if self.time_tag is not None:
                key[:, 1:] = ref[:, :, C + self.time_tag].mean(dim=(-1, -2)).float()
            else:
                key[:, 1:] = torch.arange(1, F_, device=x.device, dtype=torch.float32)
            key = key.masked_fill(~ok, float("inf"))
            order = key.argsort(dim=1, stable=True)
            back = order.argsort(dim=1)
            ix = order[:, :, None, None, None]
            out = self.net(inp.gather(1, ix.expand(-1, -1, *inp.shape[2:])), ok.gather(1, order))
            return out.gather(1, back[:, :, None, None, None].expand(-1, -1, *out.shape[2:]))
        return self.net(inp, ok)


class SymAttentionUNet(GroupUNet):
    """Every frame through the U-Net, mixed by attention among all of them (registry ``unet_sym_attention``)."""

    fixed_kwargs = ("mix",)  # set by the class, not a configuration option

    def __init__(self, n_bands=2, n_context=0, n_ref=4, n_tags=3, time_tag=1, **kwargs):
        super().__init__(n_bands, n_context, n_ref, n_tags, mix="attention", time_tag=time_tag, **kwargs)


class ConvLSTMUNet(GroupUNet):
    """Every frame through the U-Net, mixed by a bidirectional ConvLSTM in time order (registry ``unet_convlstm``)."""

    fixed_kwargs = ("mix", "heads")

    def __init__(self, n_bands=2, n_context=0, n_ref=4, n_tags=3, time_tag=1, **kwargs):
        kwargs.pop("heads", None)
        super().__init__(n_bands, n_context, n_ref, n_tags, mix="convlstm", time_tag=time_tag, **kwargs)


class UNet3D(GroupUNet):
    """The group as a (frame, y, x) volume through 3-D convolutions, in time order (registry ``unet3d``)."""

    fixed_kwargs = ("mix", "heads")

    def __init__(self, n_bands=2, n_context=0, n_ref=4, n_tags=3, time_tag=1, **kwargs):
        kwargs.pop("heads", None)
        super().__init__(n_bands, n_context, n_ref, n_tags, mix="conv3d", time_tag=time_tag, **kwargs)
