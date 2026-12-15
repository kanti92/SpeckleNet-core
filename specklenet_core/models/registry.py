#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The names under which the configuration refers to the networks, and how a network is built from a
    name and keyword arguments. The defaults of every constructor are those of the research code, so a
    configuration only has to spell what differs from them.
"""

import inspect

from .construct import ConStruct
from .diffusion import DiffusionUNet
from .mae import MAE, MAECross
from .resnet import DilatedResNet
from .temporal import ConvLSTMUNet, FrameAttentionUNet, SymAttentionUNet, UNet3D
from .unet import UNet
from .unetpp import UNetPlusPlus
from .video_diffusion import VideoDiffusion
from .vae import VAE
from .videomae import VideoMAE

MODELS = {
    "unet": UNet,
    "unet_diffusion": DiffusionUNet,
    "unet_frame_attention": FrameAttentionUNet,
    "unet_sym_attention": SymAttentionUNet,
    "unet_convlstm": ConvLSTMUNet,
    "unet3d": UNet3D,
    "mae": MAE,
    "mae_cross": MAECross,
    "resnet_dilated": DilatedResNet,
    "unetpp": UNetPlusPlus,
    "construct": ConStruct,
    "videomae": VideoMAE,
    "video_diffusion": VideoDiffusion,
    "vae": VAE,
}


def build_model(name, **kwargs):
    """The network ``name`` built with ``kwargs`` (unknown names raise with the list of known ones)."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known models: {', '.join(MODELS)}")
    return MODELS[name](**kwargs)


def default_kwargs(name):
    """The constructor arguments of ``name`` and their defaults, including those inherited by the
    subclasses that forward ``**kwargs`` to their base."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known models: {', '.join(MODELS)}")
    model = MODELS[name]
    fixed = set(getattr(model, "fixed_kwargs", ()))
    out = {}
    for cls in model.__mro__:
        if cls is object or "__init__" not in cls.__dict__:
            continue
        sig = inspect.signature(cls.__init__)
        for p in list(sig.parameters.values())[1:]:
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or p.name in out or p.name in fixed or p.default is p.empty:
                continue
            out[p.name] = p.default
        if not any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
            break
    return out
