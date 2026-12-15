#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Networks that predict the hidden pixels of a frame. Every masked network inherits MaskedModel and
    implements forward(x, mask, ref=None, valid=None); the registry maps the names used in the
    configuration to the classes. Nothing here knows about files, cubes, normalisation or losses.
"""

from .base import MaskedModel
from .construct import ConStruct
from .diffusion import DiffusionUNet
from .mae import MAE, MAECross
from .registry import MODELS, build_model, default_kwargs
from .resnet import DilatedResNet
from .temporal import ConvLSTMUNet, FrameAttentionUNet, GroupUNet, SymAttentionUNet, UNet3D
from .unet import UNet, UNetBackbone
from .unetpp import UNetPlusPlus
from .vae import VAE
from .video_diffusion import VideoDiffusion
from .videomae import VideoMAE

__all__ = ["MaskedModel", "UNet", "UNetBackbone", "DiffusionUNet", "FrameAttentionUNet", "GroupUNet", "SymAttentionUNet", "ConvLSTMUNet",
           "UNet3D", "MAE", "MAECross", "VideoMAE", "VideoDiffusion", "DilatedResNet", "UNetPlusPlus", "ConStruct", "VAE", "MODELS",
           "build_model", "default_kwargs"]
