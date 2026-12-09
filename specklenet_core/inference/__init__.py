#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    From the model to the residual, the derotated image and the S/N map: K-pass prediction of the speckle
    field of every frame (predict), and the chain raw minus prediction, derotation, collapse and S/N on
    the working annulus (reduce), with the same products for the classical reductions.
"""

from .predict import disc_mask, predict_cube, predict_patches, tile_centres
from .reduce import (
    baseline_reduce,
    derotate_collapse,
    median_adi_final,
    pca_annular_baseline_with_params,
    pca_annular_final,
    pca_full_final,
    reduce,
    residual,
    ridge_gain,
    snr_map,
    working_annulus,
)

__all__ = ["predict_cube", "predict_patches", "disc_mask", "tile_centres", "residual", "ridge_gain",
           "derotate_collapse", "snr_map", "reduce", "baseline_reduce", "working_annulus", "median_adi_final",
           "pca_annular_final", "pca_annular_baseline_with_params", "pca_full_final"]
