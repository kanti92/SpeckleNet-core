#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The data stage: from the FITS products of a reduction to the HDF5 training file and back to torch
    datasets. io reads cubes, clean removes what is broken, normalize brings the values to the units of
    the networks (and back), context adds the temporal information of the cube with the rotation
    exclusion, split holds cubes out by name, patches cuts the field for the patch models, build writes
    the file and loader reads it.
"""

from .build import DatasetBuilder, load_cube, read_meta
from .clean import (Cleaner, cap_frames, crop, drop_bad_frames, fix_bad_pixels, flux_level, is_flux_outlier,
                    measure_centre, recentre)
from .context import (context_channel_names, cube_context, n_context_channels, reference_frames, reference_indices,
                      slot_channel_names)
from .io import cube_name, find_cubes, read_cube, read_npz, sphere_dc_paths, write_npz
from .loader import CubeSequenceSampler, FrameDataset, PatchDataset, WindowDataset, cube_sequence_sampler, make_loader
from .normalize import Normalizer
from .patches import centre_disc_mask, extract_patches, patch_sequences
from .split import split_cubes, stable_order

__all__ = [
    "read_cube", "sphere_dc_paths", "find_cubes", "cube_name", "write_npz", "read_npz",
    "Cleaner", "crop", "drop_bad_frames", "fix_bad_pixels", "measure_centre", "recentre", "cap_frames",
    "is_flux_outlier", "flux_level",
    "Normalizer",
    "cube_context", "reference_frames", "reference_indices", "context_channel_names", "n_context_channels",
    "slot_channel_names",
    "stable_order", "split_cubes",
    "DatasetBuilder", "read_meta", "load_cube",
    "extract_patches", "centre_disc_mask", "patch_sequences",
    "FrameDataset", "PatchDataset", "WindowDataset", "make_loader", "cube_sequence_sampler", "CubeSequenceSampler",
]
