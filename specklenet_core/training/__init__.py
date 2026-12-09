#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The training stage: fitting the prior on the training file (Trainer, TrainConfig) and adapting it to
    one cube at test time (adapt). The helpers it is built from are exported too: the orientation
    augmentation and the companion injection, the learning-rate schedule, the checkpoint files and the
    per-batch step that handles every model family.
"""

from .augment import apply_orientation, augment_batch, draw_orientation, inject_companions
from .checkpoint import load_checkpoint, read_json, restore_rng_states, rng_states, save_weights, write_json
from .schedule import LRSchedule, cosine_lr, ramp
from .steps import autocast, pick_device, reconstruction_loss, sample_frames, slot_valid, unpack
from .trainer import TrainConfig, Trainer, model_name, parameter_groups, sampler_kwargs
from .ttt import (adapt, cube_frames, evaluate_holdout, holdout_split, parameter_counts, select_parameters,
                  stage_modules)

__all__ = ["TrainConfig", "Trainer", "adapt", "select_parameters", "parameter_counts", "stage_modules", "holdout_split",
           "cube_frames", "evaluate_holdout", "augment_batch", "draw_orientation", "apply_orientation",
           "inject_companions", "LRSchedule", "cosine_lr", "ramp", "load_checkpoint", "save_weights", "rng_states",
           "restore_rng_states", "write_json", "read_json", "reconstruction_loss", "unpack", "slot_valid",
           "sample_frames", "autocast", "pick_device", "model_name", "parameter_groups", "sampler_kwargs"]
