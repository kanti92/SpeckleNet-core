#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    What a run leaves on disk and how it comes back. Weight checkpoints (best.pt, last.pt) hold the state
    of the model with the few numbers inference needs (epoch, validation loss, the noise sigma per band);
    the resume point adds the optimiser, the schedule, the counters and every random state (the global
    torch state and the generators of the trainer), so that a run interrupted by a time budget and
    continued later is the same run. Everything JSON-able goes to text files next to them.
"""

import json
from pathlib import Path

import numpy as np
import torch


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    return str(obj)


def write_json(path, obj):
    """Write ``obj`` as indented JSON (numpy scalars and arrays, paths and tensors converted)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    return Path(path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def rng_states(generators):
    """The random states a run depends on: the global torch state (dropout, stochastic depth), the CUDA
    states when CUDA is in use, and the named ``torch.Generator`` objects of the trainer."""
    out = {"torch": torch.get_rng_state(), "generators": {k: g.get_state() for k, g in generators.items()}}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def restore_rng_states(states, generators):
    torch.set_rng_state(states["torch"])
    if "cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])
    for k, g in generators.items():
        if k in states["generators"]:
            g.set_state(states["generators"][k])


def state_to_cpu(state_dict):
    """A detached CPU copy of a state dict (the best weights are kept in memory while the run goes on)."""
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def save_weights(path, model, **extra):
    """``{"model": state_dict, **extra}`` to ``path``."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state_to_cpu(model.state_dict()), **extra}, path)
    return Path(path)


def load_checkpoint(path, device="cpu"):
    """A checkpoint written by this module (weights or resume point) as a dict."""
    return torch.load(path, map_location=device, weights_only=False)
