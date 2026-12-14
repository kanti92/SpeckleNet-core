#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Configuration of a run as plain dataclasses read from one JSON file. Every section maps one to one
    onto the constructor of the stage it drives (Cleaner, Normalizer, DatasetBuilder, MaskSampler,
    build_model, Trainer, ...), so the JSON is documentation of the call that will be made and nothing
    is interpreted twice. Unknown keys are an error, missing keys take the defaults of the stage.
"""

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


def _check_keys(section, d, allowed):
    unknown = sorted(set(d) - set(allowed))
    if unknown:
        raise ValueError(f"unknown keys in '{section}': {unknown}; allowed: {sorted(allowed)}")


@dataclass
class DataConfig:
    """Inputs and the data stage.

    cubes       explicit list of cube sources (.npz files written by io.write_npz, or data-centre folders)
    root, pattern   alternatively, a folder searched recursively with a glob pattern
    output      path of the HDF5 file to write
    cleaner     keyword arguments of data.clean.Cleaner (null = no cleaning)
    normalizer  keyword arguments of data.normalize.Normalizer
    builder     keyword arguments of data.build.DatasetBuilder other than cleaner and normalizer
    """

    cubes: list = field(default_factory=list)
    root: str = None
    pattern: str = "*"
    output: str = "datasets/train.h5"
    cleaner: dict = field(default_factory=dict)
    normalizer: dict = field(default_factory=dict)
    builder: dict = field(default_factory=dict)

    def sources(self):
        """The list of cube sources, from `cubes` or from `root` + `pattern`."""
        if self.cubes:
            return list(self.cubes)
        if self.root is None:
            raise ValueError("data.cubes or data.root is required")
        from .data.io import find_cubes
        return find_cubes(self.root, self.pattern)


@dataclass
class MaskConfig:
    """Keyword arguments of masking.MaskSampler, except `size` which comes from the data."""

    shape: str = "annulus"
    band_mode: str = "shared"
    width_px: int = 8
    ratio: float = 0.5
    gap_px: int = 4
    arc: float = 1.0
    n_arcs: int = 1
    r_in_px: float = 6
    r_out_px: float = None
    layout: str = "cyclic"
    patch_px: int = 16
    band_probs: dict = None
    ratio_spread: float = 0.15

    def kwargs(self):
        return {k: v for k, v in asdict(self).items()}


@dataclass
class ModelConfig:
    """`name` of the registry and the keyword arguments of its constructor."""

    name: str = "unet"
    kwargs: dict = field(default_factory=dict)


@dataclass
class Config:
    """The whole run. `train`, `ttt`, `predict` and `evaluate` are passed as keyword arguments to the
    corresponding stage (training.TrainConfig, training.adapt, inference.reduce, evaluation.contrast_curve)."""

    data: DataConfig = field(default_factory=DataConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: dict = field(default_factory=dict)
    ttt: dict = field(default_factory=dict)
    predict: dict = field(default_factory=dict)
    evaluate: dict = field(default_factory=dict)
    run_dir: str = "runs/default"
    seed: int = 0
    device: str = None

    def to_dict(self):
        return asdict(self)


def _build(cls, d, section):
    names = [f.name for f in fields(cls)]
    _check_keys(section, d, names)
    return cls(**d)


def load_config(path_or_dict, overrides=None):
    """Read a JSON configuration (or take a dict) and apply `key.subkey=value` overrides.

    Overrides are strings such as `train.epochs=10` or `model.kwargs.depth=3`; values are parsed as JSON
    when possible and kept as strings otherwise.
    """
    d = dict(path_or_dict) if isinstance(path_or_dict, dict) else json.loads(Path(path_or_dict).read_text())
    for item in overrides or []:
        key, _, raw = item.partition("=")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node = d
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    _check_keys("config", d, [f.name for f in fields(Config)])
    return Config(data=_build(DataConfig, d.get("data", {}), "data"),
                  mask=_build(MaskConfig, d.get("mask", {}), "mask"),
                  model=_build(ModelConfig, d.get("model", {}), "model"),
                  train=dict(d.get("train", {})), ttt=dict(d.get("ttt", {})), predict=dict(d.get("predict", {})),
                  evaluate=dict(d.get("evaluate", {})), run_dir=d.get("run_dir", "runs/default"),
                  seed=int(d.get("seed", 0)), device=d.get("device"))


def save_config(config, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(config.to_dict(), indent=2, default=str) + "\n")
