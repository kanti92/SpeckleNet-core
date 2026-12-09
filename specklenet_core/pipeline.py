#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The glue between a configuration file and the stages, one function per command of the CLI. This is
    the only module that knows every stage; it reads the dataset metadata, builds the model with the
    right number of channels, picks the dataset class and the mask sampler that the model family needs,
    and leaves in `run_dir` everything a later command needs to rebuild the run (config.json, weights).
"""

import json
import logging
from pathlib import Path

import numpy as np
import torch

from .config import save_config
from .data.build import load_cube, read_meta
from .data.clean import Cleaner
from .data.loader import FrameDataset, PatchDataset, WindowDataset, make_loader
from .data.normalize import Normalizer
from .masking import MaskSampler
from .models import build_model
from .training import TrainConfig, Trainer, adapt, load_checkpoint, read_json

log = logging.getLogger("specklenet_core.pipeline")

# keys of the `train` section that drive the pipeline rather than the Trainer
PIPELINE_KEYS = ("context", "reference", "window", "stride", "balance_cubes", "dtype", "in_memory")


def _pop_pipeline_keys(section):
    rest = dict(section)
    opts = {k: rest.pop(k) for k in PIPELINE_KEYS if k in rest}
    return opts, rest


def build_spec_and_model(cfg, n_bands, n_context):
    """The model of the configuration with the channel counts of the data filled in."""
    spec = {"name": cfg.model.name, "n_bands": n_bands, **cfg.model.kwargs}
    if cfg.model.name != "vae":
        spec.setdefault("n_context", n_context)
    torch.manual_seed(cfg.seed)
    return spec, build_model(**spec)


def make_sampler(cfg, size, patch_based=False):
    """The mask sampler of the run; patch models hide the centre disc of the patch."""
    if patch_based:
        return MaskSampler(size, shape="disc", width_px=cfg.mask.width_px)
    return MaskSampler(size, **cfg.mask.kwargs())


def train_from_config(cfg):
    """`specklenet train`: fit the model of `cfg` on the dataset of `cfg.data.output`, write to `cfg.run_dir`."""
    h5 = Path(cfg.data.output)
    meta = read_meta(h5)
    opts, train_section = _pop_pipeline_keys(cfg.train)
    n_bands = len(meta["bands"])
    use_context = bool(opts.get("context", True)) and meta.get("context") is not None
    probe = FrameDataset(h5, "train", context=use_context, in_memory=False) if meta.get("frames", True) else None
    n_context = (len(probe.channel_names) - n_bands) if probe is not None else 0
    spec, model = build_spec_and_model(cfg, n_bands, n_context)
    patch_based = bool(getattr(model, "patch_based", False))
    window_based = bool(getattr(model, "window_based", False))
    needs_ref = bool(getattr(model, "needs_ref", False))
    g = torch.Generator().manual_seed(cfg.seed)
    kw = dict(dtype=opts.get("dtype", "float32"), in_memory=opts.get("in_memory", True))

    if patch_based:
        if meta.get("patches") is None:
            raise ValueError("the dataset has no patches; build it with builder.patches for a patch model")
        train, valid = PatchDataset(h5, "train", **kw), PatchDataset(h5, "valid", **kw)
        size = meta["patches"]["size"] if isinstance(meta["patches"], dict) and "size" in meta["patches"] else train[0]["x"].shape[-1]
        spec["n_context"] = 0 if cfg.model.name != "vae" else spec.get("n_context", None)
        spec = {k: v for k, v in spec.items() if v is not None}
        torch.manual_seed(cfg.seed)
        model = build_model(**spec)
    elif window_based:
        window, stride = int(opts.get("window", spec.get("window", 16))), int(opts.get("stride", 1))
        train = WindowDataset(h5, "train", window=window, stride=stride, context=use_context, dtype=kw["dtype"])
        valid = WindowDataset(h5, "valid", window=window, stride=stride, context=use_context, dtype=kw["dtype"])
        size = meta["size"]
    else:
        reference = opts.get("reference", {"n": getattr(model, "n_ref", 4)} if needs_ref else None)
        train = FrameDataset(h5, "train", context=use_context, reference=reference, **kw)
        valid = FrameDataset(h5, "valid", context=use_context, reference=reference, **kw)
        size = meta["size"]
    sampler = None if cfg.model.name == "vae" else make_sampler(cfg, size, patch_based)

    tcfg = TrainConfig.from_dict({"checkpoint_dir": cfg.run_dir, "seed": cfg.seed, **train_section})
    train_loader = make_loader(train, tcfg.batch_size, shuffle=True, num_workers=tcfg.num_workers, generator=g,
                               balance_cubes=bool(opts.get("balance_cubes", False)))
    val_loader = make_loader(valid, tcfg.batch_size, shuffle=False, num_workers=tcfg.num_workers) if len(valid) else None
    fwhm = float(np.mean(list(meta["fwhm"].values()))) if meta.get("fwhm") else None
    normalizer = Normalizer.from_dict(meta["normalizer"]) if meta.get("normalizer") else None
    trainer = Trainer(model, sampler, train_loader, val_loader, tcfg, device=cfg.device, fwhm_px=fwhm,
                      pixel_scale=meta.get("pixel_scale"), normalizer=normalizer, model_spec=spec)
    history = trainer.fit()
    save_config(cfg, Path(cfg.run_dir) / "run_config.json")
    log.info("best epoch %s, best validation loss %s", history.get("best_epoch"), history.get("best_val"))
    return history


def load_run(run_dir, device=None, weights="best.pt"):
    """Rebuild the model, the sampler and the normaliser of a finished training run."""
    run_dir = Path(run_dir)
    cfg = read_json(run_dir / "config.json")
    model = build_model(**cfg["model"])
    model.load_state_dict(load_checkpoint(run_dir / weights, device or "cpu")["model"])
    model.eval()
    sampler = MaskSampler(**cfg["sampler"]) if cfg.get("sampler") else None
    normalizer = Normalizer.from_dict(cfg["normalizer"]) if cfg.get("normalizer") else None
    return model, sampler, normalizer, cfg


def prepare_cube(cfg, cube_path, normalizer):
    """Load, clean as the training data were cleaned, and normalise one cube."""
    adi = load_cube(cube_path)
    if cfg.data.cleaner is not None:
        adi = Cleaner(**cfg.data.cleaner).run(adi)
    return adi, normalizer.transform(adi)


def ttt_from_config(cfg, cube_path):
    """`specklenet ttt`: adapt the prior of `cfg.run_dir` to one cube, write the weights and the trajectory."""
    model, sampler, normalizer, run_cfg = load_run(cfg.run_dir, cfg.device)
    adi, adi_norm = prepare_cube(cfg, cube_path, normalizer)
    out = Path(cfg.run_dir) / "ttt" / adi.name
    out.mkdir(parents=True, exist_ok=True)
    opts = dict(cfg.ttt)
    seed = int(opts.pop("seed", cfg.seed))
    adapted, traj = adapt(model, adi_norm, sampler, sigma=run_cfg.get("sigma"), fwhm_px=run_cfg.get("fwhm_px"),
                          generator=torch.Generator().manual_seed(seed), device=cfg.device, **opts)
    torch.save({"model": adapted.state_dict(), "prior": str(Path(cfg.run_dir) / "best.pt"), "cube": adi.name,
                "ttt": opts, "attrs": traj.attrs}, out / "adapted.pt")
    traj.to_csv(out / "trajectory.csv", index=False)
    (out / "summary.json").write_text(json.dumps(traj.attrs, indent=2, default=str) + "\n")
    log.info("adapted %s in %s steps, hold-out loss %s -> %s", adi.name, traj.attrs.get("stopped_at"),
             traj["holdout_loss"].iloc[0], traj.attrs.get("best_holdout_loss"))
    return adapted, traj


def predict_from_config(cfg, cube_path):
    raise NotImplementedError("predict is wired once the inference stage is in place")


def evaluate_from_config(cfg, cube_path):
    raise NotImplementedError("evaluate is wired once the evaluation stage is in place")
