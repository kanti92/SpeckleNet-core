#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Fitting the prior. The trainer takes a network of the registry, a mask sampler and the loaders of the
    data stage and runs the self-supervised loop: hide, predict, compare on the hidden pixels in units of
    the noise. It handles every family of the model contract through its flags (a frame, a frame with
    reference frames, the models that fill every frame of a group, the window model, the patch models,
    the denoising autoencoder), adds the temporal-variance and flux-preservation terms when asked, and
    keeps the run reproducible: validation masks drawn from a generator seeded once (so the curve is
    comparable across epochs), every random state in the resume point, one config.json from which
    inference rebuilds the model with build_model(**config["model"]) and nothing else.
"""

import logging
import math
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from vip_hci.var import frame_center

from ..data.loader import CubeSequenceSampler, cube_sequence_sampler
from ..losses import estimate_sigma, flux_loss, kl_warmup, temporal_variance_loss, vae_loss
from ..models import MODELS, VAE
from .augment import augment_batch, inject_companions
from .checkpoint import load_checkpoint, read_json, restore_rng_states, rng_states, save_weights, state_to_cpu, write_json
from .schedule import SCHEDULES, LRSchedule, ramp
from .steps import autocast, pick_device, reconstruction_loss, sample_frames, to_device, unpack

log = logging.getLogger("specklenet_core.training")

DEFAULTS = {
    "loss": {"kind": "huber", "delta": 1.0},
    "temporal": {"weight": 0.0, "seq_frames": 8, "ramp_epochs": 0, "min_shift_fwhm": 0.5, "where": "all"},
    "flux": {"weight": 0.0, "n_companions": 2, "frac": 0.5, "snr": [2.0, 20.0], "color": [0.5, 2.0], "ramp_epochs": 0,
             "aperture_fwhm": 1.0},
    "augment": {"flips": True, "rot90": True, "p_flip": 0.5, "p_rot": 0.75},
    "denoise": {"noise_sigma": 1.0, "beta": 1.0, "kl_warm_frac": 0.3},
    "plateau": {"factor": 0.5, "patience": 20, "threshold": 5e-6},
}
# parameters that are not decayed: anything one-dimensional (biases, normalisation gains) and the learned
# tokens, tags and positional embeddings, whose scale is part of what they encode
NO_DECAY = ("bias", "token", "pos", "tag", "slot")
HISTORY_KEYS = ("epoch", "train_loss", "train_recon", "train_temporal", "train_flux", "temporal_weight", "flux_weight",
                "val_loss", "val_temporal", "fair_train_loss", "lr", "grad_norm_mean", "grad_norm_max", "clipped_frac",
                "epoch_s")


@dataclass
class TrainConfig:
    """Everything the loop needs that is not data or model.

    Parameters
    ----------
    epochs, batch_size : int
        Length of the run; ``batch_size`` is the size of the loaders built by the caller and the one used
        when the trainer rebuilds the training loader for the temporal loss.
    lr, lr_min, weight_decay, warmup_epochs : float
        AdamW learning rate, its floor (cosine, plateau), decoupled weight decay on the weight matrices
        only, and the linear warm-up (fractions allowed).
    schedule : {"cosine", "plateau", "constant"}
        Per-epoch cosine to ``lr_min``, ``ReduceLROnPlateau`` on the validation loss (``plateau`` holds its
        ``factor``, ``patience``, ``threshold``), or none.
    grad_clip : float
        Maximum global gradient norm (0 = off).
    amp : bool
        Mixed precision where supported (float16 with a gradient scaler on CUDA, bfloat16 elsewhere).
    seed : int
        Seeds the generator of the masks, the augmentation and the injections, and the global torch state.
    loss : dict
        ``kind`` (huber, mse, l1) and ``delta`` in sigma units.
    temporal : dict
        ``weight`` of the temporal-variance loss (0 = off), ``seq_frames`` per sequence, ``ramp_epochs`` of
        the linear ramp of the weight, ``min_shift_fwhm`` and ``where`` ("all" pixels of the residual or the
        "hidden" ones only). The training loader is rebuilt with the cube sequence sampler when it is on.
    flux : dict
        ``weight`` of the flux-preservation loss (0 = off) and the parameters of the injected companions
        (``n_companions``, ``frac`` of the samples, ``snr`` and ``color`` ranges, ``aperture_fwhm``,
        ``ramp_epochs``).
    augment : dict
        ``flips``, ``rot90`` and their probabilities; training batches only.
    task : {"inpaint", "denoise"}
        ``denoise`` is the VAE: input = clean patch + Gaussian noise of ``denoise["noise_sigma"]`` sigma,
        loss = reconstruction + beta KL with a linear warm-up of beta.
    val_every, min_delta : int, float
        Validation period and the improvement that counts as a new best.
    checkpoint_dir, time_budget_h : str, float
        Output folder and the wall-clock budget of ``fit`` (stops cleanly after the epoch that would exceed it).
    num_workers, log_every, fair_train_batches, progress
        Loader workers of the rebuilt loader, log period in batches (0 = per epoch), batches of the training
        loss measured like the validation loss (0 = off), and a tqdm bar.
    """

    epochs: int = 100
    batch_size: int = 32
    lr: float = 1e-3
    lr_min: float = 1e-6
    weight_decay: float = 0.0
    warmup_epochs: float = 0.0
    schedule: str = "cosine"
    plateau: dict = field(default_factory=dict)
    grad_clip: float = 5.0
    amp: bool = False
    seed: int = 0
    loss: dict = field(default_factory=dict)
    temporal: dict = field(default_factory=dict)
    flux: dict = field(default_factory=dict)
    augment: dict = field(default_factory=dict)
    task: str = "inpaint"
    denoise: dict = field(default_factory=dict)
    val_every: int = 1
    min_delta: float = 0.0
    checkpoint_dir: str = "runs/run"
    time_budget_h: float = None
    num_workers: int = 0
    log_every: int = 0
    fair_train_batches: int = 0
    progress: bool = False

    def __post_init__(self):
        for key, defaults in DEFAULTS.items():
            setattr(self, key, {**defaults, **(getattr(self, key) or {})})
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}, got {self.schedule!r}")
        if self.task not in ("inpaint", "denoise"):
            raise ValueError(f"task must be inpaint or denoise, got {self.task!r}")
        if self.loss["kind"] not in ("huber", "mse", "l1"):
            raise ValueError(f"loss kind must be huber, mse or l1, got {self.loss['kind']!r}")
        if self.temporal["where"] not in ("all", "hidden"):
            raise ValueError(f"temporal where must be all or hidden, got {self.temporal['where']!r}")
        if int(self.temporal["seq_frames"]) < 2:
            raise ValueError("temporal seq_frames must be at least 2")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown TrainConfig fields: {sorted(unknown)}")
        return cls(**d)


def parameter_groups(model, weight_decay):
    """AdamW groups: decay on the weight matrices, none on biases, normalisation gains, tokens, tags and
    positional embeddings."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        exempt = p.ndim <= 1 or any(t in name.lower() for t in NO_DECAY)
        (no_decay if exempt else decay).append(p)
    return [{"params": decay, "weight_decay": float(weight_decay)}, {"params": no_decay, "weight_decay": 0.0}]


def sampler_kwargs(sampler):
    """The constructor arguments of a ``MaskSampler``, so that ``MaskSampler(**kwargs)`` rebuilds it."""
    size = list(sampler.size)
    return {"size": size[0] if size[0] == size[1] else size, "shape": sampler.shape, "band_mode": sampler.band_mode,
            "width_px": sampler.width, "ratio": sampler.ratio, "gap_px": sampler.gap, "arc": sampler.arc,
            "n_arcs": sampler.n_arcs, "r_in_px": sampler.r_in, "r_out_px": sampler.r_out, "layout": sampler.layout,
            "patch_px": sampler.patch, "arc_min_px": sampler.arc_min, "band_probs": sampler.band_probs,
            "ratio_spread": sampler.ratio_spread}


def model_name(model):
    """The registry name of ``model`` (its class name when it is not registered)."""
    return next((k for k, v in MODELS.items() if type(model) is v), type(model).__name__)


def new_history():
    return {k: [] for k in HISTORY_KEYS}


class Trainer:
    """Fit a network on the loaders of the data stage.

    Parameters
    ----------
    model : nn.Module
        A network of the registry (built by the caller).
    sampler : MaskSampler or None
        Training and validation masks; its ``valid`` is the working field of the loss. None only for the
        denoising task.
    train_loader, val_loader : DataLoader
        Over a ``FrameDataset`` (with ``reference=`` for the models that need it), ``PatchDataset`` or
        ``WindowDataset``. The validation loader must not shuffle, so the fixed masks fall on the same frames.
    config : TrainConfig or dict
    device : str or torch.device, optional
    fwhm_px : float, optional
        PSF width for the temporal and flux losses; the mean FWHM of the dataset by default.
    pixel_scale : float, optional
        Recorded in config.json (the dataset's by default).
    normalizer : Normalizer, optional
        Recorded in config.json (the dataset's by default), so that inference undoes the normalisation.
    model_spec : dict, optional
        ``{"name": registry name, **constructor kwargs}``; written to config.json so that
        ``build_model(**config["model"])`` rebuilds the network. Without it only the name is recorded.
    """

    def __init__(self, model, sampler, train_loader, val_loader, config, device=None, fwhm_px=None, pixel_scale=None,
                 normalizer=None, model_spec=None):
        self.cfg = config if isinstance(config, TrainConfig) else TrainConfig.from_dict(dict(config))
        cfg = self.cfg
        self.device = pick_device(device)
        self.model = model.to(self.device)
        self.sampler = sampler
        self.train_loader, self.val_loader = train_loader, val_loader
        self.dataset = train_loader.dataset
        self.n_bands = int(model.n_bands)
        self.bands = [str(b) for b in getattr(self.dataset, "bands", [f"band{c}" for c in range(self.n_bands)])]
        self.is_vae = isinstance(model, VAE)
        if self.is_vae and cfg.task != "denoise":
            log.info("the VAE is trained as a denoiser; task set to denoise")
            cfg.task = "denoise"
        if cfg.task == "denoise" and not self.is_vae:
            raise ValueError("task denoise is defined for the VAE only")
        if sampler is None and not self.is_vae:
            raise ValueError("a MaskSampler is required for the masked models")
        self.window = bool(getattr(model, "window_based", False))
        meta = getattr(self.dataset, "meta", {}) or {}
        self.fwhm_px = float(fwhm_px) if fwhm_px is not None else (
            float(np.mean(list(meta["fwhm"].values()))) if "fwhm" in meta else None)
        self.pixel_scale = float(pixel_scale) if pixel_scale is not None else meta.get("pixel_scale")
        self.normalizer = normalizer
        self.model_spec = dict(model_spec) if model_spec is not None else {"name": model_name(model)}
        if model_spec is None:
            log.warning("no model_spec given: config.json records the model name only, not its kwargs")
        # random sources: one generator for masks, augmentation, injections and noise; the loader's own
        # generator (when it has one) is saved with the resume point as well
        self.gen = torch.Generator().manual_seed(int(cfg.seed))
        self.generators = {"main": self.gen}
        if getattr(train_loader, "generator", None) is not None:
            self.generators["loader"] = train_loader.generator
        self.temporal_on = float(cfg.temporal["weight"]) > 0 and not self.is_vae and not self.window
        self.flux_on = float(cfg.flux["weight"]) > 0 and not self.is_vae and not self.window
        if (self.temporal_on or self.flux_on) and self.fwhm_px is None:
            raise ValueError("the temporal and flux losses need fwhm_px")
        if self.temporal_on and hasattr(self.model, "t_group"):
            # a diffusion model shares one noise step per sequence, or the temporal variance of the
            # residual would follow the noise level of every frame instead of the speckle
            self.model.t_group = int(cfg.temporal["seq_frames"])
        if self.temporal_on:
            self.train_loader = self._sequence_loader(train_loader)
        self.optimizer = torch.optim.AdamW(parameter_groups(self.model, cfg.weight_decay), lr=float(cfg.lr))
        steps_per_epoch = max(len(self.train_loader), 1)
        warm_steps = int(round(float(cfg.warmup_epochs) * steps_per_epoch)) if cfg.warmup_epochs else 0
        self.schedule = LRSchedule(self.optimizer, cfg.schedule, cfg.lr, cfg.lr_min, cfg.epochs, warm_steps,
                                   steps_per_epoch, cfg.plateau)
        self.autocast_ctx, self.scaler = autocast(self.device, cfg.amp)
        self.total_steps = int(cfg.epochs) * steps_per_epoch
        if sampler is not None:
            self.field = sampler.valid.to(self.device)
            self.radius = sampler.radius.to(self.device)
            self.center = frame_center(np.zeros(tuple(sampler.size)))
        else:
            self.field = self.radius = self.center = None
        self.sigma = None
        self.epoch, self.global_step = 0, 0
        self.best_val, self.best_epoch = float("inf"), 0
        self.history = new_history()
        self.stopped_by_budget = False
        self.ckpt_dir = Path(cfg.checkpoint_dir)

    # -- set-up ------------------------------------------------------------------------------------
    def _sequence_loader(self, loader):
        """The training loader over whole sequences of one cube for the temporal loss (the given one when it
        already uses the cube sequence sampler)."""
        T = int(self.cfg.temporal["seq_frames"])
        if isinstance(getattr(loader, "sampler", None), CubeSequenceSampler):
            if loader.batch_size % T:
                raise ValueError(f"batch size {loader.batch_size} is not a multiple of seq_frames {T}")
            return loader
        bs = max(T, (int(loader.batch_size or self.cfg.batch_size) // T) * T)
        gen = self.generators.get("loader")
        if gen is None:
            gen = torch.Generator().manual_seed(int(self.cfg.seed) + 2)
            self.generators["loader"] = gen
        sampler = cube_sequence_sampler(loader.dataset, T, generator=gen, num_samples=len(loader.dataset))
        log.info("temporal loss: training loader rebuilt over %d sequences of %d frames from %d cubes (batch %d)",
                 sampler.n_seq, T, sampler.info["n_cubes"], bs)
        return DataLoader(loader.dataset, batch_size=bs, sampler=sampler, num_workers=int(self.cfg.num_workers),
                          generator=gen, drop_last=False)

    def _estimate_sigma(self):
        """Robust noise per band on a sample of training frames; the working field restricts the pixels when
        the frames have its size (patches use their non-zero pixels)."""
        frames = sample_frames(self.dataset, 256)
        valid = None
        if self.sampler is not None and tuple(frames.shape[-2:]) == tuple(self.sampler.size) and self.sampler.shape != "disc":
            valid = self.sampler.valid.numpy()
        return estimate_sigma(frames, valid)

    def _sigma_tensor(self):
        return torch.as_tensor(np.asarray(self.sigma, np.float32), device=self.device)

    def config_dict(self):
        """What config.json holds: how to rebuild the model and the sampler, the training configuration, the
        noise sigma, the bands and channels, how the reference frames were built, and the normaliser."""
        ds = self.dataset
        meta = getattr(ds, "meta", {}) or {}
        normalizer = self.normalizer.to_dict() if self.normalizer is not None else meta.get("normalizer")
        return {
            "model": self.model_spec,
            "sampler": None if self.sampler is None else sampler_kwargs(self.sampler),
            "train": self.cfg.to_dict(),
            "sigma": None if self.sigma is None else [float(s) for s in self.sigma],
            "bands": self.bands,
            "channel_names": list(getattr(ds, "channel_names", self.bands)),
            "reference": getattr(ds, "ref_cfg", None),
            "normalizer": normalizer,
            "fwhm_px": self.fwhm_px,
            "pixel_scale": self.pixel_scale,
            "n_params": int(sum(p.numel() for p in self.model.parameters())),
            "dataset": {"path": getattr(ds, "h5_path", None), "split": getattr(ds, "split", None), "size": len(ds)},
        }

    def _prepare(self):
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        if self.epoch == 0:
            torch.manual_seed(int(self.cfg.seed))
        if self.sigma is None:
            self.sigma = self._estimate_sigma()
            log.info("noise sigma per band: %s", ", ".join(f"{b} {s:.4g}" for b, s in zip(self.bands, self.sigma)))
        write_json(self.ckpt_dir / "config.json", self.config_dict())

    # -- one batch -----------------------------------------------------------------------------------
    def _inpaint_step(self, batch, generator, train, w_temporal=0.0, w_flux=0.0):
        """Loss of one batch of a masked model and its parts."""
        cfg, C = self.cfg, self.n_bands
        x, target, ref, valid, angles = unpack(batch, C)
        aug = cfg.augment
        if train and (aug["flips"] or aug["rot90"]):
            group = int(cfg.temporal["seq_frames"]) if self.temporal_on else 1
            sign = (C,) if ref is not None and ref.shape[2] > C else ()      # the dang tag follows the bands
            x, ref, angles = augment_batch(x, generator, ref, angles, aug["flips"], aug["rot90"], aug["p_flip"],
                                           aug["p_rot"], group, sign)
            target = x[:, :, :C] if x.ndim == 5 else x[:, :C]
        x_in, positions = x, None
        if train and w_flux > 0 and x.ndim == 4:
            fx = cfg.flux
            x_in, positions = inject_companions(x, C, self.fwhm_px, generator, self.sampler.valid, self.sigma,
                                                fx["n_companions"], fx["frac"], tuple(fx["snr"]), tuple(fx["color"]),
                                                fx["aperture_fwhm"])
        mask = self.sampler.sample(x.shape[0], C, generator).to(self.device)
        loss, pred = reconstruction_loss(self.model, x_in, mask, target, self.field, self.sigma, cfg.loss["kind"],
                                         cfg.loss["delta"], ref, valid, self.autocast_ctx, generator)
        parts = {"recon": float(loss)}
        if self.temporal_on and pred is not None and angles is not None:
            tcfg = cfg.temporal
            res = target - pred
            if tcfg["where"] == "hidden":
                res = res * mask.to(res.dtype)
            t_loss, t_w = temporal_variance_loss(res, angles.float(), self.center, self.field, self.radius,
                                                 int(tcfg["seq_frames"]), self.fwhm_px, float(tcfg["min_shift_fwhm"]))
            parts["temporal"], parts["temporal_pixel_weight"] = float(t_loss), float(t_w)
            if train and w_temporal > 0:
                loss = loss + w_temporal * t_loss
        if train and w_flux > 0 and positions is not None and pred is not None:
            f_loss, n_used = flux_loss(pred, target, mask, positions, self.fwhm_px, self.sigma, cfg.flux["aperture_fwhm"])
            parts["flux"], parts["flux_n"] = float(f_loss), int(n_used)
            loss = loss + w_flux * f_loss
        return loss, parts

    def _denoise_step(self, batch, generator, train):
        """Loss of one batch of the VAE: noisy patch in, clean patch out, KL with warm-up during training."""
        dn, C = self.cfg.denoise, self.n_bands
        x = batch["x"][:, :C]
        noise = torch.randn(x.shape, generator=generator) * float(dn["noise_sigma"])
        x_in = x + noise.to(self.device) * self._sigma_tensor().view(1, -1, 1, 1)
        gen_dev = generator if self.device.type == "cpu" else None       # a CPU generator cannot draw on a GPU
        with self.autocast_ctx:
            recon, mu, logvar = self.model(x_in, generator=gen_dev)
        beta = kl_warmup(self.global_step, self.total_steps, dn["beta"], dn["kl_warm_frac"]) if train else float(dn["beta"])
        loss, rec, kl = vae_loss(recon.float(), x, mu.float(), logvar.float(), beta)
        return loss, {"recon": float(rec), "kl": float(kl), "beta": beta}

    def _step(self, batch, generator, train, w_temporal=0.0, w_flux=0.0):
        batch = to_device(batch, self.device)
        if self.is_vae:
            return self._denoise_step(batch, generator, train)
        return self._inpaint_step(batch, generator, train, w_temporal, w_flux)

    # -- one epoch -----------------------------------------------------------------------------------
    def _train_epoch(self, epoch):
        cfg = self.cfg
        self.model.train()
        w_t = float(cfg.temporal["weight"]) * ramp(epoch, cfg.temporal["ramp_epochs"]) if self.temporal_on else 0.0
        w_f = float(cfg.flux["weight"]) * ramp(epoch, cfg.flux["ramp_epochs"]) if self.flux_on else 0.0
        sums = {"loss": 0.0, "recon": 0.0, "temporal": 0.0, "flux": 0.0}
        gn_sum, gn_max, n_clipped, nb = 0.0, 0.0, 0, 0
        clip = float(cfg.grad_clip) if cfg.grad_clip and cfg.grad_clip > 0 else math.inf
        loader = self.train_loader
        if cfg.progress:
            from tqdm import tqdm
            loader = tqdm(loader, desc=f"epoch {epoch}", leave=False)
        for batch in loader:
            loss, parts = self._step(batch, self.gen, True, w_t, w_f)
            self.schedule.step_batch(self.global_step)
            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
            else:
                loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip))
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.global_step += 1
            nb += 1
            sums["loss"] += float(loss)
            for k in ("recon", "temporal", "flux"):
                sums[k] += parts.get(k, 0.0)
            gn_sum, gn_max, n_clipped = gn_sum + gn, max(gn_max, gn), n_clipped + int(gn > clip)
            if cfg.log_every and nb % int(cfg.log_every) == 0:
                log.info("epoch %d batch %d/%d loss %.5f lr %.2e", epoch, nb, len(self.train_loader), float(loss),
                         self.schedule.current)
        n = max(nb, 1)
        return {"train_loss": sums["loss"] / n, "train_recon": sums["recon"] / n,
                "train_temporal": sums["temporal"] / n if self.temporal_on else None,
                "train_flux": sums["flux"] / n if self.flux_on else None,
                "temporal_weight": w_t if self.temporal_on else None, "flux_weight": w_f if self.flux_on else None,
                "grad_norm_mean": gn_sum / n, "grad_norm_max": gn_max, "clipped_frac": n_clipped / n}

    def _evaluate(self, loader, seed, max_batches=None):
        """Mean loss over ``loader`` in evaluation mode with masks (or noise) drawn from a generator seeded
        with ``seed``, so that every call sees the same masks on the same frames."""
        g = torch.Generator().manual_seed(int(seed))
        was_training = self.model.training
        self.model.eval()
        tot, tot_t, n, n_t = 0.0, 0.0, 0, 0
        try:
            with torch.no_grad():
                for i, batch in enumerate(loader):
                    if max_batches is not None and i >= max_batches:
                        break
                    loss, parts = self._step(batch, g, False)
                    b = batch["x"].shape[0]
                    tot, n = tot + float(loss) * b, n + b
                    if "temporal" in parts:
                        tot_t, n_t = tot_t + parts["temporal"] * b, n_t + b
        finally:
            self.model.train(was_training)
        out = {"loss": tot / max(n, 1)}
        if n_t:
            out["temporal"] = tot_t / n_t
        return out

    def validate(self):
        """Validation loss on fixed masks: ``{"val_loss": ..., "val_temporal": ...}`` (the latter when the
        temporal loss is on); an empty dict without a validation loader."""
        if self.val_loader is None:
            return {}
        out = self._evaluate(self.val_loader, int(self.cfg.seed) + 1)
        res = {"val_loss": out["loss"]}
        if "temporal" in out:
            res["val_temporal"] = out["temporal"]
        return res

    # -- the run -----------------------------------------------------------------------------------------
    def fit(self):
        """Run the epochs left (from the start, or from a resume point) and return the history."""
        cfg = self.cfg
        self._prepare()
        start_epoch = self.epoch + 1
        budget_s = float(cfg.time_budget_h) * 3600.0 if cfg.time_budget_h else None
        t_start = time.time()
        log.info("training %s for epochs %d-%d on %s (%d parameters, %d batches per epoch, schedule %s)",
                 self.model_spec.get("name"), start_epoch, cfg.epochs, self.device,
                 sum(p.numel() for p in self.model.parameters()), len(self.train_loader), cfg.schedule)
        for epoch in range(start_epoch, int(cfg.epochs) + 1):
            t0 = time.time()
            tr = self._train_epoch(epoch)
            val = {}
            if self.val_loader is not None and (epoch % int(cfg.val_every) == 0 or epoch == int(cfg.epochs)):
                val = self.validate()
            fair = None
            if cfg.fair_train_batches:
                fair = self._evaluate(self.train_loader, int(cfg.seed) + 3, int(cfg.fair_train_batches))["loss"]
            lr = self.schedule.step_epoch(epoch, val.get("val_loss"))
            self.epoch = epoch
            row = {"epoch": epoch, **tr, "val_loss": val.get("val_loss"), "val_temporal": val.get("val_temporal"),
                   "fair_train_loss": fair, "lr": lr, "epoch_s": time.time() - t0}
            for k in HISTORY_KEYS:
                self.history[k].append(row.get(k))
            score = val.get("val_loss", tr["train_loss"] if self.val_loader is None else None)
            improved = score is not None and (self.best_val - score) > float(cfg.min_delta)
            if improved:
                self.best_val, self.best_epoch = float(score), epoch
                self.save(self.ckpt_dir / "best.pt", "weights")
            self.save(self.ckpt_dir / "last.pt", "weights")
            self.save(self.ckpt_dir / "resume.pt", "resume")
            self._write_history()
            log.info("epoch %d/%d train %.5f%s%s lr %.2e grad %.2f %.1f s", epoch, cfg.epochs, tr["train_loss"],
                     f" val {val['val_loss']:.5f}" if "val_loss" in val else "", "*" if improved else "", lr,
                     tr["grad_norm_mean"], row["epoch_s"])
            if budget_s is not None:
                elapsed = time.time() - t_start
                per_epoch = elapsed / max(epoch - start_epoch + 1, 1)
                if elapsed + 1.1 * per_epoch > budget_s and epoch < int(cfg.epochs):
                    self.stopped_by_budget = True
                    log.info("time budget of %.2f h reached after epoch %d (%.1f min per epoch); resume from %s",
                             cfg.time_budget_h, epoch, per_epoch / 60.0, self.ckpt_dir / "resume.pt")
                    self._write_history()
                    break
        return self.history_dict()

    def history_dict(self):
        """The per-epoch history plus the summary of the run (what history.json holds and what ``fit`` returns):
        ``best_epoch``, ``best_val``, ``last_epoch``, ``stopped_by_budget``, ``lr_reductions``, ``n_params``, ``sigma``."""
        return {**self.history, "best_epoch": self.best_epoch, "best_val": self.best_val if self.best_epoch else None,
                "last_epoch": self.epoch, "stopped_by_budget": self.stopped_by_budget,
                "lr_reductions": self.schedule.reductions,
                "n_params": int(sum(p.numel() for p in self.model.parameters())),
                "sigma": None if self.sigma is None else [float(s) for s in self.sigma]}

    def _write_history(self):
        write_json(self.ckpt_dir / "history.json", self.history_dict())

    # -- checkpoints -------------------------------------------------------------------------------------
    def save(self, path, kind="weights"):
        """Write a checkpoint. ``kind="weights"``: the model state with ``epoch``, ``val_loss``, ``sigma``,
        ``bands`` and ``model_spec``. ``kind="resume"``: also the optimiser, the schedule, the gradient scaler,
        the counters, the history and every random state."""
        common = {"epoch": self.epoch, "sigma": None if self.sigma is None else [float(s) for s in self.sigma],
                  "bands": self.bands, "model_spec": self.model_spec}
        if kind == "weights":
            val = self.history["val_loss"][-1] if self.history["val_loss"] else None
            return save_weights(path, self.model, val_loss=val, **common)
        if kind != "resume":
            raise ValueError("kind must be weights or resume")
        return save_weights(path, self.model, optimizer=self.optimizer.state_dict(), schedule=self.schedule.state_dict(),
                            scaler=None if self.scaler is None else self.scaler.state_dict(),
                            global_step=self.global_step, best_val=self.best_val, best_epoch=self.best_epoch,
                            history=self.history, rng=rng_states(self.generators), config=self.cfg.to_dict(), **common)

    def resume(self, path):
        """Load a resume point written by :meth:`save`; ``fit`` then continues after its epoch with the same
        random streams. The number of epochs is the one of the current configuration (a cosine schedule
        follows the new length)."""
        ck = load_checkpoint(path, self.device)
        self.model.load_state_dict(ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.schedule.load_state_dict(ck["schedule"])
        if self.scaler is not None and ck.get("scaler") is not None:
            self.scaler.load_state_dict(ck["scaler"])
        self.epoch, self.global_step = int(ck["epoch"]), int(ck["global_step"])
        self.best_val, self.best_epoch = float(ck["best_val"]), int(ck["best_epoch"])
        self.sigma = None if ck.get("sigma") is None else np.asarray(ck["sigma"], np.float32)
        self.history = {**new_history(), **ck["history"]}
        restore_rng_states(ck["rng"], self.generators)
        cfg_path = Path(path).parent / "config.json"
        if cfg_path.is_file() and self.model_spec.get("name") and len(self.model_spec) == 1:
            self.model_spec = read_json(cfg_path).get("model", self.model_spec)
        log.info("resumed from %s at epoch %d (best %.5f at epoch %d)", path, self.epoch, self.best_val, self.best_epoch)
        return self

    def best_state(self):
        """The weights of ``best.pt`` on the CPU (the current weights when no epoch was validated yet)."""
        p = self.ckpt_dir / "best.pt"
        return load_checkpoint(p)["model"] if p.is_file() else state_to_cpu(self.model.state_dict())
