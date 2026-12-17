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

import h5py
import numpy as np
import torch

from .config import save_config
from .data.build import load_cube, read_meta
from .data.clean import Cleaner
from .data.loader import FrameDataset, PatchDataset, WindowDataset, make_loader
from .data.normalize import Normalizer
from .masking import MaskSampler
from .models import build_model
from .evaluation import contrast_curve, median_adi, paired_dmag, pca_annular_baseline, pca_full_baseline
from .inference import reduce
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
    with h5py.File(str(h5), "r") as f:
        has_valid = "valid" in f
    if not has_valid:
        log.warning("%s has no validation split (too few sequences for builder.val_frac); training without "
                    "validation, best.pt is the last epoch", h5)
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
        train = PatchDataset(h5, "train", **kw)
        valid = PatchDataset(h5, "valid", **kw) if has_valid else None
        size = meta["patches"]["size"] if isinstance(meta["patches"], dict) and "size" in meta["patches"] else train[0]["x"].shape[-1]
        spec["n_context"] = 0 if cfg.model.name != "vae" else spec.get("n_context", None)
        spec = {k: v for k, v in spec.items() if v is not None}
        torch.manual_seed(cfg.seed)
        model = build_model(**spec)
    elif window_based:
        window, stride = int(opts.get("window", spec.get("window", 16))), int(opts.get("stride", 1))
        train = WindowDataset(h5, "train", window=window, stride=stride, context=use_context, dtype=kw["dtype"])
        valid = (WindowDataset(h5, "valid", window=window, stride=stride, context=use_context, dtype=kw["dtype"])
                 if has_valid else None)
        size = meta["size"]
    else:
        reference = opts.get("reference", {"n": getattr(model, "n_ref", 4)} if needs_ref else None)
        train = FrameDataset(h5, "train", context=use_context, reference=reference, **kw)
        valid = FrameDataset(h5, "valid", context=use_context, reference=reference, **kw) if has_valid else None
        size = meta["size"]
    sampler = None if cfg.model.name == "vae" else make_sampler(cfg, size, patch_based)

    tcfg = TrainConfig.from_dict({"checkpoint_dir": cfg.run_dir, "seed": cfg.seed, **train_section})
    train_loader = make_loader(train, tcfg.batch_size, shuffle=True, num_workers=tcfg.num_workers, generator=g,
                               balance_cubes=bool(opts.get("balance_cubes", False)))
    val_loader = make_loader(valid, tcfg.batch_size, shuffle=False, num_workers=tcfg.num_workers) if valid is not None and len(valid) else None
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


def _weights_path(cfg, run_dir, adi, section):
    """The weights a command uses: best.pt or last.pt of the run, the adapted weights of the cube when
    ``weights`` is ``"ttt"`` (``run_dir/ttt/<cube>/adapted.pt``), or any path."""
    w = section.get("weights", "best.pt")
    if w == "ttt":
        path = Path(run_dir) / "ttt" / adi.name / "adapted.pt"
        if not path.exists():
            raise FileNotFoundError(f"no adapted weights for {adi.name}; run `specklenet ttt` first ({path})")
        return path
    in_run = Path(run_dir) / w
    if in_run.exists() or not Path(w).exists():
        return in_run
    return Path(w)


def _run_context(run_cfg):
    """How the context channels were built in the training, read back from the run and its dataset:
    False when the model takes no context, else the parameters of ``cube_context`` (True for the defaults)."""
    if len(run_cfg.get("channel_names", [])) <= len(run_cfg.get("bands", [])):
        return False
    h5 = (run_cfg.get("dataset") or {}).get("path")
    if h5 and Path(h5).exists():
        ctx = read_meta(Path(h5)).get("context")
        return dict(ctx) if ctx else True
    return True


def _load_for_cube(cfg, cube_path, section):
    model, sampler, normalizer, run_cfg = load_run(cfg.run_dir, cfg.device)
    adi, _ = prepare_cube(cfg, cube_path, normalizer)
    weights = _weights_path(cfg, cfg.run_dir, adi, section)
    if weights.resolve() != (Path(cfg.run_dir) / "best.pt").resolve():
        model.load_state_dict(load_checkpoint(weights, cfg.device or "cpu")["model"])
        model.eval()
    return model, sampler, normalizer, run_cfg, adi, weights


REDUCE_KEYS = ("K", "batch_size", "gain", "alpha", "imlib", "collapse", "nproc", "min_coverage", "stride", "patch", "radius")


def _reduce_kwargs(section, run_cfg):
    kw = {k: section[k] for k in REDUCE_KEYS if k in section}
    kw["context"] = _run_context(run_cfg)
    kw["reference"] = run_cfg.get("reference")
    return kw


def _peak(adi, snr, r_in, r_out):
    """Position and value of the highest S/N per band, in pixels and in (sep mas, pa deg) about the centre."""
    cy, cx = adi.center
    yy, xx = np.mgrid[: snr.shape[-2], : snr.shape[-1]]
    r = np.hypot(yy - cy, xx - cx)
    field = (r >= r_in) & (r < r_out)
    out = []
    for c in range(snr.shape[0]):
        m = np.where(field, snr[c], -np.inf)
        y, x = np.unravel_index(int(np.argmax(m)), m.shape)
        out.append({"band": str(adi.bands[c]) if adi.bands is not None else c, "snr": float(m[y, x]),
                    "y": int(y), "x": int(x), "sep_mas": float(adi.px_to_mas(r[y, x])),
                    "pa_deg": float(np.degrees(np.arctan2(y - cy, x - cx)) % 360.0)})
    return out


def predict_from_config(cfg, cube_path):
    """`specklenet predict`: the prior (or the adapted weights) on one cube -> prediction, residual, final
    image and S/N map in ``run_dir/predict/<cube>/`` (products.npz, summary.json, reduction.png)."""
    section = dict(cfg.predict)
    model, sampler, normalizer, run_cfg, adi, weights = _load_for_cube(cfg, cube_path, section)
    out = Path(section.get("out") or Path(cfg.run_dir) / "predict" / adi.name)
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(int(section.get("seed", cfg.seed)))
    products = reduce(model, adi, normalizer, sampler, device=cfg.device, generator=g,
                      snr=bool(section.get("snr", True)), **_reduce_kwargs(section, run_cfg))
    arrays = {k: products[k] for k in ("final", "snr", "coverage", "gain") if products.get(k) is not None}
    if section.get("save_cubes", False):
        arrays.update(pred=products["pred"], residual=products["residual"])
    np.savez_compressed(out / "products.npz", angles=adi.angles, **arrays)
    summary = {"cube": adi.name, "n_frames": int(adi.n_frames), "bands": list(map(str, adi.bands or [])),
               "weights": str(weights), "K": int(section.get("K", 20)), "r_in_px": products["r_in_px"],
               "r_out_px": products["r_out_px"], "coverage_min": int(products["coverage"].min()),
               "peak": _peak(adi, products["snr"], products["r_in_px"], products["r_out_px"])
               if products.get("snr") is not None else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if section.get("figure", True):
        from .plots import plot_reduction

        plot_reduction(adi, products, out / "reduction.png", title=f"{adi.name}, {weights.name}")
    log.info("reduced %s with %s -> %s", adi.name, weights.name, out)
    return products, summary


BASELINES = {"median": median_adi, "pca_annular": pca_annular_baseline, "pca": pca_full_baseline}


def _baseline_fn(spec, sampler):
    """A ``reduce_fn`` for :func:`contrast_curve` from a baseline spec ``{"algo": ..., **kwargs}`` or a name."""
    spec = {"algo": spec} if isinstance(spec, str) else dict(spec)
    algo = spec.pop("algo")
    if algo not in BASELINES:
        raise ValueError(f"unknown baseline {algo!r}; one of {sorted(BASELINES)}")
    if algo == "median":
        spec.setdefault("r_in_px", sampler.r_in), spec.setdefault("r_out_px", sampler.r_out)
    elif algo == "pca_annular":
        spec.setdefault("r_in_px", sampler.r_in)
    name = spec.pop("name", algo if "ncomp" not in spec else f"{algo}_k{spec['ncomp']}")
    fn = BASELINES[algo]
    return name, (lambda a: fn(a, **spec))


def evaluate_from_config(cfg, cube_path):
    """`specklenet evaluate`: contrast curve of the prior (or the adapted weights) on one cube, against the
    baselines of the ``evaluate`` section, in ``run_dir/evaluate/<cube>/`` (one csv per curve, the paired
    differences, summary.json, contrast.png). The cube must hold no known companion."""
    section = dict(cfg.evaluate)
    model, sampler, normalizer, run_cfg, adi, weights = _load_for_cube(cfg, cube_path, section)
    out = Path(section.get("out") or Path(cfg.run_dir) / "evaluate" / adi.name)
    out.mkdir(parents=True, exist_ok=True)
    seps = [float(s) for s in section.get("seps_mas", [300, 400, 500, 600, 800])]
    r_max_mas = float(adi.px_to_mas(min(adi.cube.shape[-2:]) / 2 - adi.fwhm))
    outside = [s for s in seps if s > r_max_mas]
    if outside:
        raise ValueError(f"separations {outside} mas fall outside the field of {adi.name} (at most "
                         f"{r_max_mas:.0f} mas for a full aperture ring); change evaluate.seps_mas")
    curve_kw = dict(n_positions=int(section.get("n_positions", 10)), fpf=section.get("fpf", 2.867e-7),
                    band=section.get("band", 0), start_pa=float(section.get("start_pa", 0.0)),
                    golden=bool(section.get("golden", True)), imlib=section.get("imlib", "vip-fft"))
    contrast = section.get("contrast", 1e-3)
    seed = int(section.get("seed", cfg.seed))
    rkw = _reduce_kwargs(section, run_cfg)

    def model_fn(a):
        return reduce(model, a, normalizer, sampler, device=cfg.device, snr=False,
                      generator=torch.Generator().manual_seed(seed), **rkw)["final"]

    curves = {"model": contrast_curve(model_fn, adi, seps, contrast, **curve_kw)}
    paired = {}
    for spec in section.get("baselines", [{"algo": "pca_annular", "ncomp": 10}]):
        name, fn = _baseline_fn(spec, sampler)
        curves[name] = contrast_curve(fn, adi, seps, contrast, **curve_kw)
        paired[name] = paired_dmag(curves["model"], curves[name])
    for name, cv in curves.items():
        cv.to_csv(out / f"curve_{name}.csv", index=False)
    for name, pd_ in paired.items():
        pd_.to_csv(out / f"paired_{name}.csv", index=False)
    summary = {"cube": adi.name, "weights": str(weights), "seps_mas": seps, "contrast_injected": contrast,
               **{k: v for k, v in curve_kw.items() if k != "imlib"},
               "dmag_model": {str(s): float(d) for s, d in zip(curves["model"]["sep_mas"], curves["model"]["dmag"])},
               "gain_mag": {name: {"mean": float(pd_.loc[pd_["reached"], "dmag"].mean()) if pd_["reached"].any() else None,
                                   "per_sep": {str(s): float(d) for s, d in zip(pd_["sep_mas"], pd_["dmag"])}}
                            for name, pd_ in paired.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    if section.get("figure", True):
        from .plots import plot_contrast

        plot_contrast(curves, out / "contrast.png", paired=paired, title=f"{adi.name}, {weights.name}")
    log.info("contrast curve of %s on %s -> %s", weights.name, adi.name, out)
    return curves, paired, summary
