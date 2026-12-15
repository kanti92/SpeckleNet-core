# Architecture and interfaces

This document is the contract between the stages of `specklenet_core`. Every module is written against it, so
the stages can be developed and tested independently and read from top to bottom. The order of the sections is
the order of the pipeline and the order in which a module may import another one (a stage imports only from the
stages above it and from `types`, never from the ones below).

```
types                ADICube, the object that travels through the pipeline
data/                1. from the FITS files to the training file
masking/             2. what is hidden and how the whole field gets covered
models/              3. networks that predict the hidden pixels
losses/              4. what is optimised
training/            5. fitting the prior, adapting it to one cube (test-time training)
inference/           6. from the model to the residual, the derotated image and the S/N map
evaluation/          7. injections, contrast curves, baselines
synthetic            synthetic ADI cubes for the demo and the tests
config, cli          configuration dataclasses and the command line
```

## Conventions that hold everywhere

**Arrays.** A sequence is `(C, T, H, W)` in numpy (bands, frames, rows, columns) and a batch of frames is
`(B, C, H, W)` in torch. Frames are square. The star is at `vip_hci.var.frame_center(frame)`, and that is the
only centre convention in the package. Radii in pixels are measured from that centre; separations in the
configuration and the user-facing functions are in milliarcseconds and are converted with `ADICube.pixel_scale`.

**Derotation.** Always `vip_hci.preproc.cube_derotate(cube, angles, imlib=..., interpolation=...)` with the
default `imlib="vip-fft"` for products and `"opencv"` (Lanczos-4) where speed matters and the caller says so.
The only exception is the differentiable derotation inside `losses/temporal.py`, which uses
`torch.nn.functional.grid_sample` about the same centre as VIP, and is documented as a training loss and never a
measurement. Angles keep the sign convention of VIP; a reduction that stores them with the opposite sign is
handled by `reverse_angles=True` in `data.io`, nowhere else.

**Randomness.** Every function that draws random numbers takes a `numpy.random.Generator` or a
`torch.Generator` (argument `rng` or `generator`); nothing uses the global state. Seeds live in the
configuration.

**Units of the model.** Networks see normalised frames (`data.normalize`), the loss works in units of the
robust noise sigma per band, and everything that is measured (fluxes, contrasts, S/N) is computed after
`denormalize` in the units of the raw cube.

**Masks.** A mask is a boolean tensor `(B, C, H, W)`, `True` where the pixel is hidden from the network. Pixels
outside the working field (`valid` mask, False outside the annulus between `r_in` and `r_out`) are never hidden
and never in the loss.

**Style.** Every `.py` starts with `#! /usr/bin/env python`, `__author__ = "Carles Cantero Mitjans"` and a module
docstring indented by four spaces that says what the module does and why in two to ten lines. Functions and
classes carry numpy-style docstrings. Comments explain decisions, not syntax. `ruff` with `E9` and `F` must pass,
line length 120. No code, comment, docstring or commit mentions an AI assistant. No cluster paths, accounts, star
or target names, survey tables, internal file names or results anywhere in the repository; file-name conventions
of a public data centre are allowed only inside `data/io.py` as an optional adapter.

**Tests.** `pytest` on CPU with the synthetic cube, every test under a few seconds, the whole suite under two
minutes. Networks are tested at tiny sizes (frames of 32 or 48 pixels, 8 channels). Nothing in the tests reads a
file outside the repository.

## types

```python
@dataclass
class ADICube:
    cube: np.ndarray        # (C, T, H, W) float32
    angles: np.ndarray      # (T,) degrees
    psf: np.ndarray         # (C, h, w) normalised PSF, odd size
    fwhm: float             # pixels
    pixel_scale: float      # mas / px
    star_flux: np.ndarray   # (C,) flux of the raw PSF in a 1-FWHM aperture
    bands: tuple = ("band0",)
    name: str = "cube"
    meta: dict = {}
```

Helpers: `n_bands`, `n_frames`, `size`, `center`, `mas_to_px`, `px_to_mas`, `with_cube(cube, **meta)`,
`select_frames(idx)`, `to_dict()`, `from_dict(d)`.

## synthetic

`make_synthetic_cube(n_frames=60, size=96, n_bands=2, fwhm=4.0, pixel_scale=12.25, total_rotation=40.0,
companions=(), noise=1.0, evolve=0.02, n_blobs=400, halo=3.0, star_counts=1e5, speckle_level=1.0, modulation=0.0,
mod_cycles=1.0, seed=0) -> ADICube`

A quasi-static speckle field (a sum of PSF-sized blobs whose amplitudes fluctuate from frame to frame by
`evolve` about their mean, with a drift-free lognormal factor, and optionally follow a low-order pattern that
turns `mod_cycles` times over the sequence with amplitude `modulation`, the structured evolution a learned
model can follow and a temporal median cannot), scaled with the halo by `speckle_level` relative to a star of
`star_counts` counts in a 1-FWHM aperture (the defaults stand for a modest coronagraph and a faint star, the
demo uses `speckle_level=0.03`, `star_counts=1e8`, `modulation=0.3`), a radial halo that falls as a power law, photon noise, a Gaussian PSF of the given FWHM, and optional
companions `(sep_mas, pa_deg, contrast)` that rotate with the parallactic angle, injected with
`vip_hci.fm.frame_inject_companion` so the injection convention is the same as in `evaluation`. The second band is
the first one scaled in radius by the wavelength ratio plus independent noise. Angles span `total_rotation`
degrees. `meta["truth"]` records the companions.

## data

| module | public API |
|---|---|
| `io.py` | `read_cube(cube_path, angles_path, psf_path, bands=None, pixel_scale=12.25, psf_size=19, psf_frame="mean", reverse_angles=False, name=None) -> ADICube`; `sphere_dc_paths(folder) -> (cube, angles, psf)` optional adapter for the SPHERE Data Centre layout; `find_cubes(root, pattern) -> list[Path]`; `cube_name(path)` |
| `clean.py` | `class Cleaner(fov_size=None, bad_frames=True, ssim_thr=0.9, min_keep_frac=0.7, mse_sigma=5, bright_sigma=5, bad_pixels=True, badpix_sigma=5, protect_radius_px=0, recenter=False, max_frames=None)`, `Cleaner.run(adi, rng=None) -> ADICube` (all bands keep the same frames; report in `meta["clean"]`); free functions `crop`, `drop_bad_frames`, `fix_bad_pixels`, `measure_centre`, `recentre`, `cap_frames`, `is_flux_outlier(adi, reference)` |
| `normalize.py` | `class Normalizer(kind="signed_log", scope="fullframe", stat="mean_std")`, `fit(cubes: list[ADICube]) -> self`, `transform(adi) -> ADICube`, `inverse(adi_or_array, band=None) -> ...`, `to_dict()` / `from_dict()`; kinds `signed_log`, `asinh`, `standardize`, `log`, `minmax`; scopes `fullframe` and `annular` (per 1-px ring, statistics in an FWHM-wide window) |
| `context.py` | `cube_context(adi_norm, annulus_fwhm=1.0, min_rot_fwhm=1.0) -> np.ndarray (R, T, H, W)` with channels `[median per band, std per band, n_ref]` built from the frames that rotated enough; `reference_frames(adi_norm, n=8, mode="mosaic" or "direct", sep_mas=None, tags=True, rng=None) -> (np.ndarray (T, n, S, H, W), names)` |
| `split.py` | `stable_order(names, seed) -> list` (blake2b of `seed:name`), `split_cubes(names, val_frac, test_frac, seed) -> dict(train, valid, test)` |
| `build.py` | `class DatasetBuilder(cleaner, normalizer, context=True, frames=True, patches=None, max_frames=200, val_frac=0.15, test_frac=0.0, seed=0, store_dtype="float16")`, `build(cubes: list[ADICube] or paths, out_path) -> Path` writes the h5 below; `read_meta(path)` |
| `patches.py` | `extract_patches(adi_norm, size=32, n_per_frame=64, r_in_fwhm=1.5, r_out=None, rng=None) -> (patches (N, C, p, p), centres (N, 2), frame_idx (N,))` (`rng` required); `centre_disc_mask(size, radius) -> bool (p, p)` (the same function is exposed by `masking`, which may not be imported from `data`); `patch_sequences(...)` for the window of VideoMAE |
| `loader.py` | `class FrameDataset(h5_path, split, bands=None, context=True, reference=None, dtype="float32", in_memory=True)` returning dict `x (Cin, H, W)`, `angle`, `cube_id`, `frame_idx`, and `ref (n, S, H, W)` when reference frames are requested; `class PatchDataset(...)` returning `x (C, p, p)`; `class WindowDataset(h5_path, split, window=16)` returning `x (W, C, H, W)` for VideoMAE; `make_loader(dataset, batch_size, shuffle, num_workers, generator, balance_cubes=False)`; `cube_sequence_sampler(dataset, seq_frames, generator)` for the temporal loss |

HDF5 layout written by `build.py`:

```
/meta                 JSON string: bands, channel_names, cube_names {id: name}, split {name: split},
                      angles {id: [..]}, fwhm {id: ..}, pixel_scale, clean params, normalizer (to_dict), version
/train|valid|test/
    frames            (N, C + R, H, W) store_dtype      normalised frames and context channels
    cube_id           (N,) int32
    frame_idx         (N,) int32                          index in the cleaned cube, so the angle is recoverable
    angle             (N,) float32
    patches           (M, C, p, p) store_dtype            only when patches were requested
    patch_cube_id, patch_frame_idx, patch_centre          (M,), (M,), (M, 2)
```

## masking

```python
class MaskSampler:
    def __init__(self, size, shape="annulus", band_mode="shared", width_px=8, ratio=0.5, gap_px=4,
                 arc=1.0, n_arcs=1, r_in_px=6, r_out_px=None, layout="cyclic", patch_px=16, ratio_spread=0.15):
    def sample(self, batch, n_bands, generator=None) -> torch.BoolTensor (B, C, H, W)     # training masks
    def strata(self, K, n_bands, generator=None) -> torch.BoolTensor (K, C, H, W)          # inference, every valid pixel hidden at least once
    valid: torch.BoolTensor (H, W)                                                         # working field
```

Shapes `annulus`, `arc`, `wedge`, `grid` (square patches, for the patch U-Net) and `disc` (the centre disc of a
patch, for U-Net++ and ConStruct) and `freeform` (random blobs, brush strokes, arcs and rotated rectangles of
any size and position, sized by `width_px`, each draw hiding a fraction uniform in `ratio +- ratio_spread`; its
inference passes are chosen greedily to cover the field). Band modes `shared`, `independent`, `complementary`, `band`, `mixed`.
`coverage(masks, per_band=False) -> (H, W) int` counts how often each pixel was hidden (the minimum over bands for `(K, C, H, W)` masks, or `(C, H, W)` with `per_band=True`). `strata(K)` with `K >= L / width_px` radial strata hides every valid pixel at least once by construction; inference checks `coverage` anyway and adds passes if needed. Token masks for the MAE family are
derived from pixel masks with `pixel_to_token_mask(mask, patch)` (a token is hidden when any of its pixels is).

## models

Every inpainting network inherits `MaskedModel(nn.Module)` and implements

```python
def forward(self, x, mask, ref=None, valid=None) -> torch.Tensor   # prediction with the shape of the data channels of x
```

- `x` is `(B, Cin, H, W)`; the first `n_bands` channels are the data bands, the rest are context channels. The
  network replaces the hidden data pixels by a learned token per band and appends one mask channel per band
  before the first convolution (`MaskedModel.prepare_input`).
- `ref` is `(B, n, S, H, W)` for the networks that look at other frames (`frame_attention`, `sym_attention`,
  `convlstm`, `conv3d`, the cross-attention MAE); `valid` is `(B, n)` for padded slots.
- The output is `(B, n_bands, H, W)` (or `(B, n+1, n_bands, H, W)` for the symmetric time models that fill every
  frame, flagged by `model.fills_all_frames = True`).
- Hyper-parameters are constructor arguments with the defaults of the research code; the registry maps a
  name to a class: `unet`, `unet_diffusion`, `unet_frame_attention`, `unet_sym_attention`, `unet_convlstm`,
  `unet3d`, `mae`, `mae_cross`, `resnet_dilated`, `unetpp`, `construct`, `videomae`, `video_diffusion`, `vae`.
  `build_model(name, **kwargs)`.
- `DiffusionUNet` (`unet_diffusion`) is the U-Net trained as a region-aware diffusion model (RAD, Kim, Suh & Lee,
  arXiv 2412.09191). Noise is added only to the hidden pixels, so the visible pixels and the context stay clean at
  every step and filling a mask is the plain reverse process. The network receives the noise level of every pixel
  (sin / cos features and two 1x1 convolutions appended to the input) and predicts the clean frame, not the noise,
  so its loss is the one of every other network and one sampler step is the task of the plain U-Net. In training
  mode `forward` draws one noise step per sample (`t_group` samples share it, set it to the temporal `seq_frames`);
  in evaluation mode it runs a DDIM sampler (`sample_steps` passes, `samples` fills averaged, `eta`), whose noise
  comes from a generator seeded with `sample_seed`, so a prediction is reproducible. `sample(x, mask,
  return_samples=True)` returns every fill, their scatter being the uncertainty of the prediction. The flag
  `denoising = True` makes the training step pass the clean target to `forward`, which noises it instead of the
  input, so an injected companion under the mask never reaches the network.
- `VideoDiffusion` (`video_diffusion`, after the diffusion track of Omer Rochman) is an unconditional diffusion prior of
  windows of frames, `forward(x (B, T, Cin, H, W), mask) -> (B, T, C, H, W)`, flags `window_based = True` and
  `prior = True`. A video U-Net (frames as a batch for the 2-D convolutions, residual blocks modulated by the noise
  level, attention over time whose queries and keys come from the frame times) is wrapped in the EDM preconditioning
  of Karras et al. (2022) with a variance-preserving schedule. The flag `prior` makes the training step call
  `prior_loss` on the clean window, a denoising loss at a random noise level weighted by `(alpha/sigma)^2 + 1`; the
  mask is not used in training. At inference `forward` samples the prior with a predictor-corrector sampler and,
  after every step, the Predict-Project-Renoise projection (Rochman et al. 2026, arXiv 2601.21033), Adam steps on the
  noisy state so that its denoised window matches the visible pixels, then noise again to the level of the step.
  `generate(n, size)` draws new windows with no constraint. Only the data bands are modelled (the context channels
  are accepted and unused), the frame times are the positions in the window, and the test-time adaptation, which
  feeds single frames, does not apply. The backbone, the denoiser, the loss and one constrained sampler step were
  checked against the original implementation to float precision.
- `VAE` is the one non-masked network, `forward(x, generator=None) -> (recon, mu, logvar)`, trained as a denoiser; it is in the registry as `vae` for convenience.
- `VideoMAE` works on windows, `forward(x (B, T, Cin, H, W), mask) -> (B, T, C, H, W)`, flag `window_based = True`; the loss is taken on `model.predicted_mask(mask, T)` (whole tubelets).
- The time models that fill every frame (`unet_sym_attention`, `unet_convlstm`, `unet3d`) return `(B, n+1, C, H, W)`, the frame first and then the slots in `ref` order; the loss weights slot j by `valid[:, j]`. Their context channels go to the frame's slot only, the reference slots receive zeros there, which is what closes the statistics leak of the research code.
- No network knows about files, cubes, normalisation or losses.

Modules: `base.py` (`MaskedModel`, `prepare_input`, `predict_batch`), `diffusion.py` (`DiffusionUNet`), `video_diffusion.py` (`VideoDiffusion`, video U-Net, PPR sampler), `blocks.py` (adaptive GroupNorm, residual ConvBlock, DropPath, bottleneck attention, transformer block,
patch embedding, learned 2-D positional embedding), `unet.py`, `temporal.py` (frame attention, symmetric
attention, ConvLSTM mixing, 3-D U-Net), `mae.py` (MAE and cross-attention MAE), `videomae.py` (tubelet embedding,
tube masking, space-time attention), `resnet.py`, `unetpp.py`, `construct.py`, `vae.py`, `registry.py`.

## losses

```python
masked_loss(pred, target, mask, valid, sigma, kind="huber", delta=1.0) -> scalar        # mean over hidden valid pixels, error / sigma[c]
temporal_variance_loss(residual, angles, center, r_in, r_out, fwhm_px, min_shift_fwhm=0.5) -> scalar   # 4S loss, differentiable derotation
flux_loss(pred, target, mask, companions, aperture_fwhm, sigma) -> scalar
vae_loss(recon, target, mu, logvar, beta) -> scalar
class LossBalancer                                                                       # running-ratio weighting of two terms
estimate_sigma(frames, valid) -> np.ndarray (C,)                                         # 1.4826 MAD of the valid pixels
```

## training

```python
@dataclass
class TrainConfig: epochs, batch_size, lr, weight_decay, warmup_epochs, schedule ("cosine"|"plateau"|"constant"),
                   grad_clip, amp, seed, loss (kind, delta), temporal (weight, seq_frames, ramp_epochs, ...),
                   flux (weight, ...), val_every, checkpoint_dir, time_budget_h, num_workers
class Trainer:
    def __init__(self, model, sampler, train_loader, val_loader, config, device=None)
    def fit(self) -> dict history            # writes best.pt, last.pt, resume.pt, history.json, config.json
    def resume(self, path)
    def validate(self) -> dict               # fixed masks (generator seeded once), so the curve is comparable across epochs
def adapt(model, adi_norm, sampler, params="norm"|"last"|"decoder"|"all", steps=200, lr=1e-4, optimizer="adamw",
          schedule="cos", batch_size=32, inject=None, holdout="half", stop="fixed", generator=None, device=None) -> (model, trajectory)
```

Single GPU (CUDA, MPS or CPU), optional automatic mixed precision, no distributed training. Validation masks
are fixed. The scheduler follows the validation loss on fixed masks.

## inference

```python
predict_cube(model, adi_norm, sampler, K=20, batch_size=32, ref=None, device=None, generator=None) -> (pred (C, T, H, W), coverage (H, W))
residual(adi, pred_denorm, gain=None|"ridge", alpha=0.1) -> np.ndarray (C, T, H, W)
derotate_collapse(residual, angles, imlib="vip-fft", collapse="median") -> (C, H, W)
snr_map(final, fwhm, r_in_px, r_out_px) -> (C, H, W)        # vip_hci.metrics.snrmap on the annulus
reduce(model, adi, normalizer, sampler, K, ...) -> dict(pred, residual, final, snr)   # the whole chain
```

## evaluation

```python
inject(adi, sep_mas, pa_deg, contrast, bands=None) -> ADICube          # vip_hci.fm.frame_inject_companion frame by frame, rotating with the angles
aperture_flux(frame, y, x, fwhm) -> float
contrast_curve(reduce_fn, adi, seps_mas, contrast_per_sep, n_positions=10, fwhm=None, fpf=2.87e-7) -> pandas.DataFrame   # per separation: tau, noise, contrast (Mawet t-test), c_min
paired_dmag(curve_a, curve_b) -> DataFrame
pca_annular_baseline(adi, ncomp, fwhm, r_in_px, delta_rot) -> (C, H, W) final image
median_adi_baseline(adi) -> (C, H, W)
```

`reduce_fn(adi) -> (C, H, W)` is any callable that turns a cube into a final image, so the same curve code
serves the models and the baselines.

## config and cli

`config.py` holds the dataclasses `DataConfig`, `MaskConfig`, `ModelConfig` and `Config`, whose `train`,
`ttt`, `predict` and `evaluate` sections are plain dicts validated by the stage that reads them
(`TrainConfig.from_dict`, the keyword arguments of `adapt`, `reduce` and `contrast_curve`).
`load_config(path_or_dict, overrides) -> Config` reads JSON, applies `section.key=value` overrides (values
parsed as JSON when they parse) and rejects unknown keys. `cli.py` exposes
`specklenet synthetic | build | train | ttt | predict | evaluate --config file.json [overrides]`. `configs/`
holds one example JSON per command, with relative paths only.

`pipeline.py` is the only module that knows every stage, one function per command:

```python
train_from_config(cfg) -> history dict                      # picks dataset class, sampler and channel counts for the model family
load_run(run_dir, device, weights="best.pt") -> (model, sampler, normalizer, run_cfg)   # from config.json of the run
prepare_cube(cfg, cube_path, normalizer) -> (adi, adi_norm)  # load, clean as in the training, normalise
ttt_from_config(cfg, cube_path) -> (adapted model, trajectory)        # run_dir/ttt/<cube>/{adapted.pt, trajectory.csv, summary.json}
predict_from_config(cfg, cube_path) -> (products, summary)  # run_dir/predict/<cube>/{products.npz, summary.json, reduction.png}
evaluate_from_config(cfg, cube_path) -> (curves, paired, summary)     # run_dir/evaluate/<cube>/{curve_*.csv, paired_*.csv, summary.json, contrast.png}
```

`predict` and `evaluate` read back from the run how the context channels and the reference frames were
built (`channel_names`, `reference` and the dataset meta), so that inference cannot be fed channels the
model was not trained on. `weights` in their section is `best.pt`, `last.pt`, a path, or `ttt` for the
adapted weights of the cube. The `evaluate` section lists the baselines as `{"algo": median | pca_annular |
pca, **kwargs}`; every curve is computed with the same injections. `plots.py` draws the two figures
(`plot_reduction`, `plot_contrast`) with the automatic colour scale of imshow.

## Deviations from this document found while building

Recorded here rather than silently changing the text above.

- `models/base.py` holds `MaskedModel`, `prepare_input` and `predict_batch`; VideoMAE is `window_based`
  and `UNet3D`, `ConvLSTMUNet` and `SymAttentionUNet` are `fills_all_frames`.
- `coverage` takes the minimum over bands, so K passes guarantee every pixel of every band.
- `vae` is in the registry with `n_context` ignored; it is trained with `task="denoise"`.
- `centre_disc_mask` exists in `masking` (torch) and in `data.patches` (numpy); both use `frame_center`
  and the strict inequality, and a test checks they agree.
- `Trainer.fit` returns `history_dict()`, the per-epoch lists plus `best_epoch`, `best_val`, `last_epoch`,
  `stopped_by_budget`, `lr_reductions`, `n_params`, `sigma`, the same content as `history.json`.
