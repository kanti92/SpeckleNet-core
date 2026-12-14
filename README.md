# SpeckleNet-core

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2-ee4c2c.svg)](https://pytorch.org/)
[![VIP](https://img.shields.io/badge/VIP-1.6-4b8bbe.svg)](https://github.com/vortex-exoplanet/VIP)
[![tests](https://github.com/kanti92/SpeckleNet-core/actions/workflows/tests.yml/badge.svg)](https://github.com/kanti92/SpeckleNet-core/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

SpeckleNet is a deep-learning pipeline for the direct imaging of exoplanets. It builds datasets from telescope observations, trains models on them and runs inference to find planets in new observations.

## Summary

In high-contrast imaging, a ground-based telescope uses a coronagraph to block most of the light of a star, so that faint objects around it can be seen. Each observation is a sequence of images of the star (3D, or 4D when several wavelengths are recorded). However, even after cleaning and preprocessing, these images are dominated by speckle noise, a pattern of starlight that can be a million times brighter than the planet and looks just like it (see Fig. 1a). To see the planets, the speckle noise is usually modelled and subtracted with linear methods such as principal component analysis (PCA), which builds a low-rank model of the noise from the images of the sequence. However, a linear model captures only part of the structure of the noise, and since it is built from images that also contain the planet, it absorbs part of the planet's light too. The idea behind SpeckleNet is to shift from fitting the noise in each sequence to learning it from thousands of observations (Fig. 1b). The training set is made of the images of these sequences, so the models learn the spatial, temporal and spectral correlations of the speckle noise (Fig. 1c).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/dataset_dark.gif">
  <img alt="A telescope observation is a sequence of frames in which the star sits at the centre, surrounded by speckle noise that can hide a planet; the archive holds several thousand such observations from one telescope, split into training, validation and test, and each of the more than 500 000 training samples is one frame with the median and spread of the other frames of its observation" src="docs/figures/dataset.gif">
</picture>

<p align="center"><sub><b>Figure 1</b> &nbsp;·&nbsp; <i>From telescope observations to training samples</i></sub></p>

With this training set, SpeckleNet trains its models through **self-supervised inpainting**. Parts of each image are hidden, and the model learns to predict them from the rest of the image and from the other images of the sequence, so it never sees the pixels it predicts and cannot reproduce the planet. SpeckleNet compares three approaches to inpainting, convolutional encoder–decoders such as the U-Net, masked autoencoders built on vision transformers, and diffusion models (Fig. 2).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/models_dark.gif">
  <img alt="One masked training sample filled in three ways and compared with the truth, by a U-Net from the encoder to the latent space and the decoder, by a masked autoencoder whose transformer encoder sees only the visible patches and whose decoder predicts the hidden ones, and, as a schematic, by diffusion, in which noise is added to the hidden pixels step by step, a U-Net learns to predict that noise, and at inference it removes the noise step by step" src="docs/figures/models.gif">
</picture>

<p align="center"><sub><b>Figure 2</b> &nbsp;·&nbsp; <i>Three approaches to inpainting a training sample, with a new random mask at every training step</i></sub></p>

The idea of SpeckleNet was presented at the [In the Spirit of Lyot 6 conference](https://www.youtube.com/watch?v=DTm-stt0hEs) (Caltech, USA, February 2026) and at the [On the shoulders of giants conference](https://indico.ict.inaf.it/event/3326/contributions/25209/) (Turin, Italy, March 2026). However, it is not published yet, which is why this repository contains the code of the whole pipeline but not the scientific results, the observations, the preprocessed dataset or the trained models, which will be released together with the paper.

The following animation summarizes the end-to-end process of SpeckleNet, from the training of the network to the detection of a planet in a new sequence. Nevertheless, for a more detailed explanation of the problem and exoplanet direct imaging in general, see [docs/background.md](docs/background.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/inpainting_dark.gif">
  <img alt="A masked network inpaints one frame of a real SPHERE sequence in two channels, and the planet it cannot reconstruct remains in the reconstruction error" src="docs/figures/inpainting.gif">
</picture>

*SpeckleNet on real observations from the SPHERE-IRDIS instrument, in two wavelength channels (the H2 and H3 bands). **2 · Training.** Random masks hide parts of a frame and the network learns to predict them from the visible pixels and from the median and spread of the other frames. The hidden pixels are known, so the loss needs no labels. The network output is shown from random weights to the end of the training. **3 · Inference.** On a new sequence from the ESO archive, in which one fake planet 10⁻⁴ times as bright as the star was injected at 0.43″, masks hide parts of the frame **(a)**, the same annuli in both channels, different ones or complementary ones, and the network reconstructs the hidden pixels **(b)** until every pixel has been reconstructed several times without being seen. The planet is not predictable from its surroundings, so it remains in the reconstruction error **(c)**. The U-Net shown here was trained on only four SPHERE sequences, on a laptop, and adapted to the new one by test-time training.*

## Highlights

- **Problem.** Finding planets a million times fainter than the structured noise around their star in sequences of telescope images.
- **Approach.** Self-supervised masked inpainting. The network learns to reconstruct hidden parts of a frame from the rest of the sequence, so whatever it cannot predict, such as a planet, is left in the residual. No labels are needed.
- **Models.** Twelve architectures in PyTorch behind one interface, residual U-Nets with temporal attention, a ConvLSTM, a 3-D U-Net, masked autoencoders and VideoMAE (vision transformers), a dilated ResNet, U-Net++ and a variational autoencoder.
- **Training.** Physics-informed losses in units of the photon noise, mixed precision on GPU or CPU, warm-up and cosine schedule, checkpoints and resume, and test-time training that adapts a trained model to each new sequence.
- **Evaluation.** Injection of fake planets and contrast curves against annular PCA, the standard method of the field.
- **Engineering.** A modular package with a command-line interface, JSON configs, an end-to-end notebook, and a pytest suite run by GitHub Actions on every push.

## Why it is hard

Direct imaging separates the light of a planet from that of its star. Even with adaptive optics and a coronagraph, the image of the star is surrounded by **speckles**, residual starlight scattered by imperfect optics, which look exactly like a planet and can be a thousand to a million times brighter. Observations are therefore recorded as sequences in which speckles and planets behave differently. In angular differential imaging the sky rotates during the sequence while the speckles stay in place, and in spectral differential imaging the speckles move with wavelength while the planet does not. Classical post-processing builds a model of the speckles from the sequence itself, subtracts it from every frame and combines the residuals. Because that model is fitted to data that contain the planet, it absorbs part of it, an effect called **planet self-subtraction** ([Pueyo 2016](https://doi.org/10.3847/0004-637X/824/2/117)) that can remove more than 90 % of the light of a planet close to the star.

A step-by-step introduction, with figures and animations, is in [A primer on high-contrast imaging](docs/background.md).

## The idea

SpeckleNet replaces only the first step, the model of the speckles, and keeps the rest of the procedure. Instead of fitting the model to the sequence under study, it trains a neural network on thousands of sequences of other stars, and it treats the task as **inpainting**. Part of a frame is hidden, annuli, arcs or patches, and the network reconstructs the hidden pixels from the visible ones and from the other frames of the sequence. The training data are the raw sequences themselves, so no labels are needed. A speckle field is structured and predictable from its context, so the network learns to reproduce it. A planet is an isolated blob unrelated to its surroundings, so the network cannot reproduce it and it is left behind in the residual, the frame minus the prediction. At inference, successive masks cover the whole frame, so that every pixel is predicted by a network that never saw it.

Two things make this harder than ordinary image inpainting. The planet is up to a million times fainter than the texture, so the reconstruction must be unbiased down to the level of the photon noise, which is why the loss is measured in units of that noise and why the prediction at each pixel is averaged over several masks. And the texture is not fixed, it evolves slowly from frame to frame, so the neighbouring frames carry information and the networks receive them, as extra channels or through attention over the sequence.

![The input channels of the network, the masked U-Net, its prediction of the hidden pixels and the loss](docs/figures/model_inputs.png)

*What every network of the package receives and returns, drawn with the real channels of the synthetic example. The two image channels with the hidden pixels replaced by a learned token, one mask per channel and five context channels computed from the rest of the sequence go through the network, which predicts the hidden pixels. The loss is computed on those pixels only.*

## Why it is an interesting machine learning problem

- **Masked modelling of scientific video.** SpeckleNet belongs to the family of masked image modelling, as masked autoencoders, applied to short multi-band videos in which the signal of interest is up to a million times fainter than the background.
- **Anomaly detection by reconstruction.** The network learns the distribution of the noise from the sequences of other stars. A planet, isolated and unrelated to its surroundings, is precisely what it cannot generate, so detection reduces to the difference between the observation and its reconstruction, and no labelled planets are needed.
- **Hallucination is a failure, not a feature.** A generative model that fills a gap with plausible texture can paint a speckle over a planet and erase it, or leave a blob that looks like one. SpeckleNet therefore predicts a single best estimate of the hidden pixels instead of sampling them, measures the loss in units of the photon noise and averages every pixel over many masks.
- **No leakage of the target.** The context channels are computed only from the frames in which the planet has moved away from the pixel, so the network cannot copy the planet from the rest of the sequence.
- **Distribution shift between stars.** Every star, night and instrument setting gives a slightly different noise. A prior trained on thousands of sequences is adapted to each new sequence by test-time training on that sequence alone, with half of its frames held out to decide when to stop.
- **Physics as supervision.** The temporal loss turns the observing strategy into an objective, since once the rotation of the sky is undone the residual of a sequence must be constant in time at every pixel.

## Quickstart

Install the package and run the whole chain on synthetic data in a few minutes on a CPU, without any telescope data. The generator flags set the star's brightness, the strength of the speckles relative to it and the structured drift of the speckle field over the sequence.

```bash
pip install -e .[dev]
specklenet synthetic --out cubes/train00.npz --seed 0 --star-counts 1e8 --speckle-level 0.03 --modulation 0.3   # repeat with a few seeds
specklenet synthetic --out cubes/planet.npz  --seed 101 --star-counts 1e8 --speckle-level 0.03 --modulation 0.3 --companion 350,60,1e-5
specklenet build    --config configs/build.json                  # clean, normalise, context channels, HDF5
specklenet train    --config configs/train.json                  # masked U-Net + temporal-variance loss
specklenet predict  --config configs/predict.json --cube cubes/planet.npz   # residual, final image, S/N map
specklenet evaluate --config configs/eval.json    --cube cubes/clean.npz    # contrast curve vs annular PCA
specklenet ttt      --config configs/train.json   --cube cubes/planet.npz   # adapt the prior to one cube
```

Every command takes one JSON configuration and `section.key=value` overrides on the command line, for example `specklenet train --config configs/train.json model.name=mae train.epochs=50`. The run directory holds the weights (`best.pt`, `last.pt`), the resume point, the history and a `config.json` from which inference rebuilds the model, the mask sampler and the normaliser. `predict` and `evaluate` take `weights=ttt` to use the adapted weights of the cube.

For real data, the reader in `specklenet_core/data/io.py` loads a sequence, its parallactic angles and its point-spread function from FITS files into one `ADICube`, and `cubes` or `root` plus `pattern` in the `data` section point the builder at them. The reader covers the layout of one instrument's archive; another instrument needs a reader of a few lines returning the same object.

The notebook [`notebooks/01_end_to_end_synthetic.ipynb`](notebooks/01_end_to_end_synthetic.ipynb) runs these steps from Python, with the figures, and ends with the contrast curve and the test-time adaptation. It is executed and committed with its outputs, so it can be read without running it.

The stages are also a library:

```python
from specklenet_core.synthetic import make_synthetic_cube
from specklenet_core.data import Cleaner, Normalizer
from specklenet_core.masking import MaskSampler
from specklenet_core.models import build_model
from specklenet_core.inference import reduce

adi = Cleaner(bad_frames=True).run(make_synthetic_cube(seed=0))   # ADICube (bands, frames, H, W)
normalizer = Normalizer(kind="signed_log").fit([adi])
sampler = MaskSampler(adi.size, shape="annulus", width_px=8, ratio=0.5, r_in_px=6)
model = build_model("unet", n_bands=2, n_context=5, base_channels=32, depth=4)   # untrained here
products = reduce(model, adi, normalizer, sampler, K=20)       # pred, residual, final, snr, coverage
```

## The method, stage by stage

1. **Data.** Read the sequence, the parallactic angles and the off-axis image of the star (the point-spread function), reject bad frames and bad pixels, recentre, crop to the working field, normalise with a signed logarithm so that a dynamic range of six decades fits a network, compute per-frame context channels from the frames that rotated enough, split by sequence and write one HDF5 file. Also cut square patches for the patch-based models.
2. **Masking.** Sample what is hidden, annuli of a given width and fill fraction, arcs, wedges, square grids, or the centre disc of a patch, independently per band, shared, or complementary between bands. At inference, a stratified family of masks hides every pixel of the field at least once in K passes.
3. **Models.** All networks share one contract, they receive the frame with the hidden pixels replaced by a learned token plus a mask channel, and return the prediction. A residual U-Net with group normalisation, the same U-Net reading neighbouring frames through per-pixel attention, a symmetric variant that fills every frame of a group, a bidirectional ConvLSTM, a 3-D U-Net, a masked autoencoder (vision transformer) with optional cross-attention to reference frames, a VideoMAE with tube masking over a window of frames, a dilated ResNet, and the patch-based baselines, U-Net++, the ConStruct U-Net and a denoising variational autoencoder.
4. **Losses.** A Huber loss on the hidden pixels in units of the noise sigma of each band, plus the temporal-variance loss, the self-supervised signal of angular differential imaging turned into an objective, the derotated residual of a sequence must be constant in time at every sky pixel. A flux-preservation term on injected fake companions is available.
5. **Training.** One GPU, AdamW with warm-up and cosine schedule, gradient clipping, optional mixed precision, validation on fixed masks so the curve is comparable across epochs, checkpoints and resume. **Test-time training** adapts a trained prior to one sequence by fitting a small group of parameters (the normalisation layers, the last block, the decoder, or everything) on that sequence, with a held-out half of the frames to decide when to stop.
6. **Inference.** K masked passes per frame, the prediction at each pixel averaged over the passes in which it was hidden, an optional per-pixel ridge gain, denormalisation, derotation and median combination with [VIP](https://github.com/vortex-exoplanet/VIP), and the signal-to-noise map.
7. **Evaluation.** Fake companions injected with VIP at chosen separations and position angles, a contrast curve from the recovered flux and the noise of the clean image with the small-sample correction of Mawet et al. (2014), and the classical annular PCA as a paired baseline.

Every product is derotated with VIP about VIP's frame centre. The only other rotation in the package is the differentiable one inside the temporal loss, which is checked against VIP in the tests and is never used to measure anything.

## Repository layout

```
specklenet_core/
    types.py          ADICube, the one object every stage passes around
    synthetic.py      synthetic sequences with speckles, halo, noise, rotation and fake companions
    data/             io (FITS, npz), clean, normalize, context, split, patches, build (HDF5), loader
    masking/          mask shapes, band modes, stratified coverage, token masks
    models/           base contract, blocks, unet, temporal (attention, ConvLSTM, 3-D), mae, videomae,
                      resnet, unetpp, construct, vae, registry
    losses/           masked Huber in sigma units, temporal variance, flux preservation, VAE, balancing
    training/         trainer (schedule, AMP, checkpoints, resume), augmentations, test-time training
    inference/        K-pass prediction, residual, ridge gain, derotation, S/N map, classical baselines
    evaluation/       injections, contrast curves, paired comparison, baselines
    config.py         the configuration file and its overrides
    pipeline.py       one function per command, the only module that knows every stage
    plots.py          the figures of predict and evaluate
    cli.py            specklenet synthetic | build | train | ttt | predict | evaluate
configs/              build, train, predict, eval examples
notebooks/            the end-to-end demonstration on synthetic data
docs/architecture.md  conventions and the contract between the stages
tests/                pytest suite, CPU only, on synthetic cubes
```

The dependency between stages goes one way, each stage imports only from the stages above it, and `pipeline.py` is the only place where they meet. Arrays are `(bands, frames, H, W)` everywhere, the network sees normalised units and every measurement is made in raw units, the frame centre and every derotation are VIP's, and every random choice takes an explicit generator.

## Development

```bash
pip install -e .[dev]
ruff check .      # linter (syntax errors, undefined names, unused imports)
pytest -q         # 230 tests on synthetic cubes, CPU only, about one minute
```

The same two commands run in GitHub Actions ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) on Python 3.10 and 3.12 for every push to `main` and every pull request. The design of the package and the contract between its stages are in [`docs/architecture.md`](docs/architecture.md).

## Scope

This repository contains the code of SpeckleNet, the whole pipeline from the raw observations to the contrast curves, and runs end to end on synthetic data generated by the package itself. It does not contain the scientific results, which are not published yet, nor the observations, the trained models or the metrics obtained on real data. These will be released together with the paper.

## Related work

The temporal-variance objective follows the 4S method of Bonse et al. (2025). The patch-based U-Net baseline reproduces the architecture of ConStruct (Wolf et al. 2024). Principal component analysis in annuli, the reference reduction, is the implementation of VIP (Gomez Gonzalez et al. 2017, Christiaens et al. 2023).

## Author

Carles Cantero Mitjans, Department of Astronomy, University of Geneva. [LinkedIn](https://www.linkedin.com/in/carlescantero) · [ORCID](https://orcid.org/0000-0003-2073-782X)

## License

MIT, see [LICENSE](LICENSE).
