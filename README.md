# SpeckleNet-core

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2-ee4c2c.svg)](https://pytorch.org/)
[![VIP](https://img.shields.io/badge/VIP-1.6-4b8bbe.svg)](https://github.com/vortex-exoplanet/VIP)
[![tests](https://github.com/kanti92/SpeckleNet-core/actions/workflows/tests.yml/badge.svg)](https://github.com/kanti92/SpeckleNet-core/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

SpeckleNet is a PyTorch pipeline for anomaly detection in image sequences by self-supervised inpainting, applied to the direct imaging of exoplanets. U-Net, vision-transformer and diffusion models learn to reconstruct the stellar speckle noise of telescope observations from masked inputs, and planets, up to a million times fainter than this noise, appear in the reconstruction error. The idea of SpeckleNet was presented at the [In the Spirit of Lyot 6 conference](https://www.youtube.com/watch?v=DTm-stt0hEs) (Caltech, USA, February 2026) and at the [On the shoulders of giants conference](https://indico.ict.inaf.it/event/3326/contributions/25209/) (Turin, Italy, March 2026).

The [Summary](#summary) explains the problem and the method with animations, the [Deep learning overview](#deep-learning-overview) lists the data pipeline, models, training and evaluation, and the [Quickstart](#quickstart) runs the whole chain on synthetic data in a few minutes. [docs/background.md](docs/background.md) gives a more detailed explanation of exoplanet direct imaging.

## Summary

- **THE TASK.** To directly image exoplanets, a large ground-based telescope is equipped with a coronagraph instrument to take a series of exposures of a star over one night. The result is a sequence of images (3D, or 4D when several wavelengths are recorded). However, even after cleaning and preprocessing, these images are dominated by speckle noise, a pattern of starlight scattered by atmospheric and instrumental aberrations that can be many orders of magnitude brighter than the planets, preventing their detection (Fig. 1). To see the planets, speckle noise needs to be modelled and subtracted from each frame.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/telescope_observation_dark.gif">
  <img alt="A large telescope points at a star, its light goes through a coronagraph to a camera and a simulated image sequence comes out, frame after frame, with the star at the centre, the speckle noise, starlight scattered by the optics with the same size and shape as a planet, and a faint planet hidden in the noise" src="docs/figures/telescope_observation.gif">
</picture>

<p align="center"><sub><b>Figure 1</b> &nbsp;·&nbsp; <i>A telescope pointed at a star and the image sequence taken through its coronagraph, with the speckle noise and a planet</i></sub></p>

- **WHY THE BASELINE FAILS.** For more than a decade, the modelling and subtraction of speckle noise has been done with linear methods, of which principal component analysis (PCA) remains the standard. PCA learns the speckle noise from the image sequence itself, with no other data, and keeps its principal components as a low-rank model of the noise, which is then subtracted from each frame. Although effective, this strategy has a drawback. Because the image sequence also contains the planet, PCA absorbs part of its light when modelling the noise, so subtracting the model removes part of the planet as well, directly reducing our ability to image fainter planets.

- **LEARNING A NOISE PRIOR.** To avoid planet subtraction, SpeckleNet does not learn the speckle noise from the image sequence itself. Instead, it trains a deep-learning model to learn the distribution of the speckle noise, a prior over what the noise looks like, from thousands of other observations (Fig. 2a). During training, the models receive the images of these observations, all checked to contain no known planet or disk, and learn from them the spatial, temporal and spectral correlations of the speckle noise (Fig. 2b). Given a new frame, the model then predicts what its noise alone should look like, and subtracting this prediction from the frame leaves the planet. Preserving more of the planet's signal in this way could reach deeper detection limits and lead to new discoveries.


<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/training_data_dark.png">
  <img alt="The archive holds several thousand such observations from one telescope, split into training, validation and test, and each of the more than 500 000 training samples is one frame with the median and spread of the other frames of its observation" src="docs/figures/training_data.png">
</picture>

<p align="center"><sub><b>Figure 2</b> &nbsp;·&nbsp; <i>From telescope observations to training samples</i></sub></p>

- **SELF-SUPERVISED INPAINTING.** How the models learn the noise matters. The simplest option, training them to reproduce their input images, does not work, since a model can then learn to copy its input to its output. It reproduces the training images perfectly without learning anything about the noise, and on a new frame it would copy the planet too, removing it again when its prediction is subtracted. SpeckleNet avoids this shortcut by never showing the model the pixels it has to predict. At every training step, a random generator hides parts of each image with masks of a new shape, size and position, and the model learns to predict the hidden pixels from what remains visible, the rest of the image and the other images of the sequence. Speckle noise is correlated, so it can be predicted from this context, but a planet is a small isolated signal that cannot be, so the model learns to predict the noise and not the planet. No labels are needed, since the hidden pixels themselves are the targets, which makes the training self-supervised. SpeckleNet implements, trains and evaluates three families of these inpainting models, namely convolutional encoder–decoders such as the U-Net, masked autoencoders based on vision transformers, and diffusion models (Fig. 3).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/inpainting_models_dark.gif">
  <img alt="One masked training sample filled in three ways and compared with the truth, by a U-Net from the encoder to the latent space and the decoder, by a masked autoencoder whose transformer encoder sees only the visible patches and whose decoder predicts the hidden ones, and by diffusion, in which noise is added to the hidden pixels step by step, a U-Net learns to recover the clean frame from it, and at inference it removes the noise step by step" src="docs/figures/inpainting_models.gif">
</picture>

<p align="center"><sub><b>Figure 3</b> &nbsp;·&nbsp; <i>Three approaches to inpainting a training sample, with a new random mask at every training step</i></sub></p>

- **INFERENCE.** At inference, a new sequence is processed in the same way. Masks hide parts of each frame and the SpeckleNet model predicts the hidden pixels from the visible ones, until every pixel has been predicted several times without being seen (Fig. 4a, b). The result is a prediction of the speckle noise alone, and subtracting it from the frame leaves a residual (Fig. 4c). As in training, the planet cannot be predicted from its context, so it is absent from the prediction and stands out as an anomaly in the residual. Fig. 4 is a small demonstration. A fake planet 10⁻⁴ times as bright as the star was injected into a new sequence, and a SpeckleNet U-Net trained on only four sequences on a laptop and adapted to the new sequence by test-time training recovers it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/inference_passes_dark.gif">
  <img alt="A new sequence inpainted pass by pass, the input with its masks, the reconstruction of the speckle noise, and the reconstruction error in which a fake planet remains" src="docs/figures/inference_passes.gif">
</picture>

<p align="center"><sub><b>Figure 4</b> &nbsp;·&nbsp; <i>Inference on a new sequence, the planet remains in the reconstruction error</i></sub></p>


- **RESULTS.** In a first evaluation on 30 observations held out from training, taken with the SPHERE instrument on ESO's Very Large Telescope (Paranal, Chile), SpeckleNet models reach deeper detection limits than annular PCA. The quantitative results will be released with the coming paper.

## Deep learning overview

- **Problem.** Self-supervised masked modelling of structured noise in multi-channel image sequences. The model must predict the hidden speckle field from its spatial, temporal and spectral context without ever learning to reproduce the planet, an anomaly up to a million times fainter than the background, which is then detected in the reconstruction error. No labels are needed, and the target must never leak into the input.
- **Data.** A dataset builder from raw image sequences to HDF5, with a signed-log normalisation for six decades of dynamic range, context channels computed from the rest of each sequence, a split by sequence so that no sequence is shared between training, validation and test, and a random mask generator (free-form shapes, annuli, arcs, patches) with stratified masks at inference that cover every pixel.
- **Models.** Fourteen architectures in PyTorch behind one interface. Convolutional encoder–decoders (residual U-Nets, with temporal attention or a ConvLSTM, a 3-D U-Net, a dilated ResNet, U-Net++ and ConStruct), vision transformers (masked autoencoders, with cross-attention to reference frames, and VideoMAE), two diffusion models and a variational autoencoder. The two diffusion models use diffusion for inpainting in opposite ways. The region-aware diffusion U-Net is conditional, trained to fill masks with noise added only to the hidden pixels. The video diffusion model is an unconditional prior of whole sequences of frames, which fills a mask at inference by sampling under the constraint of the visible pixels and can also generate new sequences.
- **Training.** A masked reconstruction loss in units of the robust noise level of each band (1.4826 × MAD), with a physics-informed temporal-consistency term, AdamW with warm-up and cosine schedule, mixed precision, gradient clipping, checkpoints and resume. Test-time training adapts the trained model to each new sequence, to handle the shift between observations, with early stopping on held-out frames.
- **Evaluation.** On real observations, at two levels. Synthetic anomalies (fake planets) injected at controlled separations and brightness give detection limits, 5σ contrast curves with the small-sample statistics of Mawet et al. (2014), compared sequence by sequence with the classical baselines (annular and full-frame PCA, median ADI). Held-out sequences with known exoplanets and circumstellar disks then test the detection of real signals, through the final images and signal-to-noise maps.
- **Engineering.** A modular package with a command-line interface, JSON configs, an end-to-end notebook, reproducible runs (every random draw comes from an explicit generator), and a pytest suite run by GitHub Actions on every push.

## Quickstart

Install the package and run the whole chain on synthetic data in a few minutes on a CPU, without any telescope data. The generator flags set the star's brightness, the strength of the speckles relative to it and the structured drift of the speckle field over the sequence.

```bash
pip install -e .[dev]
for s in 0 1 2 3 4; do                                         # five training sequences, one kept for validation
  specklenet synthetic --out datasets/cubes/train0$s.npz --seed $s --star-counts 1e8 --speckle-level 0.03 --modulation 0.3
done
specklenet synthetic --out datasets/cubes/clean.npz   --seed 100 --star-counts 1e8 --speckle-level 0.03 --modulation 0.3
specklenet synthetic --out datasets/cubes/planet.npz  --seed 101 --star-counts 1e8 --speckle-level 0.03 --modulation 0.3 --companion 350,60,1e-5
specklenet build    --config configs/build.json                  # the train*.npz cubes, cleaned, normalised, HDF5
specklenet train    --config configs/train.json                  # masked U-Net + temporal-variance loss
specklenet predict  --config configs/predict.json --cube datasets/cubes/planet.npz   # residual, final image, S/N map
specklenet evaluate --config configs/eval.json    --cube datasets/cubes/clean.npz    # contrast curve vs annular PCA
specklenet ttt      --config configs/train.json   --cube datasets/cubes/planet.npz   # adapt the prior to one cube
```

The notebook [`notebooks/01_end_to_end_synthetic.ipynb`](notebooks/01_end_to_end_synthetic.ipynb) runs these steps from Python, with the figures, and ends with the contrast curve and the test-time adaptation. It is executed and committed with its outputs, so it can be read without running it. The configuration options, real data and the use of the stages as a library are described in [docs/usage.md](docs/usage.md).

## Repository layout

```
specklenet_core/
    types.py          ADICube, the one object every stage passes around
    synthetic.py      synthetic sequences with speckles, halo, noise, rotation and fake companions
    data/             io (FITS, npz), clean, normalize, context, split, patches, build (HDF5), loader
    masking/          mask shapes, band modes, stratified coverage, token masks
    models/           base contract, blocks, unet, temporal (attention, ConvLSTM, 3-D), mae, videomae,
                      diffusion (region-aware), video_diffusion (prior + constrained sampling), resnet,
                      unetpp, construct, vae, registry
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
docs/                 background, usage, architecture (conventions and the contract between the stages),
                      the README figures and the scripts that draw them
tests/                pytest suite, CPU only, on synthetic cubes
```

The dependency between stages goes one way, each stage imports only from the stages above it, and `pipeline.py` is the only place where they meet. Arrays are `(bands, frames, H, W)` everywhere, the network sees normalised units and every measurement is made in raw units, the frame centre and every derotation are VIP's, and every random choice takes an explicit generator.

## Development

```bash
pip install -e .[dev]
ruff check .      # linter (syntax errors, undefined names, unused imports)
pytest -q         # 265 tests on synthetic cubes, CPU only, about one minute
```

The same two commands run in GitHub Actions ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) on Python 3.10 and 3.12 for every push to `main` and every pull request. The design of the package and the contract between its stages are in [`docs/architecture.md`](docs/architecture.md).

## Scope

This repository contains the code of SpeckleNet, the whole pipeline from the raw observations to the contrast curves, and runs end to end on synthetic data generated by the package itself. It does not contain the scientific results, which are not published yet, nor the observations, the trained models or the metrics obtained on real data. These will be released together with the paper.

## Related work

The temporal-variance objective follows the 4S method of Bonse et al. (2025). The patch-based U-Net baseline reproduces the architecture of ConStruct (Wolf et al. 2024). The diffusion model adapts the region-aware diffusion of [Kim, Suh & Lee (2024)](https://arxiv.org/abs/2412.09191), in which noise is added only to the region to fill, to speckle fields. The video diffusion model and its Predict-Project-Renoise sampler are the work of Omer Rochman ([Rochman et al. 2026](https://arxiv.org/abs/2601.21033)), reimplemented here together with the preconditioning of Karras et al. (2022). Principal component analysis in annuli, the reference reduction, is the implementation of VIP (Gomez Gonzalez et al. 2017, Christiaens et al. 2023).

## Author

Carles Cantero Mitjans, Department of Astronomy, University of Geneva. [LinkedIn](https://www.linkedin.com/in/carlescantero) · [ORCID](https://orcid.org/0000-0003-2073-782X)

## License

MIT, see [LICENSE](LICENSE).
