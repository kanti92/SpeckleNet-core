# SpeckleNet-core

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2-ee4c2c.svg)](https://pytorch.org/)
[![VIP](https://img.shields.io/badge/VIP-1.6-4b8bbe.svg)](https://github.com/vortex-exoplanet/VIP)
[![tests](https://github.com/kanti92/SpeckleNet-core/actions/workflows/tests.yml/badge.svg)](https://github.com/kanti92/SpeckleNet-core/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Self-supervised inpainting of the structured noise of telescope image sequences, so that what the network cannot predict is what was hidden in the noise. This is the reference implementation of the SpeckleNet method, the data pipeline, the masked networks, the training and test-time training loops, the inference and a minimal evaluation, written to run end to end on synthetic data. The research repository with the observing campaigns, the trained priors and the full evaluation will be released with the paper. The method was presented at [In the Spirit of Lyot 6](https://www.youtube.com/watch?v=DTm-stt0hEs) (Caltech, February 2026) and at [On the shoulders of giants](https://indico.ict.inaf.it/event/3326/contributions/25209/) (Turin, March 2026).

## The problem

### The data

A large telescope with adaptive optics takes a sequence of a few tens to a few hundred short exposures of a star, with a coronagraph that blocks most of its light. Each exposure is a square image of a couple of hundred pixels, often in two colour bands at once, so a sequence is a tensor `(bands, frames, H, W)`. What is left after the coronagraph is not smooth. It is a field of **speckles**, bright blobs the size of the diffraction pattern, caused by small optical aberrations. They are a thousand to a million times brighter than a planet would be, and they look exactly like a planet, a point source of the right width.

The one thing that tells them apart is how they move. The telescope keeps the pupil fixed while the sky rotates over the sequence (angular differential imaging), so a speckle, which belongs to the optics, stays where it is on the detector from frame to frame, while a planet, which belongs to the sky, slowly moves along an arc. The data are therefore a video of a quasi-static texture with a faint moving point source somewhere in it.

### The task

Estimate the texture in every frame and subtract it. Whatever remains, once the frames are derotated to put the sky back in place and combined, is the planet. The classical methods build the texture from the sequence itself by linear algebra, a median over time or a low-rank projection (principal component analysis), and lose part of the planet in the process because it is in the data they fit. A learned model trained on thousands of sequences of other stars knows what speckle fields look like and does not need to fit this one.

### The idea

Treat it as **inpainting**. Hide part of a frame, annuli, arcs or patches, and ask a network to reconstruct the hidden pixels from the visible ones and from the other frames of the sequence. Train it on the raw sequences themselves, there are no labels and none are needed. A speckle field is structured, so it is predictable from its context, and the network learns to reproduce it. A planet is one isolated blob the size of the diffraction pattern, unrelated to its surroundings, so the network cannot reproduce it from the context and leaves it in the residual. Covering the whole frame with successive masks at inference gives a prediction of the texture at every pixel that the network never saw, and the residual is the frame minus that prediction.

Two things make this harder than ordinary image inpainting. The signal is up to a million times fainter than the texture, so the reconstruction must be unbiased to the level of the photon noise, which is why the loss is measured in units of the noise and why the prediction at each pixel is averaged over several masks. And the texture is not fixed, it evolves slowly from frame to frame, so the frames around the one being reconstructed carry information and the networks are given them, as reference channels or through attention over the sequence.

## The method, stage by stage

1. **Data.** Read the sequence, the parallactic angles and the off-axis image of the star (the point-spread function), reject bad frames and bad pixels, recentre, crop to the working field, normalise with a signed logarithm so that a dynamic range of six decades fits a network, compute per-frame context channels from the frames that rotated enough, split by sequence and write one HDF5 file. Also cut square patches for the patch-based models.
2. **Masking.** Sample what is hidden, annuli of a given width and fill fraction, arcs, wedges, square grids, or the centre disc of a patch, independently per band, shared, or complementary between bands. At inference, a stratified family of masks hides every pixel of the field at least once in K passes.
3. **Models.** All networks share one contract, they receive the frame with the hidden pixels replaced by a learned token plus a mask channel, and return the prediction. A residual U-Net with group normalisation, the same U-Net reading neighbouring frames through per-pixel attention, a symmetric variant that fills every frame of a group, a bidirectional ConvLSTM, a 3-D U-Net, a masked autoencoder (vision transformer) with optional cross-attention to reference frames, a VideoMAE with tube masking over a window of frames, a dilated ResNet, and the patch-based baselines, U-Net++, the ConStruct U-Net and a denoising variational autoencoder.
4. **Losses.** A Huber loss on the hidden pixels in units of the noise sigma of each band, plus the temporal-variance loss, the self-supervised signal of angular differential imaging turned into an objective, the derotated residual of a sequence must be constant in time at every sky pixel. A flux-preservation term on injected fake companions is available.
5. **Training.** One GPU, AdamW with warm-up and cosine schedule, gradient clipping, optional mixed precision, validation on fixed masks so the curve is comparable across epochs, checkpoints and resume. **Test-time training** adapts a trained prior to one sequence by fitting a small group of parameters (the normalisation layers, the last block, the decoder, or everything) on that sequence, with a held-out half of the frames to decide when to stop.
6. **Inference.** K masked passes per frame, the prediction at each pixel averaged over the passes in which it was hidden, an optional per-pixel ridge gain, denormalisation, derotation and median combination with [VIP](https://github.com/vortex-exoplanet/VIP), and the signal-to-noise map.
7. **Evaluation.** Fake companions injected with VIP at chosen separations and position angles, a contrast curve from the recovered flux and the noise of the clean image with the small-sample correction of Mawet et al. (2014), and the classical annular PCA as a paired baseline.

Every product is derotated with VIP about VIP's frame centre. The only other rotation in the package is the differentiable one inside the temporal loss, which is checked against VIP in the tests and is never used to measure anything.

<!-- FIGURE -->

<!-- USAGE -->

## Repository layout

<!-- LAYOUT -->

## Development

```bash
pip install -e .[dev]
ruff check .      # linter (syntax errors, undefined names, unused imports)
pytest -q         # test suite on synthetic cubes, CPU only, about two minutes
```

The same two commands run in GitHub Actions ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) on Python 3.10 and 3.12 for every push to `main` and every pull request. The design of the package and the contract between its stages are in [`docs/architecture.md`](docs/architecture.md).

## Related work

The temporal-variance objective follows the 4S method of Bonse et al. (2025). The patch-based U-Net baseline reproduces the architecture of ConStruct (Wolf et al. 2024). Principal component analysis in annuli, the reference reduction, is the implementation of VIP (Gomez Gonzalez et al. 2017, Christiaens et al. 2023).

## Author

Carles Cantero Mitjans, Department of Astronomy, University of Geneva. [LinkedIn](https://www.linkedin.com/in/carlescantero) · [ORCID](https://orcid.org/0000-0003-2073-782X)

## License

MIT, see [LICENSE](LICENSE).
