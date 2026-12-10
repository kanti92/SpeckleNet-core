# SpeckleNet-core

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2-ee4c2c.svg)](https://pytorch.org/)
[![VIP](https://img.shields.io/badge/VIP-1.6-4b8bbe.svg)](https://github.com/vortex-exoplanet/VIP)
[![tests](https://github.com/kanti92/SpeckleNet-core/actions/workflows/tests.yml/badge.svg)](https://github.com/kanti92/SpeckleNet-core/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Self-supervised inpainting of the structured noise of telescope image sequences, so that what the network cannot predict is what was hidden in the noise. This is the reference implementation of the SpeckleNet method, the data pipeline, the masked networks, the training and test-time training loops, the inference and a minimal evaluation, written to run end to end on synthetic data. The research repository with the observing campaigns, the trained priors and the full evaluation will be released with the paper. The method was presented at [In the Spirit of Lyot 6](https://www.youtube.com/watch?v=DTm-stt0hEs) (Caltech, February 2026) and at [On the shoulders of giants](https://indico.ict.inaf.it/event/3326/contributions/25209/) (Turin, March 2026).

## Contents

The first part explains, from scratch, the problem that SpeckleNet addresses. Readers already familiar with high-contrast imaging can go straight to [What SpeckleNet proposes](#what-specklenet-proposes), and those who only want to run the code to [Usage](#usage).

**Background**
- [Direct imaging of exoplanets](#direct-imaging-of-exoplanets)
- [The contrast problem](#the-contrast-problem)
- [The data acquisition](#the-data-acquisition)
- [Speckle noise, the main issue](#speckle-noise-the-main-issue)
- [Observing strategies](#observing-strategies)
- [Image post-processing](#image-post-processing)
- [Planet self-subtraction](#planet-self-subtraction)

**SpeckleNet**
- [What SpeckleNet proposes](#what-specklenet-proposes)
  - [The task](#the-task)
  - [The idea](#the-idea)
- [The method, stage by stage](#the-method-stage-by-stage)
- [What it looks like](#what-it-looks-like)

**Code**
- [Usage](#usage)
- [Repository layout](#repository-layout)
- [Development](#development)

**About**
- [Related work](#related-work)
- [Author](#author)
- [License](#license)

## Direct imaging of exoplanets

Most of the exoplanets known today (planets orbiting stars other than the Sun) have never been seen. They were found indirectly, through the effect they have on their star, a small periodic dimming when the planet passes in front of it, or a slight wobble as the planet pulls on it. Direct imaging is the technique that takes an actual picture of the planet, separating its light from that of the star. It is one of the hardest tasks of modern astronomy, and one of the most rewarding, because an image gives access to the light of the object itself, and with it to its atmosphere and its orbit. Only a few tens of planets have been imaged so far, most of them young giants, still hot from their formation and far from their star. Figure 1 shows two of the best-known examples, the four giant planets of the star HR 8799 and the planet Beta Pictoris b.

<p align="center"><img src="docs/figures/hr8799_orbits.gif" width="380" alt="The four planets of HR 8799 orbiting their star"> <img src="docs/figures/betapic_orbit.gif" width="380" alt="Beta Pictoris b orbiting its star"></p>

***Figure 1.** Planets orbiting their stars, whose light is masked at the centre (yellow star). Left, the four planets of HR 8799, from images taken with the Keck telescope over seven years. Right, Beta Pictoris b on its nearly edge-on orbit, where a cross marks its estimated position while it is hidden behind the mask. Both are made from real images taken years apart, with the motion interpolated between them. The scale bar is in astronomical units (au), where 1 au is the distance between the Earth and the Sun. For comparison, Jupiter orbits the Sun at 5 au and Neptune at 30 au. [Animations](https://jasonwang.space/orbits.html) by Jason Wang (Caltech) and Christian Marois (NRC Herzberg), left, and by Jason Wang and Malachi Noel (Northwestern), right, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

## The contrast problem

The main difficulty of direct imaging is what astrophysicists call contrast. Imagine you are on a boat at night, approaching the shore, guided by a lighthouse. Right next to the lighthouse there is a firefly, shining with its own light. From the boat you see the lighthouse but not the firefly, because the light of the lighthouse overwhelms it, or in other words, the contrast between them is huge. The only way to see the firefly from your boat is to turn the lighthouse off. In this analogy the lighthouse represents the star, the firefly an exoplanet a million times fainter and very close to it, and the boat the Earth, from where we see both from very far away. Turning the lighthouse off, that is, dimming the star in a very precise way, is what lowers the contrast between the two objects and brings the planet into view.

## The data acquisition

Lowering the contrast is done in steps, each one removing part of the starlight (Figure 2). The first requirement is a very large telescope, with a mirror of 8 to 10 metres. The larger the mirror, the sharper the image, and the planet has to be separated from a star that lies a tiny fraction of a degree away from it on the sky. From the ground, however, a large mirror is not enough. The light of the star crosses the atmosphere before it reaches the telescope, and the turbulent air blurs it into a broad, boiling blob that buries everything close to the star (Figure 2, left). An extreme adaptive optics system undoes most of this. It measures the distortion more than a thousand times per second and compensates it with a deformable mirror, a thin mirror whose shape is adjusted by more than a thousand tiny actuators, so that the star is brought back to a sharp point surrounded by faint rings (Figure 2, centre). Once the starlight is concentrated in a point, it can be blocked. This is the job of the coronagraph, a small mask placed on the image of the star that removes most of its light and leaves the much fainter surroundings to be recorded (Figure 2, right). The field that combines these techniques is called high-contrast imaging (HCI).

![The image of a star without correction, with adaptive optics, and with a coronagraph](docs/figures/instrument_steps.png)

***Figure 2.** Simulated exposure of a star with an 8-metre telescope. **Left.** Exposure with no correction. The Earth's atmosphere smears the image of the star into a large blurred patch. **Centre.** The same exposure when the adaptive optics system is switched on. The star becomes the sharp point it should be, surrounded by rings that the telescope itself produces, and the dark zone around it is the area the system manages to clean. **Right.** The same exposure when a coronagraph is added to the optical path. Its mask (the grey disc) hides the star, and most of its light disappears from the whole image. This frame is typically named as **coronagraphic image**. The three panels share one colour scale, in which each step of the bar is ten times fainter than the one above it.*

## Speckle noise, the main issue

Even after all these steps, the image is not clean. In the right panel of Figure 2 the masked star is not surrounded by a dark, smooth background but by a faint, grainy glow. This glow is residual starlight that leaks around the coronagraph, for two reasons. The adaptive optics cannot correct the atmosphere perfectly, and the optics of the instrument have tiny imperfections of their own. The leaked light does not spread evenly. It breaks up into **speckles**, small blobs of light scattered all around the star, which are the main source of noise in coronagraphic images. **Speckles are what makes the problem hard**. A speckle can be a thousand to a million times brighter than a planet, and it looks exactly like one, a point of light of the same size and shape. In a single image there is no way to tell which blob is a speckle and which is a planet.

## Observing strategies

To separate the speckle noise from the signal of a planet, HCI relies on observing strategies, that is, on particular ways of recording the images during the acquisition ([The data acquisition](#the-data-acquisition)). Several exist, and SpeckleNet makes use of the two main ones, both illustrated in Figure 3.

- **Angular differential imaging (ADI)**, introduced by [Marois et al. (2006)](https://doi.org/10.1086/500401), works across time. Rather than one long coronagraphic frame, the instrument records a few tens to a few hundred short exposures of the same star in succession, over roughly an hour. During that hour the Earth keeps rotating, and as the telescope tracks the star, the field of view around it gradually rotates as seen by the telescope camera. Telescopes are normally built to cancel this rotation. In ADI the correction is deliberately switched off, so that the optics remain fixed with respect to the camera and the sky is left free to rotate. As a result, a speckle that originates in the optics holds its position on the detector along the whole sequence, whereas the image of a planet is carried slowly along an arc centred on the star, typically through a few tens of degrees (Figure 3, left).

- **Spectral differential imaging (SDI)**, which goes back to [Racine et al. (1999)](https://doi.org/10.1086/316367), works across wavelength. The instrument records every exposure at two or more wavelengths at the same instant. A speckle is a product of diffraction, and diffraction spreads light in proportion to its wavelength. From a shorter wavelength to a longer one the whole speckle pattern therefore keeps its shape but swells outwards from the star, like a photograph being enlarged, so that every speckle moves radially, along the straight line that joins it to the star. A planet is a real object in the sky, and its position does not depend on the wavelength at which it is observed (Figure 3, centre).

The two strategies, ADI and SDI, can be used together. Every exposure of the sequence is recorded at several wavelengths, so that the observation is not one stack of images but one stack per wavelength (Figure 3, right).

![Angular and spectral differential imaging](docs/figures/adi_sdi_principle.png)

***Figure 3.** Simulated observation illustrating the two strategies. Each sheet is one image, the grey disc is the mask of the coronagraph and the white circle marks the planet. **Left, ADI.** Four exposures of a sequence at one wavelength. The speckles stay in place and the planet advances along the dashed arc, an apparent motion caused by the rotation of the Earth. **Centre, SDI.** One exposure at four wavelengths. The speckles marked with blue squares move outwards along the dashed arrows and the planet stays in place. **Right, ADI and SDI together.** One stack in time for every wavelength, which makes the data a four-dimensional cube.*

One observation is therefore a short video at several wavelengths of a nearly static texture, in which a faint point of light follows a path known in advance, different from that of everything else. Each exposure is a square image a couple of hundred pixels wide, so the data form a tensor `(bands, frames, H, W)` accompanied by one angle per frame and one wavelength per band.

## Image post-processing

The observing strategies do not remove the speckles. They only make them behave differently from a planet across the images. The next step, and the last one, is the post-processing of the images, where algorithms exploit that difference, the **angular diversity** of ADI and the **spectral diversity** of SDI, to separate the planet from the noise. Most of these algorithms rely on what is known as speckle subtraction.

The algorithm first builds a model of the speckle noise (Figure 4b), and it builds it from the very cube in which it will later search for planets (Figure 4a). There are several ways of building this model. The simplest choice is the median of all the frames ([Marois et al. 2006](https://doi.org/10.1086/500401)), and more elaborate models have been developed since. LOCI ([Lafrenière et al. 2007](https://doi.org/10.1086/513180)) builds the model of each frame as a linear combination of the other frames, with coefficients optimised separately in small regions of the image. Principal component analysis, or PCA ([Soummer et al. 2012](https://doi.org/10.1088/2041-8205/755/2/L28), [Amara & Quanz 2012](https://doi.org/10.1111/j.1365-2966.2012.21918.x)), projects each frame onto the main components of the cube, either over the full frame or separately in concentric annuli around the star (annular PCA, [Gomez Gonzalez et al. 2017](https://doi.org/10.3847/1538-3881/aa73d7)). Annular PCA is currently the most widely used of them. More recently, 4S ([Bonse et al. 2025](https://doi.org/10.3847/1538-3881/adab79)) generalises PCA by replacing its projection with a linear model in which each pixel is a weighted sum of the other pixels of the frame, leaving out those right around it. In all cases, the model is then subtracted from each frame, which leaves a cube of residuals (Figure 4c). Each residual frame $\color{red}\underline{\textsf{\textbf{contains the planet}}}$ together with the part of the speckle noise that the model failed to reproduce, and in a single frame the planet is still lost in that noise. The residual frames are therefore aligned and combined. In ADI the planet lies at a different place in each of them, so every residual frame is rotated back by its known angle, which brings the planet to the same place in all of them (Figure 4d). Once aligned, the residual frames are averaged into one final processed frame, in which the planet adds up and what remains of the speckles, falling at different places, averages out (Figure 4e). The final processed frame is usually converted into a map of signal-to-noise ratio, or S/N map ([Mawet et al. 2014](https://doi.org/10.1088/0004-637X/792/2/97), Figure 4f).

![An ADI observation, from the cube as recorded to the final image and its S/N map](docs/figures/residual_combination.gif)

***Figure 4.** Post-processing of a simulated ADI sequence. **(a)** Raw cube, with the planet (white circle) moving and the speckles (blue squares) fixed. **(b)** Speckle model. **(c)** Residuals. **(d)** Residuals rotated back. **(e)** Final processed frame. **(f)** S/N map.*

## Planet self-subtraction

At this point you may wonder why the words *contains the planet* are highlighted in red above. The reason is that they are not entirely true.

All the algorithms above share one feature, the model of the speckle noise is fitted to the cube itself (Figure 4a). That cube, however, contains not only the speckles but also the planet. A model fitted to it therefore inevitably reproduces part of the planet as well, and when this model is subtracted from each frame, that part of the planet is subtracted together with the speckles. The residual frames contain only what is left of the planet, which appears fainter than it really is in the final processed frame, or disappears altogether. This effect is known as **planet self-subtraction** ([Pueyo 2016](https://doi.org/10.3847/0004-637X/824/2/117)).

The loss grows with the flexibility of the model, since the more faithfully a model reproduces the cube, the more of the planet it reproduces too. It is also largest close to the star, where the rotation of the sky moves the planet by only a few pixels from one frame to the next, so that the planet overlaps with itself across the cube and is easily absorbed into the model. There, more than 90 % of the light of a planet can be lost ([Gebhard et al. 2022](https://doi.org/10.1051/0004-6361/202142529), [Bonse et al. 2025](https://doi.org/10.3847/1538-3881/adab79)).

Planet self-subtraction is therefore not a flaw of one particular algorithm but a consequence of fitting the model to the very data in which the planet is searched for. Avoiding it calls for a model of the speckle noise that is not fitted to the cube under study, and this is the starting point of SpeckleNet.

## What SpeckleNet proposes

### The task

SpeckleNet addresses the first step, the model of the speckle noise in every frame, and leaves the rest of the procedure unchanged. Instead of building the model from the sequence under study, it trains a neural network on thousands of sequences of other stars. Such a network knows beforehand what speckle fields look like, and it does not need to fit the one that hides the planet.

### The idea

Treat it as **inpainting**. Hide part of a frame, annuli, arcs or patches, and ask a network to reconstruct the hidden pixels from the visible ones and from the other frames of the sequence. The training data are the raw sequences themselves, no labels exist and none are needed. A speckle field is structured, so it is predictable from its context and the network learns to reproduce it. A planet is one isolated blob unrelated to its surroundings, so the network cannot reproduce it and it is left behind in the residual, the frame minus the prediction. At inference, successive masks cover the whole frame, so that every pixel is predicted by a network that never saw it.

Two things make this harder than ordinary image inpainting. The planet is up to a million times fainter than the texture, so the reconstruction must be unbiased down to the level of the photon noise, which is why the loss is measured in units of that noise and why the prediction at each pixel is averaged over several masks. And the texture is not fixed, it evolves slowly from frame to frame, so the neighbouring frames carry information and the networks receive them, as extra channels or through attention over the sequence.

## The method, stage by stage

1. **Data.** Read the sequence, the parallactic angles and the off-axis image of the star (the point-spread function), reject bad frames and bad pixels, recentre, crop to the working field, normalise with a signed logarithm so that a dynamic range of six decades fits a network, compute per-frame context channels from the frames that rotated enough, split by sequence and write one HDF5 file. Also cut square patches for the patch-based models.
2. **Masking.** Sample what is hidden, annuli of a given width and fill fraction, arcs, wedges, square grids, or the centre disc of a patch, independently per band, shared, or complementary between bands. At inference, a stratified family of masks hides every pixel of the field at least once in K passes.
3. **Models.** All networks share one contract, they receive the frame with the hidden pixels replaced by a learned token plus a mask channel, and return the prediction. A residual U-Net with group normalisation, the same U-Net reading neighbouring frames through per-pixel attention, a symmetric variant that fills every frame of a group, a bidirectional ConvLSTM, a 3-D U-Net, a masked autoencoder (vision transformer) with optional cross-attention to reference frames, a VideoMAE with tube masking over a window of frames, a dilated ResNet, and the patch-based baselines, U-Net++, the ConStruct U-Net and a denoising variational autoencoder.
4. **Losses.** A Huber loss on the hidden pixels in units of the noise sigma of each band, plus the temporal-variance loss, the self-supervised signal of angular differential imaging turned into an objective, the derotated residual of a sequence must be constant in time at every sky pixel. A flux-preservation term on injected fake companions is available.
5. **Training.** One GPU, AdamW with warm-up and cosine schedule, gradient clipping, optional mixed precision, validation on fixed masks so the curve is comparable across epochs, checkpoints and resume. **Test-time training** adapts a trained prior to one sequence by fitting a small group of parameters (the normalisation layers, the last block, the decoder, or everything) on that sequence, with a held-out half of the frames to decide when to stop.
6. **Inference.** K masked passes per frame, the prediction at each pixel averaged over the passes in which it was hidden, an optional per-pixel ridge gain, denormalisation, derotation and median combination with [VIP](https://github.com/vortex-exoplanet/VIP), and the signal-to-noise map.
7. **Evaluation.** Fake companions injected with VIP at chosen separations and position angles, a contrast curve from the recovered flux and the noise of the clean image with the small-sample correction of Mawet et al. (2014), and the classical annular PCA as a paired baseline.

Every product is derotated with VIP about VIP's frame centre. The only other rotation in the package is the differentiable one inside the temporal loss, which is checked against VIP in the tests and is never used to measure anything.

## What it looks like

![Reduction of a synthetic cube](docs/figures/synthetic_reduction.png)

***Figure 5.** Synthetic data. One raw frame of a synthetic sequence, the prediction of the speckle field for that frame by a masked U-Net, the residual of that frame, the final image once the 60 residuals are derotated and combined, and its signal-to-noise map. The dashed circle marks a fake companion at 350 mas with a contrast of 10⁻⁵, a hundred times fainter than the speckles around it. It is not in the prediction because the network cannot reproduce it from its surroundings, and it was never in the training sequences. The generator stands for a good coronagraph with a speckle field that drifts over the sequence; the figure comes from the notebook below and nothing in this repository comes from telescope data.*

## Usage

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

## Related work

The temporal-variance objective follows the 4S method of Bonse et al. (2025). The patch-based U-Net baseline reproduces the architecture of ConStruct (Wolf et al. 2024). Principal component analysis in annuli, the reference reduction, is the implementation of VIP (Gomez Gonzalez et al. 2017, Christiaens et al. 2023).

## Author

Carles Cantero Mitjans, Department of Astronomy, University of Geneva. [LinkedIn](https://www.linkedin.com/in/carlescantero) · [ORCID](https://orcid.org/0000-0003-2073-782X)

## License

MIT, see [LICENSE](LICENSE).
