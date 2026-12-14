"""The three animations of the README, one per ``--part``, each written to ``docs/figures/<part>.gif`` (or
``<part>_dark.gif`` with ``--theme dark``) unless ``--out`` is given (``dataset.png`` for Figure 1, a still image).

``dataset`` (Figure 1, a still PNG; a ``.gif`` ``--out`` gives the animated version). From telescope observations
to training samples: one observation as a cube, the archive of
sequences split into training, validation and test, and the seven channels of one training sample (the two frames,
their median and spread over the sequence, and the share of frames used). Needs ``--train-data`` and, for the archive
icons, ``--gallery`` (a folder of sequences, cached with ``--gallery-cache``).

``models`` (Figure 2). The three approaches to inpainting on one training sample, side by side and at the same time,
each with a new random mask at every training step: a U-Net trained with free-form random masks (``--unet-run``),
its activations from the encoder to the decoder; a masked autoencoder (``--mae-run``), its patches, tokens and
predicted patches; and the region-aware diffusion U-Net (``--diffusion-run``), its forward noising of the hidden
pixels, its training step and its reverse process, all drawn from the trained models.

``inference`` (Figure 3). A new sequence inpainted pass by pass in one channel, the reconstruction and the
reconstruction error, in which a fake planet remains. The sequence is a SPHERE-IRDIS observation in the H2 and H3
bands from the ESO archive, reduced by the SPHERE Data Center, cropped to 128 px and cleaned with ``Cleaner``, with a
fake planet of contrast 1e-4 at 430 mas injected by ``evaluation.inject``. The network (``--run``) is the U-Net
trained with free-form random masks on four other SPHERE sequences that are not distributed with this repository,
adapted to the new sequence with ``--ttt`` (``training.adapt``, stopped by the loss on the held-out half of the
frames) and, with ``--random-masks``, using free-form masks for both the adaptation and the passes. Of a few masks
drawn at every pass, the one that hides the most pixels not predicted yet is kept, and the prediction of a pixel is
the mean over the passes in which it was hidden. ``--cache`` keeps the adapted network and the sequence.

``training`` shows the outputs of snapshots of a training run (``--train-run``, weights copied to ``snap_EEE.pt`` at
chosen epochs), and ``model`` the earlier figure that combined training and inference; neither is in the README.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python docs/make_inpainting_animation.py --part models --cube SPHERE_FOLDER \\
        --run RUN_DIR --ttt --cache adapted.npz --train-run SNAPSHOT_RUN_DIR --train-data DATASET_H5 \\
        --unet-run UNET_RUN --mae-run MAE_RUN --diffusion-run DIFFUSION_RUN --device mps [--theme dark]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from specklenet_core import pipeline  # noqa: E402
from specklenet_core.data.build import load_cube, read_meta  # noqa: E402
from specklenet_core.data.clean import Cleaner  # noqa: E402
from specklenet_core.data.io import read_npz, write_npz  # noqa: E402
from specklenet_core.evaluation import inject  # noqa: E402
from specklenet_core.inference.reduce import _context_channels  # noqa: E402
from specklenet_core.masking import MaskSampler  # noqa: E402
from specklenet_core.masking.coverage import pixel_to_token_mask  # noqa: E402
from specklenet_core.training import adapt  # noqa: E402
from specklenet_core.training.trainer import sampler_kwargs  # noqa: E402

DOCS = Path(__file__).resolve().parent
FIGURES = DOCS / "figures"  # default output folder
# separation (mas), position angle (deg), contrast
PLANETS = [(430, 120, 1e-4)]
BANDS, WAVELENGTHS = ("H2", "H3"), (1.59, 1.67)  # micron
FIG_W, FIG_H, DPI = 12.0, 14.9, 80  # inches
CROP = {"dataset": (14.5, 10.95), "training": (11.08, 7.27), "models": (11.08, 2.2), "model": (11.62, 0.0),
        "inference": (7.33, 3.38)}  # the rows of the figure kept by each part, in inches
FOV, SEED, FRAME = 128, 0, 0
RANDOM_MASKS = False  # set by --random-masks
N_PASSES, CANDIDATES, SLOW = 24, 6, 3  # passes, draws per pass, passes shown in two steps (mask, then prediction)
EDGE, RING, STAR = "#7fe3ff", "#7fe3ff", "#ffd84a"
THEMES = {  # light for the light theme of GitHub, dark for its dark theme (background #0d1117)
    "light": dict(bg="#ffffff", card="#f6f8fa", border="#d0d7de", text="#1f2328", text2="#333333", sub="#59636e",
                  sign="#444444", inactive="#a8b0b8", accent="#3b4b63", accent_text="#3b4b63", orange="#e8743b",
                  train="#8d96a3", empty="#e6e9ee", hidden="#8d96a3", planet="#0b7fa6", test="#1a7f37", fade=0.62),
    "dark": dict(bg="#0d1117", card="#161b22", border="#30363d", text="#e6edf3", text2="#c9d1d9", sub="#8b949e",
                 sign="#8b949e", inactive="#484f58", accent="#1f6feb", accent_text="#58a6ff", orange="#f0883e",
                 train="#8b949e", empty="#1f252d", hidden="#6e7681", planet="#7fe3ff", test="#3fb950", fade=0.7),
}
P = dict(THEMES["light"])
SLOW_MS, FAST_MS, END_MS, HOLD_MS = 1500, 350, 1500, 8000
TRAIN_START_MS, TRAIN_MS, TRAIN_HOLD_MS = 2500, 1100, 4500
# the first section, picture by picture: (labels on the sequence shown up to, icons shown, split shown, ms)
# (the labels stay once shown, and the animation plays once and stops on its last picture, where everything is visible)
DATA_PLAN = [(0, 0, False, 2500), (0, 0, False, 1500), (1, 0, False, 2300), (1, 0, False, 2300), (2, 0, False, 2300),
             (2, 0, False, 2300), (3, 0, False, 2600), (3, 0, False, 2600), (3, 6, False, 900), (3, 12, False, 900),
             (3, 18, False, 1200), (3, 18, True, 3500), (3, 18, True, 5000)]
ARCHIVE_SIZE, N_SAMPLES = "we use several thousand observations from one telescope", "more than 500 000 samples"
# sizes of the real data, shown in the labels: the archive frames are 301 x 301 px, the band-H training
# samples are cropped to 192 x 192 px (the pictures here are computed on a 128 px crop to stay fast)
OBS_PX, INPUT_PX = 301, 192
# the models part: the stages of the U-Net shown one by one, then the steps of the diffusion strip
N_UNET, N_MAE, UNET_MS, DIFF_MS = 12, 8, 650, 1100
DIFF_T = (0.0, 0.25, 0.5, 0.75, 1.0)  # noise level of the chain, clean to pure noise (1 = pure noise)
N_DIFF = 2 * (len(DIFF_T) - 1) + 1  # pictures of the diffusion row: add noise, one training step, remove noise
T_TRAIN = 2  # the step of the chain used for the training step
N_STEPS = 4  # training steps shown per model, each with a new random mask
D_TRAIN_LV = (0.5, 0.25, 0.75, 0.6)  # noise level of each diffusion training step shown
STEP_MS = 900
VAL_FRAC, N_ICONS = 0.1, 18  # the share of sequences kept for validation; icons drawn in the first section
MODES = {"shared": "same mask in both channels", "independent": "a different mask in each channel",
         "complementary": "complementary masks"}


def contrast_text(c):
    """``1e-4`` as ``10⁻⁴`` and ``3e-4`` as ``3 × 10⁻⁴``."""
    exp = int(np.floor(np.log10(c)))
    mant = c / 10.0 ** exp
    power = "10" + str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return power if abs(mant - 1) < 1e-6 else f"{mant:g} × {power}"


def random_mask(rng, valid, lo=0.3, hi=0.6):
    """A free-form random mask ``(H, W)`` inside the working field ``valid``: random blobs, brush strokes, arcs and
    rotated rectangles added until a random fraction of the field, between ``lo`` and ``hi``, is hidden."""
    from scipy.ndimage import binary_dilation, gaussian_filter

    H, W = valid.shape
    yy, xx = np.indices((H, W))
    cy, cx = (H - 1) / 2, (W - 1) / 2
    r, th = np.hypot(yy - cy, xx - cx), np.arctan2(yy - cy, xx - cx)
    rr = r[valid]
    m, target = np.zeros((H, W), bool), rng.uniform(lo, hi)
    while m[valid].mean() < target:
        kind = rng.integers(4)
        px, py = rng.uniform(rr.min(), rr.max()) * np.array([np.cos(a := rng.uniform(0, 2 * np.pi)), np.sin(a)])
        if kind == 0:  # a blob: smoothed noise thresholded around a random point
            rad = rng.uniform(6, 20)
            f = gaussian_filter(rng.standard_normal((H, W)), rng.uniform(2, 5))
            m |= (np.hypot(yy - cy - py, xx - cx - px) < rad * (1 + 2.5 * f / f.std() * 0.15))
        elif kind == 1:  # a brush stroke: a random walk drawn with a random width
            line = np.zeros((H, W), bool)
            y_, x_ = cy + py, cx + px
            for _ in range(rng.integers(20, 60)):
                ang = rng.uniform(0, 2 * np.pi)
                for _ in range(3):
                    y_, x_ = np.clip(y_ + np.sin(ang), 0, H - 1), np.clip(x_ + np.cos(ang), 0, W - 1)
                    line[int(y_), int(x_)] = True
            m |= binary_dilation(line, iterations=int(rng.integers(1, 5)))
        elif kind == 2:  # an arc of an annulus
            r0, w = rng.uniform(rr.min(), rr.max()), rng.uniform(4, 12)
            t0, span = rng.uniform(-np.pi, np.pi), rng.uniform(0.5, 4.5)
            m |= (np.abs(r - r0) < w / 2) & (np.mod(th - t0, 2 * np.pi) < span)
        else:  # a rotated rectangle
            ang, a_, b_ = rng.uniform(0, np.pi), rng.uniform(4, 22), rng.uniform(3, 10)
            u = (xx - cx - px) * np.cos(ang) + (yy - cy - py) * np.sin(ang)
            v = -(xx - cx - px) * np.sin(ang) + (yy - cy - py) * np.cos(ang)
            m |= (np.abs(u) < a_) & (np.abs(v) < b_)
        m &= valid
    return m


def use_random_masks():
    """Every MaskSampler draws free-form random masks (``random_mask``), the same in both bands, as the U-Net
    trained with them saw; used for the test-time training and the passes of the inference part."""

    def sample(self, batch, n_bands, generator=None):
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator))
        rng, valid = np.random.default_rng(seed), self.valid.numpy()
        m = np.stack([random_mask(rng, valid) for _ in range(int(batch))])
        return torch.as_tensor(m)[:, None].expand(-1, int(n_bands), -1, -1).clone()

    MaskSampler.sample = sample


def draw_mask(mode, sampler, g):
    """One mask ``(channels, H, W)`` with the geometry of the run's sampler and the band relation ``mode``."""
    kw = sampler_kwargs(sampler)
    kw.update(band_mode=mode, band_probs=None)
    return MaskSampler(**kw).sample(1, 2, g)[0].numpy()


def prepare(cube_path, run_dir, ttt, device, cache):
    """The cleaned sequence with the planets and the network (adapted when asked), read from ``cache`` if there."""
    model, sampler, normalizer, run_cfg = pipeline.load_run(run_dir, "cpu")
    cache = Path(cache) if cache else None
    if cache is not None and cache.with_suffix(".pt").exists():
        adi = read_npz(cache.with_suffix(".cube.npz"))
        model.load_state_dict(torch.load(cache.with_suffix(".pt"), map_location="cpu", weights_only=True))
        return adi, model, sampler, normalizer, run_cfg
    adi = Cleaner(fov_size=FOV, bad_frames=True, bad_pixels=True).run(load_cube(cube_path))
    for sep, pa, c in PLANETS:
        adi = inject(adi, sep, pa, c)
    if ttt:
        model, _ = adapt(model.to(device or "cpu"), normalizer.transform(adi), sampler, params="all", steps=1200,
                         lr=1e-4, holdout="half", stop="holdout", eval_every=20, sigma=run_cfg.get("sigma"),
                         fwhm_px=run_cfg.get("fwhm_px"), generator=torch.Generator().manual_seed(SEED), device=device)
    if cache is not None:
        write_npz(adi, cache.with_suffix(".cube.npz"))
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, cache.with_suffix(".pt"))
    return adi, model.to("cpu"), sampler, normalizer, run_cfg


def inpaint(model, adi, normalizer, sampler, run_cfg):
    """The masks of frame ``FRAME``, their names and the prediction of the network for each, in normalised units."""
    norm = normalizer.transform(adi)
    x = np.concatenate([norm.cube, _context_channels(norm, pipeline._run_context(run_cfg))], axis=0)
    valid = sampler.valid.numpy()
    g = torch.Generator().manual_seed(SEED)
    modes = list(MODES)
    masks, names, covered = [], [], np.zeros((2,) + valid.shape, bool)
    while len(masks) < N_PASSES or not covered[:, valid].all():
        mode = modes[len(masks) % len(modes)]
        draws = [draw_mask(mode, sampler, g) & valid for _ in range(CANDIDATES)]
        m = max(draws, key=lambda c: (c & ~covered).sum())
        if len(masks) >= N_PASSES and not (m & ~covered).any():
            continue
        masks.append(m), names.append("random mask" if RANDOM_MASKS else f"annuli, {MODES[mode]}")
        covered |= m
        if len(masks) > 400:
            raise RuntimeError("the coverage could not be completed")
    model.eval()
    xb = torch.as_tensor(x[:, FRAME][None], dtype=torch.float32)
    with torch.no_grad():
        preds = [model.predict_batch(xb, torch.as_tensor(m)[None])[0].float().numpy() for m in masks]
    ctx = x[norm.cube.shape[0]:, FRAME]
    return norm.cube[:, FRAME], ctx, np.stack(masks), names, np.stack(preds), valid.astype(bool)


def dataset_views(train_data, normalizer):
    """The training sequences: name of the split, the cleaned and normalised cube and its path, from the dataset file."""
    meta = read_meta(Path(train_data))
    split, names = meta["split"], meta["cube_names"]
    run_cubes = {Path(c).name: c for c in json.loads((Path(train_data).parent / "config.json").read_text())["data"]
                 ["cubes"]}
    out = []
    for i in sorted(names, key=int):
        adi = Cleaner(fov_size=FOV, bad_frames=True, bad_pixels=True).run(load_cube(run_cubes[names[i]]))
        out.append((split[names[i]], normalizer.transform(adi).cube, run_cubes[names[i]]))
    order = {"train": 0, "valid": 1}
    return sorted(out, key=lambda o: order.get(o[0], 2))


def gallery_views(folder, n, normalizer, cache=None):
    """Three frames of the first channel of ``n`` sequences spread over ``folder``, for the icons of the dataset."""
    cache = Path(cache) if cache else None
    if cache is not None and cache.exists():
        return list(np.load(cache)["icons"])
    paths = sorted(q for q in Path(folder).iterdir() if q.is_dir())
    icons = []
    for q in [paths[i] for i in np.linspace(0, len(paths) - 1, 3 * n).round().astype(int)]:
        if len(icons) == n:
            break
        try:
            adi = Cleaner(fov_size=FOV, bad_frames=False, bad_pixels=False).run(load_cube(q))
        except Exception:  # an incomplete folder
            continue
        cube = normalizer.transform(adi).cube[0]
        three = cube[np.linspace(0, cube.shape[0] - 1, 3).round().astype(int)]
        spread = np.percentile(three.reshape(3, -1), 99, axis=1)
        if np.ptp(spread) > 0.25 * np.abs(spread).max():  # a frame unlike the others, odd as an icon
            continue
        icons.append(three)
    if cache is not None:
        np.savez_compressed(cache, icons=np.stack(icons))
    return icons


def training_views(train_run, train_cube, sampler, normalizer, run_cfg):
    """A frame of a training sequence, the whole input of that sample and its index, one mask, the prediction of
    every snapshot of the training, the history and the whole normalised sequence."""
    snaps = sorted(Path(train_run).glob("snap_*.pt"))
    adi = Cleaner(fov_size=FOV, bad_frames=True, bad_pixels=True).run(load_cube(train_cube))
    norm = normalizer.transform(adi)
    x = np.concatenate([norm.cube, _context_channels(norm, pipeline._run_context(run_cfg))], axis=0)
    t = adi.n_frames // 2 if hasattr(adi, "n_frames") else norm.cube.shape[1] // 2
    mask = draw_mask("shared", sampler, torch.Generator().manual_seed(SEED + 7)) & sampler.valid.numpy()
    xb, mb = torch.as_tensor(x[:, t][None], dtype=torch.float32), torch.as_tensor(mask)[None]
    epochs, preds = [], []
    for path in snaps:
        model, *_ = pipeline.load_run(train_run, "cpu", weights=path.name)
        model.eval()
        with torch.no_grad():
            preds.append(model.predict_batch(xb, mb)[0].float().numpy())
        epochs.append(int(path.stem.split("_")[1]))
    history = json.loads((Path(train_run) / "history.json").read_text())
    return norm.cube[:, t], x[:, t], t, mask, epochs, preds, history, norm.cube


def unet_views(train_run, x_t, mask, weights):
    """The output of the trained U-Net for one sample and its activations, level by level, from the encoder to
    the decoder: ``[(name, channels, side, three maps)]`` (the three channels of largest spread)."""
    model, *_ = pipeline.load_run(train_run, "cpu", weights=weights)
    model.eval()
    net, maps = model.net, []

    def keep(name):
        def hook(_module, _inputs, out):
            maps.append((name, out[0].detach().float().numpy()))
        return hook

    hooks = [b.register_forward_hook(keep(f"enc{i}")) for i, b in enumerate(net.enc)]
    hooks.append(net.bottleneck.register_forward_hook(keep("latent")))
    hooks += [b.register_forward_hook(keep(f"dec{i}")) for i, b in enumerate(net.dec)]
    xb, mb = torch.as_tensor(x_t[None], dtype=torch.float32), torch.as_tensor(mask)[None]
    with torch.no_grad():
        pred = model(xb, mb)[0].float().numpy()
    for h in hooks:
        h.remove()
    views = []
    for name, a in maps:
        top = np.argsort(a.reshape(len(a), -1).std(1))[::-1][:3]
        views.append((name, len(a), a.shape[-1], [a[c] for c in top]))
    return pred, views


def diffusion_views(diff_run, x_t, frame, chain_mask, train_masks, seed=SEED + 3):
    """The diffusion U-Net (``unet_diffusion``) on one sample, in normalised units.

    Returns ``(steps, train, reverse)``. ``steps`` is the forward chain of ``chain_mask`` at the noise levels
    ``DIFF_T`` (standard deviation of the noise, the visible pixels untouched). ``train`` holds, for every mask
    of ``train_masks``, the noisy sample at the level of ``D_TRAIN_LV``, the model's estimate of the clean frame
    and that level. ``reverse`` is the reverse process from pure noise, DDIM through the same levels, last
    entry the fill."""
    model, *_ = pipeline.load_run(diff_run, "cpu", weights="best.pt")
    model.eval()
    rng = np.random.default_rng(seed)
    xb = torch.as_tensor(x_t[None], dtype=torch.float32)
    eps = rng.standard_normal(frame.shape)
    steps = [np.where(chain_mask, np.sqrt(1 - lv ** 2) * frame + lv * eps, frame) for lv in DIFF_T]
    train = []
    with torch.no_grad():
        for m, lv in zip(train_masks, D_TRAIN_LV):
            noisy = np.where(m, np.sqrt(1 - lv ** 2) * frame + lv * rng.standard_normal(frame.shape), frame)
            est = model.denoise(xb, torch.as_tensor(m)[None], torch.as_tensor(noisy[None], dtype=torch.float32),
                                torch.tensor([lv ** 2]))[0].numpy()
            train.append((noisy, est, lv))
        # the reverse process through the levels of the chain, from pure noise to the fill
        mb = torch.as_tensor(chain_mask)[None]
        abar = model.abar.numpy()
        # one network pass per arrow of the figure: from each noisy level to the next one, the last pass returning
        # its estimate of the clean frame (DDIM, as DiffusionUNet.sample)
        ts = [int(np.argmin(np.abs((1 - abar) - lv ** 2))) for lv in DIFF_T[::-1] if lv > 0]
        xt = torch.as_tensor(rng.standard_normal(frame.shape)[None], dtype=torch.float32)
        reverse = []
        for i, t in enumerate(ts):
            reverse.append(np.where(chain_mask, xt[0].numpy(), frame))
            ab = float(abar[t])
            x0 = model.denoise(xb, mb, xt, torch.tensor([1.0 - ab]))
            if i == len(ts) - 1:
                reverse.append(np.where(chain_mask, x0[0].numpy(), frame))
                break
            ab_prev = float(abar[ts[i + 1]])
            e = (xt - np.sqrt(ab) * x0) / np.sqrt(1 - ab)
            xt = np.sqrt(ab_prev) * x0 + np.sqrt(1 - ab_prev) * e
    return steps, train, reverse[::-1]


def mae_views(mae_run, x_t, seed=SEED + 11):
    """A masked autoencoder on one sample: its patch mask ``(C, H, W)``, its prediction, the dropped patches
    ``(h, w)``, the first principal component of the encoded visible tokens on the token grid (NaN where
    dropped) and the patch size."""
    model, sampler, *_ = pipeline.load_run(mae_run, "cpu", weights="best.pt")
    mask = draw_mask("shared", sampler, torch.Generator().manual_seed(seed))
    xb, mb = torch.as_tensor(x_t[None], dtype=torch.float32), torch.as_tensor(mask)[None]
    with torch.no_grad():
        enc, ids_keep, pad, grid, m, context = model.encode(xb, mb)
        pred = model.decode(model.decoder_input(enc, ids_keep, pad, grid, m, context), grid)[0].float().numpy()
    h, w = grid
    dropped = pixel_to_token_mask(m, model.patch).all(dim=1)[0].numpy()
    keep = ~pad[0].numpy()
    e, ids = enc[0].numpy()[keep], ids_keep[0].numpy()[keep]
    e = e - e.mean(0)
    pc = e @ np.linalg.svd(e, full_matrices=False)[2][0]
    latent = np.full(h * w, np.nan)
    latent[ids] = pc
    return mask, pred, dropped, latent.reshape(h, w), model.patch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", default=None, help="the new sequence of the inference (a training one when not given)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--train-run", required=True, help="a run trained with snapshots snap_EEE.pt of the weights")
    ap.add_argument("--train-data", required=True, help="the dataset file of the training, next to its config.json")
    ap.add_argument("--gallery", default=None, help="a folder of sequences, drawn as the icons of the dataset "
                    "(the training sequences when not given)")
    ap.add_argument("--gallery-cache", default=None)
    ap.add_argument("--train-cube", default=None, help="the sequence shown in the training section (the first "
                    "training sequence by default)")
    ap.add_argument("--diffusion-run", default=None, help="the diffusion U-Net trained on the same data (models part)")
    ap.add_argument("--mae-run", default=None, help="a masked autoencoder trained on the same data (models part)")
    ap.add_argument("--unet-run", default=None, help="the U-Net of the models part, trained with random masks "
                    "(the last snapshot of --train-run when not given)")
    ap.add_argument("--ttt", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="docs/figures/<part>[_dark].gif when not given")
    ap.add_argument("--theme", choices=sorted(THEMES), default="light")
    ap.add_argument("--part", choices=sorted(CROP), default="inference",
                    help="dataset, models or inference: the figures of the README; training and model: older figures")
    ap.add_argument("--random-masks", action="store_true",
                    help="free-form random masks for the test-time training and the inference passes")
    ap.add_argument("--cache", default=None, help="where the adapted network and the sequence are kept")
    args = ap.parse_args()
    if args.out is None:
        ext = ".png" if args.part == "dataset" else ".gif"  # Figure 1 is a still image
        args.out = str(FIGURES / f"{args.part}{'_dark' if args.theme == 'dark' else ''}{ext}")
    if args.random_masks:
        global RANDOM_MASKS
        RANDOM_MASKS = True
        use_random_masks()
    P.update(THEMES[args.theme])

    data = dataset_views(args.train_data, pipeline.load_run(args.run, "cpu")[2])
    cube = args.cube or next(c for kind, _, c in data if kind == "train")  # a training sequence when not given
    adi, model, sampler, normalizer, run_cfg = prepare(cube, args.run, args.ttt, args.device, args.cache)
    norm, ctx, masks, names, preds, valid = inpaint(model, adi, normalizer, sampler, run_cfg)
    raw, C, n = adi.cube[:, FRAME], adi.n_bands, len(masks)
    if args.gallery:
        gallery = gallery_views(args.gallery, N_ICONS, normalizer, args.gallery_cache)
    else:  # icons of the training sequences, repeated
        icons = [seq[0][np.linspace(0, seq.shape[1] - 1, 3).round().astype(int)] for _, seq, _ in data]
        gallery = [icons[i % len(icons)] for i in range(N_ICONS)]
    train_cube = args.train_cube or next(c for kind, _, c in data if kind == "train")
    t_frame, t_input, t_index, t_mask, epochs, t_preds, history, t_cube = training_views(args.train_run, train_cube, sampler, normalizer,
                                                               run_cfg)

    if args.part == "models":  # N_STEPS training steps per model, each with a new random mask
        unet_run = args.unet_run or args.train_run
        weights = "best.pt" if args.unet_run else sorted(Path(args.train_run).glob("snap_*.pt"))[-1].name
        rng_m = np.random.default_rng(SEED + 5)
        u_masks = [np.repeat(random_mask(rng_m, sampler.valid.numpy())[None], len(t_frame), axis=0)
                   for _ in range(N_STEPS)]
        u_out = [unet_views(unet_run, t_input, m, weights) for m in u_masks]
        u_fills = [np.where(m, pred, t_frame) for m, (pred, _) in zip(u_masks, u_out)]
        u_views_l = [views for _, views in u_out]
        m_out = [mae_views(args.mae_run, t_input, SEED + 11 + 7 * st) for st in range(N_STEPS)]
        # the diffusion U-Net on the hidden pixels: the chain from the clean sample to pure noise (the visible pixels
        # stay), a training step per new mask (noisy sample -> estimate of the clean frame) and the reverse process
        d_mask = u_masks[0]
        d_steps, d_train, d_reverse = diffusion_views(args.diffusion_run, t_input, t_frame, d_mask, u_masks)

    # running mean of the prediction over the passes in which each pixel was hidden, and its residual
    sums, counts, states = np.zeros(norm.shape), np.zeros(norm.shape, int), []
    for k in range(n):
        sums += preds[k] * masks[k]
        counts += masks[k]
        filled = counts > 0
        mean = np.where(filled, sums / np.maximum(counts, 1), np.nan)
        res = np.where(filled, raw - normalizer.inverse(np.nan_to_num(mean)), np.nan)
        states.append((mean, res, filled))

    cy, cx = adi.center
    r_out = float(sampler.r_out)
    half = int(np.ceil(r_out)) + 1
    sl = (slice(int(cy) - half, int(cy) + half + 1), slice(int(cx) - half, int(cx) + half + 1))
    yy, xx = np.indices(valid.shape)
    disc = np.hypot(yy - cy, xx - cx) < r_out
    field = valid[sl]
    lo = [np.percentile(norm[c][sl][field], 1) for c in range(C)]
    hi = [np.percentile(norm[c][sl][field], 99.7) for c in range(C)]
    t_lo, t_hi = np.percentile(t_frame[0][sl][field], 1), np.percentile(t_frame[0][sl][field], 99.7)
    r_hi = [np.nanpercentile(np.abs(states[-1][1][c][valid]), 99.3) for c in range(C)]
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad((1, 1, 1, 0))
    empty = np.zeros(field.shape + (4,))
    empty[..., :3], empty[..., 3] = to_rgb(P["empty"]), disc[sl]
    grey = np.zeros(field.shape + (4,))
    grey[..., :3] = to_rgb(P["hidden"])
    ring = 1.8 * adi.fwhm
    # where the planets are in this frame: the sky has turned by the parallactic angle of the frame
    planets = []
    for sep, pa, c in PLANETS:
        th = np.radians(pa - adi.angles[FRAME])
        r = adi.mas_to_px(sep)
        planets.append((half + r * np.cos(th), half + r * np.sin(th), c))

    def box(fig, x, y, w, h):
        """An axes placed in inches from the lower left corner of the figure."""
        ax = fig.add_axes((x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H))
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_facecolor("none")
        return ax

    def frame_axes_plain(ax):
        ax.set_xlim(-0.5, 2 * half + 0.5), ax.set_ylim(-0.5, 2 * half + 0.5)
        for sp in ax.spines.values():
            sp.set_visible(False)

    def frame_axes(ax):
        ax.set_xlim(-0.5, 2 * half + 0.5), ax.set_ylim(-0.5, 2 * half + 0.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.plot([half], [half], marker="*", ms=13, color=STAR, mec="#333", mew=0.8, zorder=5)

    def show(ax, image, lo_, hi_):
        ax.imshow(np.where(disc, image, np.nan)[sl], origin="lower", cmap=cmap, vmin=lo_, vmax=hi_,
                  interpolation="nearest")

    def hide(ax, hidden):
        over = grey.copy()
        over[..., 3] = 0.93 * hidden[sl]
        ax.imshow(over, origin="lower", interpolation="nearest")
        ax.contour(hidden[sl].astype(float), levels=[0.5], colors=EDGE, linewidths=0.8)

    def title(fig, xc, y, bold, sub):
        fig.text(xc / FIG_W, y / FIG_H, bold, ha="center", fontsize=12, fontweight="bold", color=P["text"])
        fig.text(xc / FIG_W, (y - 0.24) / FIG_H, sub, ha="center", fontsize=10.5, color=P["sub"])

    def header(fig, y, number, name, text, active, text_x=1.85):
        colour = P["text"] if active else P["inactive"]
        fig.text(0.5 / FIG_W, y / FIG_H, number, ha="center", va="center", fontsize=12, fontweight="bold",
                 color="white", bbox=dict(boxstyle="circle,pad=0.32", fc=P["accent"] if active else P["inactive"],
                                          ec="none"))
        fig.text(0.78 / FIG_W, y / FIG_H, name, ha="left", va="center", fontsize=15, fontweight="bold", color=colour)
        fig.text((text_x + 0.2) / FIG_W, y / FIG_H, text, ha="left", va="center", fontsize=11.5,
                 color=P["sub"] if active else P["inactive"])

    def fade(fig, y0, y1):
        fig.add_artist(plt.Rectangle((0, y0 / FIG_H), 1, (y1 - y0) / FIG_H, transform=fig.transFigure, fc=P["bg"],
                                     ec="none", alpha=P["fade"], zorder=20))

    def card(fig, y0, y1):
        """The rounded panel behind a section."""
        fig.add_artist(FancyBboxPatch((0.15 / FIG_W, y0 / FIG_H), 11.7 / FIG_W, (y1 - y0) / FIG_H,
                                      boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure,
                                      fc=P["card"], ec=P["border"], lw=1.0, zorder=-5))

    def training_section(fig, j, active):
        """Section 1: a frame of a training sequence, its hidden pixels predicted at epoch ``epochs[j]``."""
        header(fig, 10.85, "2", "Training", "on the training set, the hidden pixels are known, so no labels are "
               "needed", active)
        side, y = 2.05, 7.8
        xs = (0.55, 3.35, 6.15)
        shown = ~t_mask[0] & disc  # the visible pixels, greyed out in the output and in the truth
        for x, (bold, sub), image, hidden in zip(
                xs, (("Masked frame", "+ median and spread of other frames"), ("Network output", "hidden pixels predicted"),
                     ("Truth", "what was hidden")), (t_frame[0], t_preds[j][0], t_frame[0]), (t_mask[0], shown, shown)):
            ax = box(fig, x, y, side, side)
            show(ax, image, t_lo, t_hi)
            hide(ax, hidden)
            frame_axes(ax)
            title(fig, x + side / 2, y + side + 0.36, bold, sub)
        mid = y + side / 2
        fig.text((xs[0] + side + 0.375) / FIG_W, mid / FIG_H, "U-Net", ha="center", va="center", fontsize=10.5,
                 fontweight="bold", color="white", bbox=dict(boxstyle="round,pad=0.45", fc=P["accent"], ec="none"))
        fig.text((xs[1] + side + 0.375) / FIG_W, mid / FIG_H, "vs", ha="center", va="center", fontsize=16,
                 color=P["sign"])
        ax = fig.add_axes((9.15 / FIG_W, (y + 0.25) / FIG_H, 2.55 / FIG_W, (side - 0.25) / FIG_H))
        ep = np.asarray(history["epoch"])
        ax.set_facecolor("none")
        ax.plot(ep, history["train_loss"], color=P["train"], lw=1.2, label="training")
        val = np.asarray([np.nan if v is None else v for v in history["val_loss"]], float)
        ax.plot(ep, val, color=P["orange"], lw=1.4, label="validation")
        e = epochs[j]
        ax.axvline(max(e, 0.75), color=P["accent_text"], lw=1.2, ls="--")
        ax.set_yscale("log"), ax.set_xscale("log")
        ax.set_xlim(0.7, ep[-1] * 1.1)
        ax.set_xlabel("epoch", fontsize=10, color=P["sub"]), ax.tick_params(labelsize=8.5, colors=P["sub"])
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
        for k in ("bottom", "left"):
            ax.spines[k].set_color(P["border"])
        ax.legend(fontsize=8.5, frameon=False, loc="upper right", labelcolor=P["sub"])
        title(fig, 9.15 + 2.55 / 2, y + side + 0.36, "Loss", "on the hidden pixels only")
        fig.text((xs[1] + side / 2) / FIG_W, (y - 0.32) / FIG_H,
                 "untrained network (random weights)" if e == 0 else f"epoch {e} of {ep[-1]}", ha="center",
                 fontsize=11.5, fontweight="bold", color=P["accent_text"])
        if not active:
            fade(fig, 7.33, 11.02)

    def models_section(fig, j, su, jm, sm, k, s_d):
        """Section 2, three ways to fill in the hidden pixels of one training sample, each compared with the truth:
        a U-Net (stage ``j`` reached), a masked autoencoder (stage ``jm``) and diffusion (step ``k``, schematic);
        -1 = not started."""
        header(fig, 10.85, "2", "Models", "three ways to fill in the hidden pixels of a training sample", True)
        fsize = {128: 0.66, 64: 0.52, 32: 0.41, 16: 0.33, 8: 0.26}
        step, s_in = 0.05, 1.05
        x_out, x_truth = 8.95, 10.5  # the last two columns of every row: the filled-in sample and the truth
        on, off = P["accent_text"], P["inactive"]

        def arrow(x0, x1, y, colour):
            fig.add_artist(FancyArrowPatch((x0 / FIG_W, y / FIG_H), (x1 / FIG_W, y / FIG_H), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=9, color=colour, lw=1.0))

        def row_title(y, bold, sub, tag=None):
            fig.text(0.4 / FIG_W, y / FIG_H, bold, ha="left", fontsize=12, fontweight="bold", color=P["text"])
            if tag:
                fig.text(tag[0] / FIG_W, y / FIG_H, tag[1], ha="left", fontsize=10, color=P["orange"])
            fig.text(0.4 / FIG_W, (y - 0.23) / FIG_H, sub, ha="left", fontsize=10, color=P["sub"])

        def label(x, y, text, bold=True, colour=None):
            fig.text(x / FIG_W, y / FIG_H, text, ha="center", va="top", fontsize=9.5 if bold else 8.5,
                     fontweight="bold" if bold else "normal", color=colour or (P["text2"] if bold else P["sub"]))

        def frame(x, yc, image, mask=None, ready=True, dim_visible=False, outline=True):
            ax = box(fig, x, yc - s_in / 2, s_in, s_in)
            if ready:
                show(ax, image, t_lo, t_hi)
                if dim_visible:
                    over = np.zeros(field.shape + (4,))
                    over[..., :3], over[..., 3] = to_rgb(P["card"]), 0.45 * (~mask & disc)[sl]
                    ax.imshow(over, origin="lower", interpolation="nearest")
                if mask is not None and outline:
                    ax.contour((mask & disc)[sl].astype(float), levels=[0.5], colors=EDGE, linewidths=0.7)
            else:
                ax.imshow(empty, origin="lower", interpolation="nearest")
            frame_axes_plain(ax)
            return ax

        def sample_stack(x, yc, mask):
            for d in range(len(t_input) - 1, -1, -1):
                ax = box(fig, x + d * 0.03, yc - s_in / 2 + d * 0.03, s_in, s_in)
                a_, b_ = (0.0, 1.0) if d == len(t_input) - 1 else in_lohi[d]
                show(ax, t_input[d], a_, b_)
                if d < len(mask):
                    hide(ax, mask[d] & disc)
                ax.add_patch(plt.Circle((half, half), r_out, fill=False, color=P["card"], lw=1.4))
                frame_axes_plain(ax)
            label(x + s_in / 2, yc - s_in / 2 - 0.12, "masked sample")

        def ending(yc, filled, mask, ready, truth_ready):
            """The filled-in sample against the truth, the hidden region outlined in both."""
            ax = frame(x_out, yc, filled, mask, ready)
            ax.plot([half], [half], marker="*", ms=10, color=STAR, mec="#333", mew=0.8, zorder=5)
            label(x_out + s_in / 2, yc - s_in / 2 - 0.12, "hidden pixels filled in")
            fig.text((x_out + s_in + (x_truth - x_out - s_in) / 2) / FIG_W, yc / FIG_H, "vs", ha="center",
                     va="center", fontsize=15, color=P["sign"] if truth_ready else off)
            ax = frame(x_truth, yc, t_frame[0], mask, truth_ready)
            ax.plot([half], [half], marker="*", ms=10, color=STAR, mec="#333", mew=0.8, zorder=5)
            label(x_truth + s_in / 2, yc - s_in / 2 - 0.12, "truth", colour=P["text2"] if truth_ready else off)
            label(x_truth + s_in / 2, yc - s_in / 2 - 0.32, "what was hidden", bold=False,
                  colour=P["sub"] if truth_ready else off)

        def net_box(xc_, yc_, w, h, title_, sub_, active_, size=10):
            ax_ = box(fig, xc_ - w / 2, yc_ - h / 2, w, h)
            ax_.axis("off")
            ax_.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.96, boxstyle="round,pad=0,rounding_size=0.12",
                                         mutation_aspect=w / h, transform=ax_.transAxes,
                                         fc=P["accent"] if active_ else P["card"], ec=P["accent"] if active_ else off,
                                         lw=1.0))
            fig.text(xc_ / FIG_W, (yc_ + (0.1 if sub_ else 0)) / FIG_H, title_, ha="center", va="center", fontsize=size,
                     fontweight="bold", color="white" if active_ else off)
            if sub_:
                fig.text(xc_ / FIG_W, (yc_ - 0.14) / FIG_H, sub_, ha="center", va="center", fontsize=8,
                         color="white" if active_ else off)

        def step_tag(y, st, started):
            if started:
                fig.text(11.55 / FIG_W, y / FIG_H, f"training step {st + 1}, a new random mask", ha="right",
                         fontsize=9.5, fontweight="bold", color=on)

        # ---- U-Net, one pass
        um, u_views, u_fill = u_masks[su], u_views_l[su], u_fills[su]
        yc = 9.1
        row_title(10.38, "U-Net  ·  a convolutional network, one pass",
                  "encoder → latent space → decoder (the numbers are feature channels), every hidden pixel predicted "
                  "at once")
        step_tag(10.38, su, j >= 0)
        sample_stack(0.4, yc, um)
        x, places = 1.85, []
        for i, (name, n_ch, side_px, maps) in enumerate(u_views):
            sd = fsize.get(side_px, 0.26)
            reached = j >= i + 1
            for d in range(len(maps) - 1, -1, -1):
                ax = box(fig, x + d * step, yc - sd / 2 + d * step - 0.05, sd, sd)
                if reached:
                    m = maps[d]
                    ax.imshow(m, origin="lower", cmap="viridis", vmin=np.percentile(m, 1),
                              vmax=np.percentile(m, 99), interpolation="nearest")
                else:
                    ax.set_facecolor(P["card"])
                for sp in ax.spines.values():
                    sp.set_color(P["border"] if not reached else P["card"]), sp.set_linewidth(0.8)
            fig.text((x + sd / 2 + step) / FIG_W, (yc - sd / 2 - 0.12) / FIG_H, f"{n_ch}", ha="center", va="top",
                     fontsize=8, color=P["sub"] if reached else off)
            places.append((x, sd))
            x += sd + 2 * step + 0.2
        n_lv = (len(u_views) - 1) // 2
        for text, a_, b_ in (("encoder", 0, n_lv - 1), ("latent space", n_lv, n_lv), ("decoder", n_lv + 1, 2 * n_lv)):
            x0_, x1_ = places[a_][0], places[b_][0] + places[b_][1] + 2 * step
            yb = yc - 0.68
            fig.add_artist(plt.Line2D([x0_ / FIG_W, x1_ / FIG_W], [yb / FIG_H, yb / FIG_H], transform=fig.transFigure,
                                      color=P["sub"], lw=0.8))
            label((x0_ + x1_) / 2, yb - 0.06, text, colour=on if text == "latent space" else None)
        for i in range(n_lv):
            (xa, sa), (xb_, sb) = places[i], places[2 * n_lv - i]
            xa, xb_ = xa + sa / 2 + step, xb_ + sb / 2 + step
            ta, tb, hy = yc + sa / 2 + 0.08, yc + sb / 2 + 0.08, 9.8 - 0.08 * i
            fig.add_artist(plt.Line2D([xa / FIG_W, xa / FIG_W, xb_ / FIG_W, xb_ / FIG_W],
                                      [ta / FIG_H, hy / FIG_H, hy / FIG_H, (tb + 0.12) / FIG_H],
                                      transform=fig.transFigure, color=off, lw=0.8, ls=(0, (3, 2))))
            fig.add_artist(FancyArrowPatch((xb_ / FIG_W, (tb + 0.13) / FIG_H), (xb_ / FIG_W, tb / FIG_H),
                                           transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, color=off,
                                           lw=0.8))
        fig.text((places[n_lv][0] + places[n_lv][1] / 2 + step) / FIG_W, 9.83 / FIG_H, "skip connections",
                 ha="center", va="bottom", fontsize=8, color=P["sub"])
        arrow(0.4 + s_in + 6 * 0.03 + 0.03, places[0][0] - 0.03, yc, on if j >= 1 else off)
        for i in range(len(places) - 1):
            arrow(places[i][0] + places[i][1] + 2 * step + 0.03, places[i + 1][0] - 0.03, yc, on if j >= i + 2 else off)
        arrow(places[-1][0] + places[-1][1] + 2 * step + 0.03, x_out - 0.04, yc, on if j >= N_UNET - 2 else off)
        ending(yc, u_fill[0], um[0], j >= N_UNET - 2, j >= N_UNET - 1)

        # ---- masked autoencoder: patches, a transformer on the visible ones, a decoder for the hidden ones
        yc = 6.6
        row_title(7.85, "Masked autoencoder  ·  a vision transformer on patches",
                  "the frame is cut into patches, the encoder sees only the visible ones and the decoder predicts "
                  "the hidden ones")
        m_mask, m_pred, m_dropped, m_latent, m_patch = m_out[sm]
        m_fill = np.where(m_mask, m_pred, t_frame)
        step_tag(7.85, sm, jm >= 0)
        sample_stack(0.4, yc, m_mask)
        hh_, ww_ = m_dropped.shape
        hidden_px = np.kron(m_dropped, np.ones((m_patch, m_patch), bool))[: t_frame.shape[-2], : t_frame.shape[-1]]
        off0 = (int(cy) - half, int(cx) - half)  # the corner of the crop sl in frame pixels

        def grid_lines(ax):
            for g in range(1, max(hh_, ww_)):
                ax.axhline(g * m_patch - off0[0] - 0.5, color=P["card"], lw=1.4)
                ax.axvline(g * m_patch - off0[1] - 0.5, color=P["card"], lw=1.4)

        x_p, x_enc, x_lat, x_dec, x_pred = 1.85, 3.5, 4.3, 5.85, 7.1
        ax = box(fig, x_p, yc - s_in / 2, s_in, s_in)
        if jm >= 1:
            show(ax, t_frame[0], t_lo, t_hi)
            hide(ax, hidden_px & disc)
            grid_lines(ax)
        else:
            ax.imshow(empty, origin="lower", interpolation="nearest")
        frame_axes_plain(ax)
        label(x_p + s_in / 2, yc - s_in / 2 - 0.12, f"patches, {m_patch} × {m_patch} px")
        net_box(x_enc + 0.025, yc, 1.0, 0.62, "ViT encoder", "visible patches", jm >= 2)
        ax = box(fig, x_lat + 0.025, yc - s_in / 2, s_in, s_in)
        if jm >= 3:
            ax.imshow(np.full(m_latent.shape + (3,), to_rgb(P["hidden"])), origin="lower", interpolation="nearest")
            ax.imshow(m_latent, origin="lower", cmap="viridis", interpolation="nearest")
        else:
            ax.set_facecolor(P["card"])
        for g in range(1, max(hh_, ww_)):
            ax.axhline(g - 0.5, color=P["card"], lw=1.4), ax.axvline(g - 0.5, color=P["card"], lw=1.4)
        ax.set_xlim(-0.5, ww_ - 0.5), ax.set_ylim(-0.5, hh_ - 0.5)
        for sp in ax.spines.values():
            sp.set_color(P["border"]), sp.set_linewidth(0.8)
        label(x_lat + 0.025 + s_in / 2, yc - s_in / 2 - 0.12, "latent space", colour=on)
        label(x_lat + 0.025 + s_in / 2, yc - s_in / 2 - 0.32, "tokens + mask tokens (grey)", bold=False)
        net_box(x_dec + 0.5, yc, 1.0, 0.62, "decoder", "all tokens", jm >= 4)
        ax = box(fig, x_pred, yc - s_in / 2, s_in, s_in)
        if jm >= 5:
            ax.imshow(empty, origin="lower", interpolation="nearest")
            ax.imshow(np.where(disc & hidden_px, m_pred[0], np.nan)[sl], origin="lower", cmap=cmap, vmin=t_lo,
                      vmax=t_hi, interpolation="nearest")
            grid_lines(ax)
        else:
            ax.imshow(empty, origin="lower", interpolation="nearest")
        frame_axes_plain(ax)
        label(x_pred + s_in / 2, yc - s_in / 2 - 0.12, "predicted patches")
        ends = [0.4 + s_in + 6 * 0.03, x_p + s_in, x_enc + 0.525, x_lat + 0.025 + s_in, x_dec + 1.0, x_pred + s_in]
        starts = [x_p, x_enc - 0.475, x_lat + 0.025, x_dec, x_pred, x_out]
        for i, (e_, s_) in enumerate(zip(ends, starts)):
            arrow(e_ + 0.04, s_ - 0.04, yc, on if jm >= i + 1 else off)
        ending(yc, m_fill[0], hidden_px, jm >= N_MAE - 2, jm >= N_MAE - 1)

        # ---- diffusion: noise is added to the hidden pixels step by step (fixed), a U-Net learns to recover the
        # clean frame from it, and at inference it removes the noise step by step; k runs over adding (0..n-1), training (n) and
        # removing (n+1..2n), n = len(DIFF_T) - 1
        n_d = len(DIFF_T) - 1
        yc = 3.7
        row_title(5.3, "Diffusion  ·  a U-Net that learns to remove noise",
                  "noise is added to the hidden pixels step by step, the U-Net learns to recover the clean frame from "
                  "it, and at inference it removes the noise step by step")
        s_c, pitch_c, x_c = 0.95, 1.5, 0.4
        adding, training, removing = k >= 0, k >= n_d, k > n_d
        shown = (min(k, n_d) + 1) if k >= 0 else 0  # frames of the chain revealed while adding noise
        xs_c = [x_c + i * pitch_c for i in range(len(DIFF_T))]
        for i, lv in enumerate(DIFF_T):
            ax = box(fig, xs_c[i], yc - s_c / 2, s_c, s_c)
            back = removing and i >= n_d - (k - n_d - 1) - 1  # states of the reverse process reached so far
            if back or i < shown:
                show(ax, (d_reverse if back else d_steps)[i][0], t_lo, t_hi)
                over = np.zeros(field.shape + (4,))
                over[..., :3], over[..., 3] = to_rgb(P["card"]), 0.45 * (~d_mask[0] & disc)[sl]
                ax.imshow(over, origin="lower", interpolation="nearest")
                ax.contour((d_mask[0] & disc)[sl].astype(float), levels=[0.5], colors=EDGE, linewidths=0.7)
            else:
                ax.imshow(empty, origin="lower", interpolation="nearest")
            current = (removing and i == n_d - (k - n_d - 1) - 1)
            if current:
                ax.add_patch(plt.Circle((half, half), r_out - 1, fill=False, color=EDGE, lw=2.0))
            frame_axes_plain(ax)
            name = ("filled in" if back else "clean") if i == 0 else "pure noise" if i == n_d else \
                f"{round(100 * lv)} % noise"
            label(xs_c[i] + s_c / 2, yc - s_c / 2 - 0.42, name, bold=False, colour=P["sub"] if i < shown else off)
        for i in range(n_d):
            xa, xb_ = xs_c[i] + s_c * 0.75, xs_c[i + 1] + s_c * 0.25
            lit_f = adding and k >= i
            fig.add_artist(FancyArrowPatch((xa / FIG_W, (yc + s_c / 2 + 0.02) / FIG_H), (xb_ / FIG_W,
                                           (yc + s_c / 2 + 0.02) / FIG_H), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=9, color=P["orange"] if lit_f else off,
                                           lw=1.1, connectionstyle="arc3,rad=-0.45"))
            fig.text((xa + xb_) / 2 / FIG_W, (yc + s_c / 2 + 0.3) / FIG_H, "+ noise", ha="center", va="bottom",
                     fontsize=8.5, color=P["orange"] if lit_f else off)
            lit_r = removing and (n_d - (k - n_d)) <= i
            fig.add_artist(FancyArrowPatch((xb_ / FIG_W, (yc - s_c / 2 - 0.02) / FIG_H), (xa / FIG_W,
                                           (yc - s_c / 2 - 0.02) / FIG_H), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=9, color=on if lit_r else off, lw=1.1,
                                           connectionstyle="arc3,rad=-0.45"))
            fig.text((xa + xb_) / 2 / FIG_W, (yc - s_c / 2 - 0.3) / FIG_H, "U-Net", ha="center", va="top",
                     fontsize=8.5, fontweight="bold", color=on if lit_r else off)
        fig.text(x_c / FIG_W, (yc + s_c / 2 + 0.62) / FIG_H, "1  add noise, a fixed recipe", ha="left",
                 va="bottom", fontsize=9.5, fontweight="bold", color=P["orange"] if adding else off)
        fig.text(x_c / FIG_W, (yc - s_c / 2 - 0.68) / FIG_H, "3  at inference, start from pure noise and remove it "
                 "step by step", ha="left", va="top", fontsize=9.5, fontweight="bold", color=on if removing else off)
        # the training step: the noisy sample at one step goes through the U-Net, which estimates the clean frame
        x_t0, s_t = 7.85, 0.8
        fig.text(x_t0 / FIG_W, (yc + s_c / 2 + 0.62) / FIG_H, "2  training step", ha="left", va="bottom",
                 fontsize=9.5, fontweight="bold", color=on if training else off)
        fig.text(x_t0 / FIG_W, (yc + s_c / 2 + 0.42) / FIG_H, "the U-Net is given the noisy sample and its noise level", ha="left", va="bottom", fontsize=8, color=P["sub"] if training else off)
        noisy, est, lv_t = d_train[s_d]
        hidden_t = u_masks[s_d][0] & disc
        if training and not removing:
            step_tag(5.3, s_d, True)
        items = ((x_t0, noisy[0], f"noisy sample, {round(100 * lv_t)} %"),
                 (x_t0 + 2.05, np.where(hidden_t, est[0], np.nan), "estimate"),
                 (x_t0 + 3.15, np.where(hidden_t, t_frame[0], np.nan), "truth"))
        for xi, image, text in items:
            ax = box(fig, xi, yc - s_t / 2, s_t, s_t)
            if training:
                ax.imshow(empty, origin="lower", interpolation="nearest")
                show(ax, image, t_lo, t_hi)
                ax.contour(hidden_t[sl].astype(float), levels=[0.5], colors=EDGE, linewidths=0.6)
            else:
                ax.imshow(empty, origin="lower", interpolation="nearest")
            frame_axes_plain(ax)
            label(xi + s_t / 2, yc - s_t / 2 - 0.12, text, bold=False, colour=P["sub"] if training else off)
        arrow(x_t0 + s_t + 0.05, x_t0 + s_t + 0.22, yc, on if training else off)
        net_box(x_t0 + 1.425, yc, 0.8, 0.5, "U-Net", "noise level", training, size=9.5)
        arrow(x_t0 + 1.875, x_t0 + 2.0, yc, on if training else off)
        fig.text((x_t0 + 2.05 + s_t + 0.15) / FIG_W, yc / FIG_H, "vs", ha="center", va="center", fontsize=13,
                 color=P["sign"] if training else off)
        fig.text((x_t0 + 3.0) / FIG_W, (yc - s_t / 2 - 0.36) / FIG_H,
                 "the loss compares the hidden pixels", ha="center", va="top", fontsize=8, color=P["sub"] if training else off)

    def inference_section(fig, k, show_fill, end, active):
        """Section 3: the new sequence, inpainted pass by pass in both channels (one in the inference part)."""
        header(fig, 7.05, "3", "Inference", "on a new sequence, what the network cannot reconstruct is the signal",
               active)
        mean, res, filled = (states[k] if show_fill else (states[k - 1] if k > 0 else (None, None, None))) \
            if active else (None, None, None)
        side, gapx, x0, ys = 2.55, 0.95, 1.05, (3.62, 0.84)
        if args.part == "inference":  # the inference part alone shows one channel
            ys = ys[:1]
        titles = (("(a) Input frame, masked", "star + speckle noise + hidden planet"),
                  ("(b) SpeckleNet reconstruction", "only speckle noise"), ("(c) Reconstruction error", "planet revealed"))
        for c, y in enumerate(ys):
            axes = [box(fig, x0 + i * (side + gapx), y, side, side) for i in range(3)]
            for i, sym in enumerate(("−", "=")):
                fig.text((x0 + side + gapx / 2 + i * (side + gapx)) / FIG_W, (y + side / 2) / FIG_H, sym,
                         ha="center", va="center", fontsize=26, color=P["sign"])
            fig.text(0.42 / FIG_W, (y + side / 2) / FIG_H, f"Channel {c + 1}", ha="center", va="center", rotation=90,
                     fontsize=12.5, fontweight="bold", color=P["text2"])
            fig.text(0.68 / FIG_W, (y + side / 2) / FIG_H, f"{WAVELENGTHS[c]} µm ({BANDS[c]})", ha="center",
                     va="center", rotation=90, fontsize=10, color=P["sub"])
            show(axes[0], norm[c], lo[c], hi[c])
            if active and not end:
                hide(axes[0], masks[k][c])
                if show_fill:  # the region just filled in by the network
                    axes[1].contour(masks[k][c][sl].astype(float), levels=[0.5], colors=EDGE, linewidths=0.8,
                                    zorder=4)
            for ax in axes[1:]:
                ax.imshow(empty, origin="lower", interpolation="nearest")
            if mean is not None:
                axes[1].imshow(np.where(filled[c] & valid, mean[c], np.nan)[sl], origin="lower", cmap=cmap,
                               vmin=lo[c], vmax=hi[c], interpolation="nearest")
                axes[2].imshow(np.where(filled[c] & valid, res[c], np.nan)[sl], origin="lower", cmap=cmap,
                               vmin=-0.4 * r_hi[c], vmax=r_hi[c], interpolation="nearest")
            if active and not end:
                for x, yp, _ in planets:
                    axes[2].add_patch(plt.Circle((x, yp), ring, fill=False, color=RING, lw=1.1, ls="--"))
            for i, ax in enumerate(axes):
                frame_axes(ax)
                if c == 0:
                    title(fig, x0 + i * (side + gapx) + side / 2, y + side + 0.36, *titles[i])
            if end:
                for x, yp, _ in planets:
                    axes[2].add_patch(plt.Circle((x, yp), ring, fill=False, color=RING, lw=2.0))
                    axes[2].text(x, yp + ring + 1.5, "planet", color="white", ha="center", va="bottom", fontsize=11,
                                 fontweight="bold", path_effects=[withStroke(linewidth=2.6, foreground="#222")])
        if not active:
            fade(fig, 0.72, 7.27)

    data_lohi = [(np.percentile(data[0][1][c][0][sl][field], 1), np.percentile(data[0][1][c][0][sl][field], 99.7))
                 for c in range(C)]

    def stack(fig, x, y, side, frames_, lo_, hi_, step, edge=None, lw=1.6):
        """Frames drawn one behind the other, the first in front."""
        for d in range(len(frames_) - 1, -1, -1):
            ax = box(fig, x + d * step, y + d * step, side, side)
            show(ax, frames_[d], lo_, hi_)
            ax.add_patch(plt.Circle((half, half), r_out, fill=False, color=P["card"], lw=lw))
            if d == 0 and edge is not None:
                ax.add_patch(plt.Circle((half, half), r_out - 1, fill=False, color=edge, lw=2.2))
            frame_axes_plain(ax)
        return ax

    picked = np.random.default_rng(SEED).choice(N_ICONS, 4, replace=False).tolist()
    # the training icon of the top row nearest to part (c) is the observation that part (c) unfolds
    link = max(i for i in range(6) if i not in picked)
    gallery = list(gallery)
    gallery[link] = t_cube[0, np.linspace(0, t_cube.shape[1] - 1, 3).round().astype(int)]
    gal_lohi = [(np.percentile(g[:, sl[0], sl[1]][:, field], 1), np.percentile(g[:, sl[0], sl[1]][:, field], 99.7))
                for g in gallery]
    val_icons, test_icons = set(picked[:2]), set(picked[2:])  # a few icons of each held-out set

    in_lohi = [(np.percentile(ch[sl][field], 1), np.percentile(ch[sl][field], 99.7)) for ch in t_input]

    def dataset_section(fig, p, active):
        """Section 1 in three parts: one observation, the training set, and the input of the model."""
        header(fig, 14.15, "1", "Data", "",
               active, text_x=1.5)
        kind, seq2, _ = data[0]
        T = seq2.shape[1]
        level, n_shown, split, _ = DATA_PLAN[p] if active else (3, len(gallery), True, 0)
        t_front = int(round(p / (len(DATA_PLAN) - 1) * (T - 1))) if active else 0

        def part_title(x, bold, sub, sub2=None, letter=None):
            if letter:  # the panel letter, hanging left of the title (Fig. 1a, 1b, 1c in the README)
                fig.text((x - 0.05) / FIG_W, 13.72 / FIG_H, letter, ha="right", fontsize=10.5, fontweight="bold",
                         color=P["accent_text"])
            fig.text(x / FIG_W, 13.72 / FIG_H, bold, ha="left", fontsize=10.5, fontweight="bold", color=P["text"])
            fig.text(x / FIG_W, 13.51 / FIG_H, sub, ha="left", fontsize=8.8, color=P["sub"])
            if sub2:
                fig.text(x / FIG_W, 13.33 / FIG_H, sub2, ha="left", fontsize=8.8, color=P["sub"])

        # (a) one observation: a (C, T, H, W) cube, the front frame plays the sequence
        side, step, y, n_back, x0 = 1.3, 0.07, 11.45, 6, 0.4
        part_title(0.4, "What does a telescope observation look like?", "a 4D cube (channels, time, height, width)",
                   f"= (2, T, {OBS_PX}, {OBS_PX})", letter="a")
        ts = [(t_front + 5 * d) % T for d in range(n_back)]
        front = stack(fig, x0, y, side, [seq2[0][t] for t in ts], *data_lohi[0], step)
        x_arrow = x0 + side + 0.06
        fig.add_artist(FancyArrowPatch((x_arrow / FIG_W, (y + 0.05) / FIG_H),
                                       ((x_arrow + 0.38) / FIG_W, (y + 0.43) / FIG_H), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=10, color=P["sub"], lw=1.0))
        fig.text(0.4 / FIG_W, (y - 0.07) / FIG_H, "channel 1 of 2  ·  up to T = 200 frames per observation", ha="left",
                 va="top", fontsize=8.3, color=P["sub"])

        def at(px, py):  # a pixel of the front frame, in inches on the figure
            return x0 + (px + 0.5) / (2 * half + 1) * side, y + (py + 0.5) / (2 * half + 1) * side

        guesses = [(half + 0.7 * r_out * np.cos(np.radians(a)), half + 0.7 * r_out * np.sin(np.radians(a)))
                   for a in (150, 255, 345)]
        labels = (("The star", "at the centre, dimmed", (half, half)),
                  ("Speckle noise", "structured, it changes\nslowly in time",
                   (half + 0.45 * r_out * np.cos(np.radians(25)), half + 0.45 * r_out * np.sin(np.radians(25)))),
                  ("A planet?", "could be anywhere,\nhidden in the noise", guesses[2]))
        if level >= 1:
            front.plot([half], [half], marker="*", ms=11, color=STAR, mec="#333", mew=0.8, zorder=5)
        if level >= 3:
            for gx, gy in guesses:
                front.add_patch(plt.Circle((gx, gy), 2.2 * adi.fwhm, fill=False, color=RING, lw=1.2, ls="--"))
                front.text(gx, gy, "?", color=RING, ha="center", va="center", fontsize=8.5, fontweight="bold")
        for i, (bold, sub, (px, py)) in enumerate(labels):
            if level < i + 1:
                continue
            ty = 13.0 - i * 0.6
            colour = P["planet"] if i == 2 else P["text"]
            fig.text(2.6 / FIG_W, (ty + 0.1) / FIG_H, bold, ha="left", va="center", fontsize=9.5, fontweight="bold",
                     color=colour)
            fig.text(2.6 / FIG_W, (ty - 0.14) / FIG_H, sub, ha="left", va="center", fontsize=8.3, color=P["sub"],
                     linespacing=1.2)
            tx, tyy = at(px, py)
            fig.add_artist(FancyArrowPatch((2.53 / FIG_W, (ty + 0.1) / FIG_H), (tx / FIG_W, tyy / FIG_H),
                                           transform=fig.transFigure, arrowstyle="-|>", mutation_scale=11,
                                           color=colour, lw=1.2, connectionstyle="arc3,rad=0.12", zorder=30))

        # (b) many observations, revealed row by row, then split by sequence
        xb = 4.45
        if n_shown:
            part_title(xb, "How do we build the dataset?", ARCHIVE_SIZE, "split by observation to create the training set",
                       letter="b")
        if split:
            fig.text(xb / FIG_W, 13.1 / FIG_H, f"training {100 - round(100 * VAL_FRAC)} %", ha="left", fontsize=9,
                     fontweight="bold", color=P["accent_text"])
            fig.text((xb + 1.08) / FIG_W, 13.1 / FIG_H, f"validation {round(100 * VAL_FRAC)} %", ha="left",
                     fontsize=9, fontweight="bold", color=P["orange"])
            fig.text((xb + 2.25) / FIG_W, 13.1 / FIG_H, "test, held out", ha="left", fontsize=9, fontweight="bold",
                     color=P["test"])
        cols, pitch_x, pitch_y, s_icon = 6, 0.55, 0.5, 0.36
        for i in range(min(n_shown, N_ICONS)):
            r, c = divmod(i, cols)
            edge = ((P["orange"] if i in val_icons else P["test"] if i in test_icons else P["accent_text"])
                    if split else None)
            stack(fig, xb + c * pitch_x, 12.45 - r * pitch_y, s_icon, gallery[i], *gal_lohi[i], 0.045, edge=edge,
                  lw=0.7)
        if n_shown >= N_ICONS:
            fig.text((xb + cols * pitch_x - 0.05) / FIG_W, (12.45 - 2 * pitch_y + 0.2) / FIG_H, "…", ha="left",
                     va="center", fontsize=14, color=P["sub"])

        # (c) one sample, as the model sees it, on the last picture: the observation over time on top, the
        # 7 channels of the sample below (the frame, and the median and spread of the other frames over time)
        if not active or p == len(DATA_PLAN) - 1:
            xc = 8.3
            part_title(xc, "What is in the training dataset?", "each training observation gives one sample per frame",
                       f"{N_SAMPLES}, each {t_input.shape[0]} × {INPUT_PX} × {INPUT_PX} px", letter="c")
            Tt, n_strip, s_strip, pitch = t_cube.shape[1], 7, 0.38, 0.46
            ts = np.linspace(0, Tt - 1, n_strip).round().astype(int)
            ts[n_strip // 2] = t_index
            y_strip = 12.55
            fig.text(xc / FIG_W, (y_strip + s_strip + 0.07) / FIG_H, "one training observation over time", ha="left",
                     va="bottom", fontsize=8, color=P["sub"])
            for k, tk in enumerate(ts):
                ax = box(fig, xc + k * pitch, y_strip, s_strip, s_strip)
                show(ax, t_cube[0, tk], *in_lohi[0])
                if k == n_strip // 2:
                    ax.add_patch(plt.Circle((half, half), r_out - 1, fill=False, color=P["accent_text"], lw=2.0))
                frame_axes_plain(ax)
            x_end = xc + (n_strip - 1) * pitch + s_strip
            ix, iy = xb + (link % 6) * 0.55 + 0.36 + 2 * 0.045, 12.45 + 0.18 + 0.045
            fig.add_artist(FancyArrowPatch((ix / FIG_W, iy / FIG_H), ((xc - 0.05) / FIG_W, (y_strip + s_strip / 2)
                                           / FIG_H), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=11,
                                           color=P["accent_text"], lw=1.3, connectionstyle="arc3,rad=-0.25"))
            fig.add_artist(FancyArrowPatch((xc / FIG_W, (y_strip - 0.07) / FIG_H), (x_end / FIG_W,
                                           (y_strip - 0.07) / FIG_H), transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=9, color=P["sub"], lw=0.9))
            fig.text((x_end + 0.05) / FIG_W, (y_strip - 0.07) / FIG_H, "time", ha="left", va="center", fontsize=8,
                     color=P["sub"])
            groups = (("1–2  frame", (0, 1)), ("3–4  median", (2, 3)), ("5–6  spread", (4, 5)), ("7  share", (6,)))
            ts_, gap, y_row = 0.4, 0.04, 11.3
            gxs = (xc, xc + 0.98, xc + 1.96, xc + 2.94)
            for (label, idx), gx in zip(groups, gxs):
                for k, ch in enumerate(idx):
                    ax = box(fig, gx + k * (ts_ + gap), y_row, ts_, ts_)
                    a_, b_ = (0.0, 1.0) if ch == len(t_input) - 1 else in_lohi[ch]
                    show(ax, t_input[ch], a_, b_)
                    frame_axes_plain(ax)
                fig.text(gx / FIG_W, (y_row + ts_ + 0.05) / FIG_H, label, ha="left", va="bottom", fontsize=8,
                         color=P["sub"])
            # the frame comes from the highlighted picture, the statistics from all the others
            x_mid = xc + (n_strip // 2) * pitch + s_strip / 2
            for gx, colour in ((gxs[0] + 0.42, P["accent_text"]), (gxs[1] + 0.42, P["sub"]),
                               (gxs[2] + 0.42, P["sub"])):
                x_from = x_mid if colour == P["accent_text"] else gx
                fig.add_artist(FancyArrowPatch((x_from / FIG_W, (y_strip - 0.16) / FIG_H),
                                               (gx / FIG_W, (y_row + ts_ + 0.2) / FIG_H), transform=fig.transFigure,
                                               arrowstyle="-|>", mutation_scale=9, color=colour, lw=0.9))
        if not active:
            fade(fig, 11.08, 14.42)

    def picture(phase, j=0, k=0, show_fill=False, end=False, p=0):
        fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI)
        fig.patch.set_facecolor(P["bg"])
        if args.part == "dataset":
            card(fig, 11.08, 14.42)
            dataset_section(fig, p, True)
        elif args.part == "training":
            card(fig, 7.33, 11.02)
            training_section(fig, j, True)
        elif args.part == "models":
            card(fig, 2.26, 11.02)
            models_section(fig, *j, *k)
        elif args.part == "inference":
            card(fig, 3.44, 7.27)
            inference_section(fig, k, show_fill, end, True)
        else:
            fig.text(0.5, 11.32 / FIG_H, "Self-supervised masked inpainting  ·  what the network cannot reconstruct "
                     "is the signal", ha="center", va="center", fontsize=14.5, fontweight="bold", color=P["text"])
            for y0, y1 in ((7.33, 11.02), (0.72, 7.27)):
                card(fig, y0, y1)
            training_section(fig, j if phase == "train" else len(epochs) - 1, phase == "train")
            inference_section(fig, k, show_fill, end, phase == "infer")
        if phase in ("data", "models"):
            note = None  # these parts carry no caption
        elif phase == "train":
            note = ("The network learns to fill in hidden parts of frames from the rest of the sequence.\n"
                    "Speckle noise is structured, so it can be predicted.")
        elif end:
            note = ("The planet cannot be predicted from its surroundings, so it remains in the reconstruction error.\n"
                    f"Circle: a fake planet {contrast_text(PLANETS[0][2])} times as bright as the star, injected at "
                    f"{PLANETS[0][0] / 1000:.2f}″.")
        else:
            cov = 100.0 * (states[k][2] & valid).sum() / (2 * valid.sum())
            state = (f"{cov:.0f} % of the pixels predicted" if cov < 100 else
                     f"every pixel predicted, {masks[: k + 1].sum(0)[:, valid].mean():.1f} times on average")
            note = f"Pass {k + 1} of {n}  ·  {names[k]}\n{state}"
        note_y = 10.38 if args.part == "dataset" else 0.08
        if note and args.part == "model":
            fig.text(0.5, note_y / FIG_H, note, ha="center", va="bottom", fontsize=11.5, color=P["text2"],
                     linespacing=1.45)
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        top, bottom = CROP[args.part]  # inches from the bottom of the figure
        return im.crop((0, round((FIG_H - top) * DPI), im.width, round((FIG_H - bottom) * DPI)))

    frames, durations = [], []
    if args.part == "dataset" and args.out.endswith(".png"):  # Figure 1 is a still: the last picture, full colour
        global DPI
        DPI = 2 * DPI  # twice the resolution of the animations, sharp on high-density screens
        picture("data", p=len(DATA_PLAN) - 1).save(args.out, optimize=True)
        print(args.out, f"{Path(args.out).stat().st_size / 1e6:.2f} MB, still")
        return
    if args.part == "dataset":
        for p, (*_, ms) in enumerate(DATA_PLAN):
            frames.append(picture("data", p=p)), durations.append(ms)
    elif args.part in ("training", "model"):
        for j in range(len(epochs)):
            frames.append(picture("train", j=j)), durations.append(TRAIN_MS)
        durations[0], durations[-1] = TRAIN_START_MS, TRAIN_HOLD_MS
    if args.part == "models":  # the rows one after the other, each ending with training steps on new random masks
        n_d = len(DIFF_T) - 1
        # the three rows advance together, each at its own pace; a row that has finished stays on its last state
        u_seq = [((ju, 0), UNET_MS) for ju in range(N_UNET)] + [((N_UNET - 1, st), STEP_MS) for st in range(1, N_STEPS)]
        m_seq = [((jm, 0), UNET_MS) for jm in range(N_MAE)] + [((N_MAE - 1, st), STEP_MS) for st in range(1, N_STEPS)]
        d_seq = ([((kd, 0), DIFF_MS) for kd in range(n_d)] + [((n_d, st), STEP_MS + 300) for st in range(N_STEPS)]
                 + [((kd, N_STEPS - 1), DIFF_MS) for kd in range(n_d + 1, 2 * n_d + 1)])
        plan = []
        for f in range(max(len(u_seq), len(m_seq), len(d_seq))):
            (u, _), (m, _), (d, _) = (q[min(f, len(q) - 1)] for q in (u_seq, m_seq, d_seq))
            ms = max(q[f][1] for q in (u_seq, m_seq, d_seq) if f < len(q))
            plan.append(((*u, *m), d, ms))
        for jj, kk, ms in plan:
            frames.append(picture("models", j=jj, k=kk)), durations.append(ms)
        durations[-1] = 6000
    if args.part in ("model", "inference"):
        for k in range(n):
            if k < SLOW:
                frames.append(picture("infer", k=k)), durations.append(SLOW_MS)
                frames.append(picture("infer", k=k, show_fill=True)), durations.append(SLOW_MS)
            else:
                frames.append(picture("infer", k=k, show_fill=True)), durations.append(FAST_MS)
        durations[-1] = END_MS
        frames.append(picture("infer", k=n - 1, show_fill=True, end=True)), durations.append(HOLD_MS)

    sheet = Image.new("RGB", (frames[0].width, 3 * frames[0].height))
    for i, f in enumerate((frames[0], frames[len(frames) // 2], frames[-1])):
        sheet.paste(f, (0, i * f.height))
    palette = sheet.quantize(colors=223, method=Image.Quantize.MEDIANCUT)
    greys = [int(v) for v in np.linspace(0, 255, 22) for _ in range(3)]  # the text
    theme = [int(255 * v) for k in ("bg", "card", "border", "text", "sub", "inactive", "accent", "accent_text", "orange",
                                    "test") for v in to_rgb(P[k])]
    colours = palette.getpalette()[: 3 * 223] + greys + theme
    palette.putpalette(colours + [0] * (768 - len(colours)))
    tree = cKDTree(np.array(palette.getpalette()[: 3 * 255], dtype=float).reshape(-1, 3))
    q = []
    for f in frames:
        idx = tree.query(np.asarray(f).reshape(-1, 3).astype(float))[1].astype(np.uint8).reshape(f.height, f.width)
        im = Image.fromarray(idx, mode="P")
        im.putpalette(palette.getpalette())
        q.append(im)
    out_path = Path(args.out)
    loop = {} if args.part == "dataset" else {"loop": 0}  # the first section plays once and stays on its end
    q[0].save(out_path, save_all=True, append_images=q[1:], duration=durations, optimize=True, **loop)
    print(out_path, f"{out_path.stat().st_size / 1e6:.2f} MB", len(frames), "pictures", n, "passes")


if __name__ == "__main__":
    main()
