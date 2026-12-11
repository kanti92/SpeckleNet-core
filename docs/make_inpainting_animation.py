"""Animation at the top of the README: SpeckleNet inpaints one frame of a real sequence, in two channels.

The sequence is a SPHERE-IRDIS observation in the H2 and H3 bands from the ESO archive (160 frames, 82 degrees of
field rotation, taken without the waffle spots that mark the star), reduced by the SPHERE Data Center, cropped to
128 px and cleaned with ``Cleaner``. A fake planet with a contrast of 1e-4 at 430 mas is injected in it with
``evaluation.inject``, bright enough to stand out in the residual of a single frame. The masked U-Net is a prior
trained with ``specklenet train`` on four other SPHERE sequences (three for training, one for validation) that are not
distributed with this repository, on the Mac GPU in ten minutes, with annular masks drawn the same in both channels,
independently or in complementary regions. With ``--ttt`` it is then adapted to the sequence shown
(``training.adapt``, all parameters, up to 1200 steps, stopped by the loss on the held-out half of the frames), which
the animation of the README uses.

An opening scene shows the input, a stack of frames, and plays the sequence of the first channel with a circle on the
planet, which turns with the sky while the speckle noise stays tied to the telescope. Then the network inpaints
the first frame pass by pass, in both channels, under a strip showing what the network is given (the masked
frame and the context channels, the median and spread of the frames in which the planet has moved away). At every pass a mask drawn by ``MaskSampler``
with the geometry of the training (annuli hiding half of the field at a random radial offset, the same annuli in both
channels, independent ones or complementary ones) hides part of the frame, the network predicts the hidden pixels
from the visible ones and from the context channels of the sequence, and the prediction of a pixel is the mean over
the passes in which it was hidden. Of a few masks drawn at every pass, the one that hides the most pixels not
predicted yet is kept, so that the whole field is covered early and the later passes refine the average. The last
picture marks the injected planet in the residual of the frame.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python docs/make_inpainting_animation.py --cube SPHERE_FOLDER --run RUN_DIR --ttt \\
        --device mps --cache adapted.npz
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from specklenet_core import pipeline  # noqa: E402
from specklenet_core.data.build import load_cube  # noqa: E402
from specklenet_core.data.clean import Cleaner  # noqa: E402
from specklenet_core.data.io import read_npz, write_npz  # noqa: E402
from specklenet_core.evaluation import inject  # noqa: E402
from specklenet_core.inference.reduce import _context_channels  # noqa: E402
from specklenet_core.masking import MaskSampler  # noqa: E402
from specklenet_core.training import adapt  # noqa: E402
from specklenet_core.training.trainer import sampler_kwargs  # noqa: E402

DOCS = Path(__file__).resolve().parent
OUT = DOCS / "figures" / "inpainting.gif"
# separation (mas), position angle (deg), contrast
PLANETS = [(430, 120, 1e-4)]
BANDS, WAVELENGTHS = ("H2", "H3"), (1.59, 1.67)  # micron
FIG_W, FIG_H, BODY_H = 12.0, 10.0, 8.3  # inches; the panels use the lower BODY_H
FOV, SEED, FRAME = 128, 0, 0
N_PASSES, CANDIDATES, SLOW = 24, 6, 3  # passes, draws per pass, passes shown in two steps (mask, then prediction)
HIDDEN, EDGE, EMPTY, RING, STAR, TEXT = "#8d96a3", "#7fe3ff", "#eef0f3", "#7fe3ff", "#ffd84a", "#222222"
SLOW_MS, FAST_MS, END_MS, HOLD_MS = 800, 180, 900, 5000
INTRO_FRAMES, INTRO_MS, INTRO_HOLD_MS = 14, 230, 3800
MODES = {"shared": "same mask in both channels", "independent": "a different mask in each channel",
         "complementary": "complementary masks"}


def contrast_text(c):
    """``1e-4`` as ``10⁻⁴`` and ``3e-4`` as ``3 × 10⁻⁴``."""
    exp = int(np.floor(np.log10(c)))
    mant = c / 10.0 ** exp
    power = "10" + str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return power if abs(mant - 1) < 1e-6 else f"{mant:g} × {power}"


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
        masks.append(m), names.append(f"annuli, {MODES[mode]}")
        covered |= m
        if len(masks) > 400:
            raise RuntimeError("the coverage could not be completed")
    model.eval()
    xb = torch.as_tensor(x[:, FRAME][None], dtype=torch.float32)
    with torch.no_grad():
        preds = [model.predict_batch(xb, torch.as_tensor(m)[None])[0].float().numpy() for m in masks]
    ctx = x[norm.cube.shape[0]:, FRAME]
    return norm.cube[:, FRAME], ctx, np.stack(masks), names, np.stack(preds), valid.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", default=None)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ttt", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cache", default=None, help="where the adapted network and the sequence are kept")
    args = ap.parse_args()

    adi, model, sampler, normalizer, run_cfg = prepare(args.cube, args.run, args.ttt, args.device, args.cache)
    norm, ctx, masks, names, preds, valid = inpaint(model, adi, normalizer, sampler, run_cfg)
    raw, C, n = adi.cube[:, FRAME], adi.n_bands, len(masks)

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
    r_hi = [np.nanpercentile(np.abs(states[-1][1][c][valid]), 99.3) for c in range(C)]
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad((1, 1, 1, 0))
    empty = np.zeros(field.shape + (4,))
    empty[..., :3], empty[..., 3] = to_rgb(EMPTY), disc[sl]
    grey = np.zeros(field.shape + (4,))
    grey[..., :3] = to_rgb(HIDDEN)
    ring = 1.8 * adi.fwhm
    # where the planets are in this frame: the sky has turned by the parallactic angle of the frame
    planets = []
    for sep, pa, c in PLANETS:
        th = np.radians(pa - adi.angles[FRAME])
        r = adi.mas_to_px(sep)
        planets.append((half + r * np.cos(th), half + r * np.sin(th), c))

    def Y(f, off=0.0):
        """A height given as a fraction of the BODY_H layout, as a fraction of the figure (``off`` in inches)."""
        return (f * BODY_H + off) / FIG_H

    def headline(fig):
        fig.text(0.5, 1 - 0.4 / FIG_H, "Self-supervised masked inpainting  ·  what the network cannot reconstruct is the signal",
                 ha="center", va="center", fontsize=14, fontweight="bold", color=TEXT)

    # the whole sequence of channel 1, for the opening scene
    seq = normalizer.transform(adi).cube[0]
    shown = np.linspace(0, seq.shape[0] - 1, INTRO_FRAMES).round().astype(int)

    def show_frame(ax, t):
        ax.imshow(np.where(disc, seq[t], np.nan)[sl], origin="lower", cmap=cmap, vmin=lo[0], vmax=hi[0],
                  interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_facecolor("none")
        ax.set_xlim(-0.5, 2 * half + 0.5), ax.set_ylim(-0.5, 2 * half + 0.5)
        for sp in ax.spines.values():
            sp.set_visible(False)

    def intro(j, closing=False):
        """Opening scene: the input is a sequence in which the speckles stay put and the planet turns."""
        t = shown[j]
        fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=88)
        fig.patch.set_facecolor("white")
        headline(fig)
        off = 0.75  # inches, to centre the scene under the headline
        # the input tensor, drawn as a stack of frames
        side, aspect = 0.2, FIG_W / FIG_H
        for i, tt in enumerate(np.linspace(0, seq.shape[0] - 1, 7).round().astype(int)[::-1]):
            ax = fig.add_axes((0.05 + 0.024 * (6 - i), Y(0.3 + 0.034 * (6 - i), off), side, side * aspect))
            show_frame(ax, tt)
            ax.add_patch(plt.Circle((half, half), r_out, fill=False, color="white", lw=2.2))
        fig.text(0.19, Y(0.2, off), "Input  ·  a sequence of frames of one star\nT frames × 2 wavelength channels\n"
                 "(like the colour channels of an image)", ha="center", va="top", fontsize=12, color="#333",
                 linespacing=1.5)
        # one frame after the other: the speckles stay, the planet turns with the sky
        ax = fig.add_axes((0.5, Y(0.2, off), 0.4, 0.4 * aspect))
        show_frame(ax, t)
        ax.plot([half], [half], marker="*", ms=20, color=STAR, mec="#333", mew=0.8, zorder=5)
        for sep, pa, _ in PLANETS:
            th = np.radians(pa - adi.angles[t])
            r = adi.mas_to_px(sep)
            path = np.radians(pa - adi.angles[shown[: j + 1]])
            ax.plot(half + r * np.cos(path), half + r * np.sin(path), color=RING, lw=1.4, ls=":")
            x, y = half + r * np.cos(th), half + r * np.sin(th)
            ax.add_patch(plt.Circle((x, y), ring, fill=False, color=RING, lw=2.0))
            ax.text(x, y + ring + 1.5, "planet", color="white", ha="center", va="bottom", fontsize=12,
                    fontweight="bold", path_effects=[withStroke(linewidth=2.6, foreground="#222")])
        fig.text(0.7, Y(0.86, off), f"Frame {t + 1} of {seq.shape[0]}  ·  channel 1", ha="center", fontsize=12.5,
                 fontweight="bold", color=TEXT)
        fig.text(0.7, Y(0.83, off), "the speckle noise is tied to the telescope, the planet turns with the sky", ha="center",
                 fontsize=11.5, color="#555")
        note = ("The network learns what is fixed and correlated across frames and channels.\n"
                "The planet is not, so it cannot be reconstructed and stays in the error."
                if closing else "During the night the sky rotates, and the planet with it, while the speckle noise "
                "stays tied to the telescope.\nThe planet is too faint to be seen, the circle shows where it is.")
        fig.text(0.5, Y(0.03, off), note, ha="center", va="bottom", fontsize=12.5, color="#333", linespacing=1.5,
                 fontweight="bold" if closing else "normal")
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        return im

    def thumb(fig, x, y, image, lo_, hi_, hidden=None):
        side = 1.15  # inches
        ax = fig.add_axes((x, y, side / FIG_W, side / FIG_H))
        ax.imshow(np.where(disc, image, np.nan)[sl], origin="lower", cmap=cmap, vmin=lo_, vmax=hi_,
                  interpolation="nearest")
        if hidden is not None:
            over = grey.copy()
            over[..., 3] = 0.93 * hidden[sl]
            ax.imshow(over, origin="lower", interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_xlim(-0.5, 2 * half + 0.5), ax.set_ylim(-0.5, 2 * half + 0.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        return x + side / FIG_W / 2

    spread = ctx[C]
    s_lo, s_hi = np.percentile(spread[sl][field], 1), np.percentile(spread[sl][field], 99.7)

    def inputs_strip(fig, k, end):
        """What the network is given for one channel, and what it returns."""
        y0, y_lab = 7.8 / FIG_H, 7.72 / FIG_H
        fig.text(0.5, 9.17 / FIG_H, "Network input, for each channel  ·  the masked frame, plus the median and spread "
                 "of the frames in which the planet has moved away", ha="center", va="center", fontsize=11.5,
                 color="#444")
        labels = ("masked frame (a)", "median, other frames", "spread, other frames")
        images = ((norm[0], lo[0], hi[0], None if end else masks[k][0]), (ctx[0], lo[0], hi[0], None),
                  (spread, s_lo, s_hi, None))
        xs = (0.15, 0.33, 0.51)
        for i, (x, lab, (im, a, b, hid)) in enumerate(zip(xs, labels, images)):
            xc = thumb(fig, x, y0, im, a, b, hid)
            fig.text(xc, y_lab, lab, ha="center", va="top", fontsize=10.5, color="#555")
            if i < 2:
                fig.text(x + 0.138, y0 + 0.575 / FIG_H, "+", ha="center", va="center", fontsize=22, color="#444")
        yc = y0 + 0.575 / FIG_H
        fig.text(0.66, yc, "→", ha="center", va="center", fontsize=24, color="#444")
        fig.text(0.735, yc, "U-Net", ha="center", va="center", fontsize=14, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.6", fc="#3b4b63", ec="none"))
        fig.text(0.81, yc, "→", ha="center", va="center", fontsize=24, color="#444")
        fig.text(0.84, yc, "the hidden pixels\n(b)", ha="left", va="center", fontsize=11.5, color="#333",
                 linespacing=1.4)

    def picture(k, show_fill, end=False):
        """Pass ``k`` with its mask; ``show_fill`` adds its prediction; ``end`` is the closing picture."""
        mean, res, filled = states[k] if show_fill else (states[k - 1] if k > 0 else (None, None, None))
        fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=88)
        fig.patch.set_facecolor("white")
        inputs_strip(fig, k, end)
        w, gap, left, h, bottoms = 0.26, 0.07, 0.06, Y(0.352), (Y(0.462), Y(0.092))
        titles = (("(a) Input frame, masked", "star + speckle noise + hidden planet"),
                  ("(b) Reconstruction", "only speckle noise"), ("(c) Reconstruction error", "planet revealed"))
        for c, bottom in enumerate(bottoms):
            axes = [fig.add_axes((left + i * (w + gap), bottom, w, h)) for i in range(3)]
            for i, sym in enumerate(("−", "=")):
                fig.text(left + w + gap / 2 + i * (w + gap), bottom + h / 2, sym, ha="center", va="center",
                         fontsize=30, color="#444")
            fig.text(left / 2 - 0.007, bottom + h / 2, f"Channel {c + 1}", ha="center", va="center", rotation=90,
                     fontsize=14, fontweight="bold", color="#333")
            fig.text(left / 2 + 0.013, bottom + h / 2, f"wavelength {WAVELENGTHS[c]} µm ({BANDS[c]})", ha="center", va="center", rotation=90,
                     fontsize=11, color="#666")
            axes[0].imshow(np.where(disc, norm[c], np.nan)[sl], origin="lower", cmap=cmap, vmin=lo[c], vmax=hi[c],
                           interpolation="nearest")
            if not end:
                hidden = masks[k][c][sl]
                over = grey.copy()
                over[..., 3] = 0.93 * hidden
                axes[0].imshow(over, origin="lower", interpolation="nearest")
                axes[0].contour(hidden.astype(float), levels=[0.5], colors=EDGE, linewidths=0.8)
                if show_fill:  # the region just filled in by the network
                    axes[1].contour(hidden.astype(float), levels=[0.5], colors=EDGE, linewidths=0.8, zorder=4)
            for ax in axes[1:]:
                ax.imshow(empty, origin="lower", interpolation="nearest")
            if mean is not None:
                axes[1].imshow(np.where(filled[c] & valid, mean[c], np.nan)[sl], origin="lower", cmap=cmap,
                               vmin=lo[c], vmax=hi[c], interpolation="nearest")
                axes[2].imshow(np.where(filled[c] & valid, res[c], np.nan)[sl], origin="lower", cmap=cmap,
                               vmin=-0.4 * r_hi[c], vmax=r_hi[c], interpolation="nearest")
            if not end:
                for x, y, _ in planets:
                    axes[2].add_patch(plt.Circle((x, y), ring, fill=False, color=RING, lw=1.1, ls="--"))
            for i, ax in enumerate(axes):
                ax.set_xticks([]), ax.set_yticks([])
                ax.set_xlim(-0.5, 2 * half + 0.5), ax.set_ylim(-0.5, 2 * half + 0.5)
                for s in ax.spines.values():
                    s.set_visible(False)
                ax.plot([half], [half], marker="*", ms=16, color=STAR, mec="#333", mew=0.8, zorder=5)
                if c == 0:
                    x0 = left + i * (w + gap) + w / 2
                    fig.text(x0, bottom + h + Y(0.053), titles[i][0], ha="center", fontsize=12.5, fontweight="bold",
                             color=TEXT)
                    fig.text(x0, bottom + h + Y(0.02), titles[i][1], ha="center", fontsize=11.5, color="#555")
            if end:
                for x, y, contrast in planets:
                    axes[2].add_patch(plt.Circle((x, y), ring, fill=False, color=RING, lw=2.0))
                    axes[2].text(x, y + ring + 1.5, "planet", color="white", ha="center", va="bottom", fontsize=12,
                                 fontweight="bold", path_effects=[withStroke(linewidth=2.6, foreground="#222")])
        headline(fig)
        if end:
            note = ("The planet cannot be predicted from its surroundings, so it remains in the reconstruction error.\n"
                    f"Circle: a fake planet {contrast_text(PLANETS[0][2])} times as bright as the star, injected at "
                    f"{PLANETS[0][0] / 1000:.2f}″.")
        else:
            cov = 100.0 * (states[k][2] & valid).sum() / (2 * valid.sum())
            state = (f"{cov:.0f} % of the pixels predicted" if cov < 100 else
                     f"every pixel predicted, {masks[: k + 1].sum(0)[:, valid].mean():.1f} times on average")
            note = f"Pass {k + 1} of {n}  ·  {names[k]}\n{state}"
        fig.text(0.5, 0.012, note, ha="center", va="bottom", fontsize=12, color="#333", linespacing=1.5)
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        return im

    frames, durations = [], []
    for j in range(INTRO_FRAMES):
        frames.append(intro(j)), durations.append(INTRO_MS)
    frames.append(intro(INTRO_FRAMES - 1, closing=True)), durations.append(INTRO_HOLD_MS)
    first = len(frames)
    for k in range(n):
        if k < SLOW:
            frames.append(picture(k, False)), durations.append(SLOW_MS)
            frames.append(picture(k, True)), durations.append(SLOW_MS)
        else:
            frames.append(picture(k, True)), durations.append(FAST_MS)
    durations[-1] = END_MS
    frames.append(picture(n - 1, True, end=True)), durations.append(HOLD_MS)

    sheet = Image.new("RGB", (frames[0].width, 3 * frames[0].height))
    for i, f in enumerate((frames[first - 1], frames[first + 1], frames[-1])):
        sheet.paste(f, (0, i * f.height))
    palette = sheet.quantize(colors=223, method=Image.Quantize.MEDIANCUT)
    greys = [int(v) for v in np.linspace(0, 255, 32) for _ in range(3)]  # the text and the white background
    colours = palette.getpalette()[: 3 * 223] + greys
    palette.putpalette(colours + [0] * (768 - len(colours)))
    tree = cKDTree(np.array(palette.getpalette()[: 3 * 255], dtype=float).reshape(-1, 3))
    q = []
    for f in frames:
        idx = tree.query(np.asarray(f).reshape(-1, 3).astype(float))[1].astype(np.uint8).reshape(f.height, f.width)
        im = Image.fromarray(idx, mode="P")
        im.putpalette(palette.getpalette())
        q.append(im)
    out_path = Path(args.out)
    q[0].save(out_path, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
    print(out_path, f"{out_path.stat().st_size / 1e6:.2f} MB", len(frames), "pictures", n, "passes")


if __name__ == "__main__":
    main()
