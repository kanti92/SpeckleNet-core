"""Animation at the top of the README: how SpeckleNet models the speckles of one frame, by inpainting.

Everything in it comes from the package. The masked U-Net is trained on the synthetic sequences without planets
of the notebook ``notebooks/01_end_to_end_synthetic.ipynb``, which must have been executed first (it writes
``notebooks/demo_run``), with the configuration of the notebook in which the masks of the two channels are drawn
the same, independently or in complementary regions with equal probability::

    specklenet train --config demo_run/config_mixed.json    # from the notebook folder

``config_mixed.json`` is the ``config.json`` of the notebook with ``mask.band_mode = "mixed"``,
``mask.band_probs = {"shared": 1, "independent": 1, "complementary": 1}`` and ``run_dir = "demo_run/run_mixed"``. It is applied here to a new synthetic sequence, generated with the
same settings, in which a planet of contrast 1e-4 at 350 mas was injected. The planet is brighter than in the
notebook so that it can be seen in the residual of a single frame. The two channels of the synthetic sequences, whose
speckle fields differ by a 6 % change of scale, stand for the H2 and H3 bands. Nothing is drawn by hand.

The masks are drawn by ``MaskSampler``, with a shape that changes at every pass (annuli, arcs, wedges, square patches
and unions of two of them), a size, number and hidden fraction drawn at random, and a relation between the two
channels that also changes (the same region, independent regions, complementary regions). At every pass the network predicts the hidden pixels from the
visible ones and from the context channels of the sequence, and the prediction of a pixel is the mean over the
passes in which it was hidden. Of a few masks drawn at every pass, the one that hides the most pixels not predicted
yet is kept, so that the whole field is covered early and the later passes refine the average.

    python docs/make_inpainting_animation.py
"""

import os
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
from specklenet_core.config import load_config  # noqa: E402
from specklenet_core.data.io import write_npz  # noqa: E402
from specklenet_core.inference.reduce import _context_channels  # noqa: E402
from specklenet_core.masking import MaskSampler  # noqa: E402
from specklenet_core.synthetic import make_synthetic_cube  # noqa: E402

DOCS = Path(__file__).resolve().parent
NOTEBOOKS = DOCS.parent / "notebooks"
OUT = DOCS / "figures" / "inpainting.gif"
WORK = NOTEBOOKS / "demo_run" / "animation"
SYN = dict(star_counts=1e8, speckle_level=0.03, modulation=0.3)  # the settings of the notebook
PLANET = (350.0, 60.0, 1e-4)  # separation (mas), position angle (deg), contrast
BANDS, FRAME, SEED = ("H2", "H3"), 0, 101  # the two synthetic channels, 6 % apart in wavelength like H2 and H3
RUN = "run_mixed"
N_PASSES = 80  # passes drawn before the coverage is completed
CANDIDATES = 6  # draws per pass, the one that adds the most new pixels is kept
SLOW = 3  # the first passes are shown in two steps, the mask and then the prediction
HIDDEN, EDGE, EMPTY, MARK, STAR = "#8d96a3", "#7fe3ff", "#eef0f3", "#7fe3ff", "#ffd84a"
SLOW_MS, FAST_MS, END_MS, HOLD_MS = 800, 150, 900, 4500


SHAPES = ("annuli", "arcs", "wedges", "patches", "annuli + wedges", "arcs + patches")
MODES = {"shared": "same mask in both channels", "independent": "a different mask in each channel",
         "complementary": "complementary masks"}


def draw_mask(kind, mode, size, r_in, r_out, g):
    """One mask ``(channels, H, W)`` of ``kind`` and band ``mode``, with its size, number and fraction drawn at
    random, from ``MaskSampler``; a union of two kinds is the union of one mask of each."""
    if " + " in kind:
        a, b = kind.split(" + ")
        return draw_mask(a, mode, size, r_in, r_out, g) | draw_mask(b, mode, size, r_in, r_out, g)
    u = lambda a, b: float(a + (b - a) * torch.rand(1, generator=g))  # noqa: E731
    n = lambda a, b: int(torch.randint(a, b + 1, (1,), generator=g))  # noqa: E731
    common = dict(band_mode=mode, r_in_px=r_in, r_out_px=r_out)
    if kind == "annuli":
        s = MaskSampler(size, shape="annulus", width_px=u(3, 10), ratio=u(0.08, 0.18), gap_px=4, **common)
    elif kind == "arcs":
        s = MaskSampler(size, shape="arc", width_px=u(3, 9), ratio=u(0.25, 0.45), gap_px=2, arc=u(0.08, 0.22),
                        n_arcs=n(1, 2), **common)
    elif kind == "wedges":
        s = MaskSampler(size, shape="wedge", arc=u(0.025, 0.07), n_arcs=n(1, 4), **common)
    else:
        s = MaskSampler(size, shape="grid", patch_px=n(5, 16), ratio=u(0.05, 0.12), **common)
    return s.sample(1, 2, g)[0].numpy()


def compute():
    """Generate the sequence, draw the masks and run the network pass by pass on one frame."""
    os.chdir(NOTEBOOKS)  # the paths of the run are relative to the notebook folder
    root = Path("demo_run")
    WORK.mkdir(parents=True, exist_ok=True)
    model, sampler, normalizer, run_cfg = pipeline.load_run(root / RUN)
    path = WORK / "planet_bright.npz"
    write_npz(make_synthetic_cube(seed=SEED, companions=[PLANET], name="planet_bright", **SYN), path)
    adi = pipeline.prepare_cube(load_config(root / "config.json"), path, normalizer)[0]
    norm = normalizer.transform(adi)
    ctx = _context_channels(norm, pipeline._run_context(run_cfg))
    x = np.concatenate([norm.cube, ctx], axis=0)
    valid = sampler.valid.numpy()

    g = torch.Generator().manual_seed(0)
    modes = list(MODES)
    masks, names, covered = [], [], np.zeros((2,) + valid.shape, bool)
    while len(masks) < N_PASSES or not covered[:, valid].all():
        k = len(masks)
        kind, mode = SHAPES[k % len(SHAPES)], modes[(k + k // len(SHAPES)) % len(modes)]  # every pairing occurs
        # of a few draws of this shape and mode, the one that hides the most pixels never predicted so far
        draws = [draw_mask(kind, mode, adi.size, sampler.r_in, sampler.r_out, g) & valid for _ in range(CANDIDATES)]
        m = max(draws, key=lambda c: (c & ~covered).sum())
        if len(masks) >= N_PASSES and not (m & ~covered).any():  # completing the coverage
            continue
        masks.append(m), names.append(f"{kind}, {MODES[mode]}")
        covered |= m
        if len(masks) > 400:
            raise RuntimeError("the coverage could not be completed")

    xb = torch.as_tensor(x[:, FRAME][None], dtype=torch.float32)
    preds = []
    with torch.no_grad():
        for m in masks:
            preds.append(model.predict_batch(xb, torch.as_tensor(m)[None])[0].float().numpy())
    cy, cx = adi.center
    return dict(raw=adi.cube[:, FRAME], norm=norm.cube[:, FRAME], masks=np.stack(masks),
                names=names, preds=np.stack(preds), valid=valid, angle=float(adi.angles[FRAME]),
                center=(cy, cx), fwhm=float(adi.fwhm), sep_px=float(adi.mas_to_px(PLANET[0])),
                r_out=float(sampler.r_out), normalizer=normalizer)


def main():
    d = compute()
    normalizer = d["normalizer"]
    cy, cx = d["center"]
    half = int(np.ceil(d["r_out"])) + 1
    sl = (slice(int(cy) - half, int(cy) + half + 1), slice(int(cx) - half, int(cx) + half + 1))
    valid, norm, raw = d["valid"].astype(bool), d["norm"], d["raw"]
    masks, preds, names = d["masks"].astype(bool), d["preds"], d["names"]
    n = len(masks)

    C = len(BANDS)
    # running mean of the prediction over the passes in which each pixel was hidden, and its residual
    sums, counts, states = np.zeros(norm.shape), np.zeros(norm.shape, int), []
    for k in range(n):
        sums += preds[k] * masks[k]
        counts += masks[k]
        filled = counts > 0
        mean = np.where(filled, sums / np.maximum(counts, 1), np.nan)
        res = np.where(filled, raw - normalizer.inverse(np.nan_to_num(mean)), np.nan)
        states.append((mean, res, filled))

    lo = [np.percentile(norm[c][sl][valid[sl]], 1) for c in range(C)]
    hi = [np.percentile(norm[c][sl][valid[sl]], 99.7) for c in range(C)]
    r_hi = [np.nanpercentile(np.abs(states[-1][1][c][valid]), 99.6) for c in range(C)]
    th = np.radians(PLANET[1] - d["angle"])
    planet = (half + d["sep_px"] * np.cos(th), half + d["sep_px"] * np.sin(th))
    ring = 1.7 * d["fwhm"]

    yy, xx = np.indices(valid.shape)
    disc = valid | (np.hypot(yy - cy, xx - cx) < d["r_out"] / 2)  # the frame is shown out to the edge of the working field
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad((1, 1, 1, 0))
    field = valid[sl]
    empty = np.zeros(field.shape + (4,))
    empty[..., :3], empty[..., 3] = to_rgb(EMPTY), field
    grey = np.zeros(field.shape + (4,))
    grey[..., :3] = to_rgb(HIDDEN)

    def picture(k, show_fill, end=False):
        """Pass ``k`` with its mask; ``show_fill`` adds its prediction; ``end`` is the closing picture."""
        mean, res, filled = states[k] if show_fill else (states[k - 1] if k > 0 else (None, None, None))
        fig = plt.figure(figsize=(12.0, 7.6), dpi=88)
        fig.patch.set_facecolor("white")
        w, gap, left, h, bottoms = 0.26, 0.07, 0.06, 0.385, (0.505, 0.1)
        titles = (("(a) Telescope observation of a star", "instrumental noise + hidden planet"),
                  ("(b) Deep neural network prediction", "only instrumental noise"), ("(c) Residual", ""))
        for c, bottom in enumerate(bottoms):
            axes = [fig.add_axes((left + i * (w + gap), bottom, w, h)) for i in range(3)]
            for i, sym in enumerate(("\u2212", "=")):
                fig.text(left + w + gap / 2 + i * (w + gap), bottom + h / 2, sym, ha="center", va="center",
                         fontsize=30, color="#444")
            fig.text(left / 2 - 0.007, bottom + h / 2, f"Channel {c + 1}", ha="center", va="center", rotation=90,
                     fontsize=14, fontweight="bold", color="#333")
            fig.text(left / 2 + 0.013, bottom + h / 2, f"{BANDS[c]} band", ha="center", va="center", rotation=90,
                     fontsize=11, color="#666")

            axes[0].imshow(np.where(disc, norm[c], np.nan)[sl], origin="lower", cmap=cmap, vmin=lo[c],
                           vmax=hi[c], interpolation="nearest")
            if not end:
                hidden = masks[k][c][sl]
                over = grey.copy()
                over[..., 3] = 0.93 * hidden
                axes[0].imshow(over, origin="lower", interpolation="nearest")
                axes[0].contour(hidden.astype(float), levels=[0.5], colors=EDGE, linewidths=0.8)
            for ax in axes[1:]:
                ax.imshow(empty, origin="lower", interpolation="nearest")
            if mean is not None:
                axes[1].imshow(np.where(filled[c] & valid, mean[c], np.nan)[sl], origin="lower", cmap=cmap,
                               vmin=lo[c], vmax=hi[c], interpolation="nearest")
                axes[2].imshow(np.where(filled[c] & valid, res[c], np.nan)[sl], origin="lower", cmap=cmap,
                               vmin=-0.4 * r_hi[c], vmax=r_hi[c], interpolation="nearest")

            for i, ax in enumerate(axes):
                ax.set_xticks([]), ax.set_yticks([])
                ax.set_xlim(-0.5, 2 * half + 0.5), ax.set_ylim(-0.5, 2 * half + 0.5)
                if c == 0:
                    x0 = left + i * (w + gap) + w / 2
                    fig.text(x0, bottom + h + 0.058, titles[i][0], ha="center", fontsize=12.5, fontweight="bold",
                             color="#222")
                    fig.text(x0, bottom + h + 0.022, titles[i][1], ha="center", fontsize=11.5, color="#555")
                for s in ax.spines.values():
                    s.set_visible(False)
                solid = end and i == 2
                ax.add_patch(plt.Circle(planet, ring, fill=False, color=MARK, lw=2.0 if solid else 1.2,
                                        ls="-" if solid else "--"))
            # the star, hidden by the coronagraph at the centre of every image
            for ax in axes:
                ax.plot([half], [half], marker="*", ms=17, color=STAR, mec="#333", mew=0.8, zorder=5)
            axes[0].text(half, half - 9.5, "star", color="white", ha="center", va="top", fontsize=11.5,
                         fontweight="bold", zorder=5, path_effects=[withStroke(linewidth=2.5, foreground="#222")])
            if end:
                axes[2].text(planet[0], planet[1] + ring + 2.5, "planet", color="white", ha="center", va="bottom",
                             fontsize=12, fontweight="bold")
        if end:
            note = "The planet cannot be predicted from its surroundings, so it remains in the residual."
        else:
            cov = 100.0 * (states[k][2] & valid).sum() / (2 * valid.sum())
            if cov < 100:
                state = f"{cov:.0f} % of the pixels predicted"
            else:
                state = f"every pixel predicted, {masks[: k + 1].sum(0)[:, valid].mean():.1f} times on average"
            note = f"Mask {k + 1} of {n}  \u00b7  {names[k]}\n{state}"
        fig.text(0.5, 0.012, note, ha="center", va="bottom", fontsize=12, color="#333", linespacing=1.5)
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        return im

    frames, durations = [], []
    for k in range(n):
        if k < SLOW:
            frames.append(picture(k, False)), durations.append(SLOW_MS)
            frames.append(picture(k, True)), durations.append(SLOW_MS)
        else:
            frames.append(picture(k, True)), durations.append(FAST_MS)
    durations[-1] = END_MS
    frames.append(picture(n - 1, True, end=True)), durations.append(HOLD_MS)

    sheet = Image.new("RGB", (frames[0].width, 3 * frames[0].height))
    for i, f in enumerate((frames[1], frames[len(frames) // 2], frames[-1])):
        sheet.paste(f, (0, i * f.height))
    palette = sheet.quantize(colors=223, method=Image.Quantize.MEDIANCUT)
    greys = [int(v) for v in np.linspace(0, 255, 32) for _ in range(3)]  # the text and the white background
    colours = palette.getpalette()[: 3 * 223] + greys
    palette.putpalette(colours + [0] * (768 - len(colours)))
    table = np.array(palette.getpalette()[: 3 * 255], dtype=float).reshape(-1, 3)
    tree = cKDTree(table)  # exact nearest colour (the lookup of PIL rounds colours and strays on text)
    q = []
    for f in frames:
        rgb = np.asarray(f).reshape(-1, 3).astype(float)
        idx = tree.query(rgb)[1].astype(np.uint8).reshape(f.height, f.width)
        im = Image.fromarray(idx, mode="P")
        im.putpalette(palette.getpalette())
        q.append(im)
    q[0].save(OUT, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
    print(OUT, f"{OUT.stat().st_size / 1e6:.2f} MB", len(frames), "pictures", n, "passes")


if __name__ == "__main__":
    main()
