"""Animation at the top of the README: SpeckleNet inpaints a real sequence and fainter planets appear as frames add up.

The sequence is a public SPHERE-IRDIS observation in the H2 and H3 bands from the ESO archive, reduced by the SPHERE
Data Center, cropped to 128 px and cleaned with ``Cleaner``. Six fake planets of decreasing contrast are injected in
it with ``evaluation.inject``, away from a faint point-like structure already present in the data at about 270 mas,
which is left untouched and not labelled, and away from the ring of the calibration spots at about 610 mas. The
masked U-Net is a prior trained with ``specklenet train`` on four other SPHERE sequences (three for training, one for
validation) that are not distributed with this repository, on the Mac GPU in ten minutes, with ``band_mode="mixed"``
masks. With ``--ttt`` it is then adapted to the sequence shown (``training.adapt``, all parameters, up to 1200 steps,
stopped by the loss on the held-out half of the frames), which the animation of the README uses; the prior alone
misses the wind-driven halo of this sequence, which none of its training sequences shows.

The animation has two parts. In the first, the network inpaints the first frame of the sequence pass by pass, in
both channels: masks drawn by ``MaskSampler`` with the geometry of the training (annuli hiding half of the field, at
a random radial offset, the same annuli in both channels, independent ones or complementary ones) hide part of the
frame, the network
predicts the hidden pixels from the visible ones and from the context channels of the sequence, and the prediction of
a pixel is the mean over the passes in which it was hidden, until every pixel has been predicted. In the second, the
other frames go by in the order of the observation, each predicted by ``inference.predict_cube`` with stratified
passes, and the panel on the right shows the result so far, the residuals (frame minus prediction) of the frames
processed until then, derotated to align the sky and averaged over time and over the two bands, smoothed at the scale
of the PSF and divided by the noise of its annulus so that the colour reads as a signal-to-noise ratio. The noise
averages down as frames accumulate while the planets add up, so the brighter planets appear first and the fainter
ones later. A planet is labelled with its contrast when its signal-to-noise ratio in the unsmoothed result, measured
with ``vip_hci.metrics.snr``, first exceeds 5.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python docs/make_detection_animation.py --cube SPHERE_FOLDER --run RUN_DIR --ttt \\
        --device mps --cache residuals.npz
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
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from vip_hci.metrics import snr as vip_snr  # noqa: E402
from vip_hci.preproc import cube_derotate  # noqa: E402

from specklenet_core import pipeline  # noqa: E402
from specklenet_core.data.build import load_cube  # noqa: E402
from specklenet_core.data.clean import Cleaner  # noqa: E402
from specklenet_core.data.io import read_npz, write_npz  # noqa: E402
from specklenet_core.evaluation import companion_position, inject  # noqa: E402
from specklenet_core.inference import reduce  # noqa: E402
from specklenet_core.inference.reduce import _context_channels  # noqa: E402
from specklenet_core.masking import MaskSampler  # noqa: E402
from specklenet_core.training import adapt  # noqa: E402
from specklenet_core.training.trainer import sampler_kwargs  # noqa: E402

DOCS = Path(__file__).resolve().parent
OUT = DOCS / "figures" / "detection.gif"
# separation (mas), position angle (deg), contrast; brightest first
PLANETS = [(390, 100, 1.2e-4), (460, 150, 4.5e-5), (530, 250, 2.5e-5), (700, 200, 1.0e-5), (720, 290, 8.0e-6),
           (680, 20, 6.0e-6)]
BANDS = ("H2", "H3")
FOV, K, SEED, DETECT = 128, 20, 0, 5.0
N_PASSES, CANDIDATES, SLOW = 16, 6, 3  # inpainting of the first frame: passes, draws per pass, passes shown slowly
HIDDEN, EDGE, EMPTY, RING, STAR, TEXT = "#8d96a3", "#7fe3ff", "#eef0f3", "#7fe3ff", "#ffd84a", "#222222"
SLOW_MS, FAST_MS, PAUSE_MS, STEP_MS, END_MS, HOLD_MS = 800, 140, 1600, 330, 900, 5000
MODES = {"shared": "same mask in both channels", "independent": "a different mask in each channel",
         "complementary": "complementary masks"}


def fmt(c):
    """``1.2e-05`` as ``1.2 × 10⁻⁵`` in matplotlib's math text."""
    m, e = f"{c:.1e}".split("e")
    m = m.rstrip("0").rstrip(".")
    return rf"${m}\times10^{{{int(e)}}}$" if m != "1" else rf"$10^{{{int(e)}}}$"


def draw_mask(mode, sampler, g):
    """One mask ``(channels, H, W)`` with the geometry the network was trained with (the run's sampler: annuli of
    its width and hidden fraction, at a random radial offset) and the band relation ``mode``."""
    kw = sampler_kwargs(sampler)
    kw.update(band_mode=mode, band_probs=None)
    return MaskSampler(**kw).sample(1, 2, g)[0].numpy()


def compute(cube_path, run_dir, ttt=False, device=None):
    """Clean the sequence, inject the planets, adapt the prior when asked and predict every frame."""
    model, sampler, normalizer, run_cfg = pipeline.load_run(run_dir, device)
    adi = Cleaner(fov_size=FOV, bad_frames=True, bad_pixels=True).run(load_cube(cube_path))
    for sep, pa, c in PLANETS:
        adi = inject(adi, sep, pa, c)
    if ttt:
        model, _ = adapt(model, normalizer.transform(adi), sampler, params="all", steps=1200, lr=1e-4, holdout="half",
                         stop="holdout", eval_every=20, sigma=run_cfg.get("sigma"), fwhm_px=run_cfg.get("fwhm_px"),
                         generator=torch.Generator().manual_seed(SEED), device=device)
    out = reduce(model, adi, normalizer, sampler, K=K, context=pipeline._run_context(run_cfg), device=device,
                 generator=torch.Generator().manual_seed(SEED), snr=False)
    return adi, out, model


def inpaint_first_frame(model, adi, normalizer, sampler, run_cfg):
    """The masks of the first frame and the prediction of the network for each, in normalised units."""
    norm = normalizer.transform(adi)
    ctx = _context_channels(norm, pipeline._run_context(run_cfg))
    x = np.concatenate([norm.cube, ctx], axis=0)
    valid = sampler.valid.numpy()
    g = torch.Generator().manual_seed(SEED)
    modes = list(MODES)
    masks, names, covered = [], [], np.zeros((2,) + valid.shape, bool)
    while len(masks) < N_PASSES or not covered[:, valid].all():
        k = len(masks)
        mode = modes[k % len(modes)]
        draws = [draw_mask(mode, sampler, g) & valid for _ in range(CANDIDATES)]
        m = max(draws, key=lambda c: (c & ~covered).sum())  # of a few draws, the one that hides most new pixels
        if len(masks) >= N_PASSES and not (m & ~covered).any():
            continue
        masks.append(m), names.append(f"annuli, {MODES[mode]}")
        covered |= m
        if len(masks) > 400:
            raise RuntimeError("the coverage could not be completed")
    model = model.to("cpu").eval()
    xb = torch.as_tensor(x[:, 0][None], dtype=torch.float32)
    with torch.no_grad():
        preds = [model.predict_batch(xb, torch.as_tensor(m)[None])[0].float().numpy() for m in masks]
    return norm.cube, np.stack(masks), names, np.stack(preds), valid


def cumulative(adi, res, r_in, r_out, fwhm):
    """Per number of frames ``t``: the mean over the first ``t`` frames and the two bands of the derotated
    residuals, and the same smoothed at the scale of the PSF and divided by the robust noise of each 1-px annulus."""
    der = np.stack([cube_derotate(res[c], adi.angles, imlib="vip-fft", interpolation="lanczos4")
                    for c in range(res.shape[0])]).mean(axis=0)
    cy, cx = adi.center
    yy, xx = np.indices(der.shape[1:])
    r = np.hypot(yy - cy, xx - cx)
    rings = np.round(r).astype(int)
    field = (r >= r_in) & (r < r_out)
    means, maps, running = [], [], np.zeros(der.shape[1:])
    for t in range(der.shape[0]):
        running += der[t]
        mean = running / (t + 1)
        means.append(mean)
        smooth = gaussian_filter(np.where(field, mean, 0.0), fwhm / 2.3548)
        noise = np.zeros_like(smooth)
        for k in np.unique(rings[field]):
            v = smooth[field & (np.abs(r - k) < 2.0)]
            noise[rings == k] = 1.4826 * np.median(np.abs(v - np.median(v)))
        maps.append(np.where(field, smooth / np.maximum(noise, 1e-12), np.nan))
    return np.stack(means), np.stack(maps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ttt", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cache", default=None, help="npz of the predictions, written once and read afterwards")
    args = ap.parse_args()

    model, sampler, normalizer, run_cfg = pipeline.load_run(args.run, "cpu")
    cache = Path(args.cache) if args.cache else None
    if cache is not None and cache.exists() and cache.with_suffix(".pt").exists():
        adi = read_npz(cache.with_suffix(".cube.npz"))
        with np.load(cache) as f:
            out = {k: f[k] for k in ("pred", "residual")}
            out["r_in_px"], out["r_out_px"] = float(f["r_in_px"]), float(f["r_out_px"])
        model.load_state_dict(torch.load(cache.with_suffix(".pt"), map_location="cpu"))
    else:
        adi, out, model = compute(args.cube, args.run, args.ttt, args.device)
        if cache is not None:
            write_npz(adi, cache.with_suffix(".cube.npz"))
            np.savez(cache, pred=out["pred"], residual=out["residual"], r_in_px=out["r_in_px"],
                     r_out_px=out["r_out_px"])
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, cache.with_suffix(".pt"))

    norm, masks, names, preds, valid = inpaint_first_frame(model, adi, normalizer, sampler, run_cfg)
    valid = valid.astype(bool)
    r_in, r_out = out["r_in_px"], out["r_out_px"]
    means, maps = cumulative(adi, out["residual"], r_in, r_out, adi.fwhm)
    T, C, n = adi.n_frames, adi.n_bands, len(masks)
    pos = [companion_position(adi, sep, pa) for sep, pa, _ in PLANETS]
    snr = np.array([[vip_snr(means[t], (x, y), adi.fwhm) for (y, x) in pos] for t in range(T)])
    first = [int(np.argmax(snr[:, i] > DETECT)) if (snr[:, i] > DETECT).any() else None for i in range(len(PLANETS))]
    print("final S/N", np.round(snr[-1], 1), "first detection at frame", [None if f is None else f + 1 for f in first])

    # the first frame, pass by pass: running mean of the prediction over the passes that hid each pixel
    raw0 = adi.cube[:, 0]
    sums, counts, states = np.zeros(norm[:, 0].shape), np.zeros(norm[:, 0].shape, int), []
    for k in range(n):
        sums += preds[k] * masks[k]
        counts += masks[k]
        filled = counts > 0
        mean = np.where(filled, sums / np.maximum(counts, 1), np.nan)
        res = np.where(filled, raw0 - normalizer.inverse(np.nan_to_num(mean)), np.nan)
        states.append((mean, res, filled))
    # the other frames, predicted with stratified passes, in normalised units for the display
    pred_norm = normalizer.transform(adi.with_cube(out["pred"])).cube

    cy, cx = adi.center
    half = int(np.ceil(r_out)) + 1
    sl = (slice(int(cy) - half, int(cy) + half + 1), slice(int(cx) - half, int(cx) + half + 1))
    yy, xx = np.indices(valid.shape)
    rad = np.hypot(yy - cy, xx - cx)
    disc = (rad < r_out)
    field = valid[sl]
    lo = [np.percentile(norm[c][:, sl[0], sl[1]][:, field], 1) for c in range(C)]
    hi = [np.percentile(norm[c][:, sl[0], sl[1]][:, field], 99.7) for c in range(C)]
    r_hi = [np.percentile(np.abs(out["residual"][c][:, sl[0], sl[1]][:, field]), 99.3) for c in range(C)]
    vmax = max(float(np.nanpercentile(maps[-1], 99.9)), 8.0)
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad((1, 1, 1, 0))
    empty = np.zeros(field.shape + (4,))
    empty[..., :3], empty[..., 3] = to_rgb(EMPTY), disc[sl]
    grey = np.zeros(field.shape + (4,))
    grey[..., :3] = to_rgb(HIDDEN)
    ring = 1.8 * adi.fwhm

    def big_panel(fig, t):
        """The result after ``t + 1`` frames, or the empty disc while the first frame is inpainted (``t < 0``)."""
        ax = fig.add_axes((0.655, 0.16, 0.27, 0.27 * 14.5 / 7.0))
        ax.imshow(empty, origin="lower", interpolation="nearest")
        n_det = 0
        if t >= 0:
            ax.imshow(maps[t][sl], origin="lower", cmap=cmap, vmin=-3, vmax=vmax, interpolation="nearest")
            for i, (p, (_, _, c)) in enumerate(zip(pos, PLANETS)):
                seen = first[i] is not None and t >= first[i]
                n_det += seen
                x, y = p[1] - (cx - half), p[0] - (cy - half)
                ax.add_patch(plt.Circle((x, y), ring, fill=False, color=RING, lw=2.2 if seen else 1.0,
                                        ls="-" if seen else (0, (3, 3)), alpha=1.0 if seen else 0.55))
                if seen:
                    dy = ring + 1.5 if y < 2 * half - 12 else -(ring + 1.5)
                    ax.text(x, y + dy, fmt(c), color="white", ha="center", va="bottom" if dy > 0 else "top",
                            fontsize=13, path_effects=[withStroke(linewidth=2.8, foreground="#222")])
            title = f"(d) Result after {t + 1} frame{'s' if t else ''}"
        else:
            ax.text(half, half - 14, "builds up from the\nresiduals of all frames", ha="center", va="top",
                    fontsize=11, color="#777", linespacing=1.4)
            title = "(d) Result"
        ax.plot([half], [half], marker="*", ms=18, color=STAR, mec="#333", mew=0.8, zorder=5)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_xlim(-0.5, 2 * half + 0.5), ax.set_ylim(-0.5, 2 * half + 0.5)
        for s in ax.spines.values():
            s.set_visible(False)
        x0 = 0.655 + 0.135
        fig.text(x0, 0.93, title, ha="center", fontsize=13, fontweight="bold", color=TEXT)
        fig.text(x0, 0.895, "residuals rotated to align the sky and averaged", ha="center", fontsize=11, color="#555")
        cax = fig.add_axes((0.935, 0.24, 0.009, 0.42))
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-3, vmax), cmap=cmap), cax=cax)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8.5, length=0)
        cb.set_label("signal-to-noise ratio", fontsize=9.5, color="#444")
        fig.text(x0, 0.085, f"{n_det} of {len(PLANETS)} planets detected" if t >= 0 else "",
                 ha="center", fontsize=13, fontweight="bold", color=TEXT)
        fig.text(x0, 0.05, "labelled with their contrast to the star once S/N > 5" if t >= 0 else "",
                 ha="center", fontsize=9.5, color="#777")

    def picture(frame, k=None, show_fill=True, end=False):
        """Frame ``frame``; during the inpainting of the first frame, pass ``k`` with its mask."""
        fig = plt.figure(figsize=(14.5, 7.0), dpi=80)
        fig.patch.set_facecolor("white")
        w, gap, left, h, bottoms = 0.165, 0.04, 0.05, 0.34, (0.5, 0.11)
        titles = (("(a) Telescope observation", "speckles + hidden planets"),
                  ("(b) Neural network prediction", "only the speckles"), ("(c) Residual", "observation − prediction"))
        inpainting = k is not None
        if inpainting:
            mean, res, filled = states[k] if show_fill else (states[k - 1] if k > 0 else (None, None, None))
        for c, bottom in enumerate(bottoms):
            axes = [fig.add_axes((left + i * (w + gap), bottom, w, h)) for i in range(3)]
            for i, sym in enumerate(("−", "=")):
                fig.text(left + w + gap / 2 + i * (w + gap), bottom + h / 2, sym, ha="center", va="center",
                         fontsize=26, color="#444")
            fig.text(left / 2 - 0.006, bottom + h / 2, f"Channel {c + 1}", ha="center", va="center", rotation=90,
                     fontsize=13, fontweight="bold", color="#333")
            fig.text(left / 2 + 0.011, bottom + h / 2, f"{BANDS[c]} band", ha="center", va="center", rotation=90,
                     fontsize=10.5, color="#666")
            axes[0].imshow(np.where(disc, norm[c, frame], np.nan)[sl], origin="lower", cmap=cmap, vmin=lo[c],
                           vmax=hi[c], interpolation="nearest")
            for ax in axes[1:]:
                ax.imshow(empty, origin="lower", interpolation="nearest")
            if inpainting:
                hidden = masks[k][c][sl]
                over = grey.copy()
                over[..., 3] = 0.93 * hidden
                axes[0].imshow(over, origin="lower", interpolation="nearest")
                axes[0].contour(hidden.astype(float), levels=[0.5], colors=EDGE, linewidths=0.8)
                if mean is not None:
                    axes[1].imshow(np.where(filled[c] & valid, mean[c], np.nan)[sl], origin="lower", cmap=cmap,
                                   vmin=lo[c], vmax=hi[c], interpolation="nearest")
                    axes[2].imshow(np.where(filled[c] & valid, res[c], np.nan)[sl], origin="lower", cmap=cmap,
                                   vmin=-0.4 * r_hi[c], vmax=r_hi[c], interpolation="nearest")
            else:
                axes[1].imshow(np.where(valid, pred_norm[c, frame], np.nan)[sl], origin="lower", cmap=cmap,
                               vmin=lo[c], vmax=hi[c], interpolation="nearest")
                axes[2].imshow(np.where(valid, out["residual"][c, frame], np.nan)[sl], origin="lower", cmap=cmap,
                               vmin=-0.4 * r_hi[c], vmax=r_hi[c], interpolation="nearest")
            for i, ax in enumerate(axes):
                ax.set_xticks([]), ax.set_yticks([])
                ax.set_xlim(-0.5, 2 * half + 0.5), ax.set_ylim(-0.5, 2 * half + 0.5)
                for s in ax.spines.values():
                    s.set_visible(False)
                ax.plot([half], [half], marker="*", ms=13, color=STAR, mec="#333", mew=0.7, zorder=5)
                if c == 0:
                    x0 = left + i * (w + gap) + w / 2
                    fig.text(x0, bottom + h + 0.075, titles[i][0], ha="center", fontsize=12.5, fontweight="bold",
                             color=TEXT)
                    fig.text(x0, bottom + h + 0.04, titles[i][1], ha="center", fontsize=11, color="#555")
        big_panel(fig, -1 if inpainting else frame)

        if end:
            note = "Fainter planets appear as more frames are added, first far from the star where the noise is lower."
        elif inpainting:
            cov = 100.0 * (states[k][2] & valid).sum() / (2 * valid.sum())
            state = (f"{cov:.0f} % of the pixels predicted" if cov < 100 else
                     f"every pixel predicted, {masks[: k + 1].sum(0)[:, valid].mean():.1f} times on average")
            note = f"Frame 1 of {T}  ·  mask {k + 1} of {n}  ·  {names[k]}\n{state}"
        else:
            note = (f"Frame {frame + 1} of {T}  ·  sky rotated by {abs(adi.angles[frame] - adi.angles[0]):.0f}"
                    f"° since the first frame\nevery frame is predicted the same way, from masks that cover it")
        fig.text(0.31, 0.012, note, ha="center", va="bottom", fontsize=11.5, color="#333", linespacing=1.5)
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        return im

    frames, durations = [], []
    for k in range(n):
        if k < SLOW:
            frames.append(picture(0, k, show_fill=False)), durations.append(SLOW_MS)
            frames.append(picture(0, k)), durations.append(SLOW_MS)
        else:
            frames.append(picture(0, k)), durations.append(FAST_MS)
    durations[-1] = PAUSE_MS
    for t in range(T):
        frames.append(picture(t)), durations.append(PAUSE_MS if t == 0 else STEP_MS)
    durations[-1] = END_MS
    frames.append(picture(T - 1, end=True)), durations.append(HOLD_MS)

    sheet = Image.new("RGB", (frames[0].width, 3 * frames[0].height))
    for i, f in enumerate((frames[1], frames[n + 2 * SLOW + T // 2], frames[-1])):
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
