"""Animation at the top of the README: planets of decreasing brightness appear as SpeckleNet processes a real sequence.

The sequence is a public SPHERE-IRDIS observation in the H2 and H3 bands from the ESO archive, reduced by the SPHERE
Data Center, cropped to 128 px and cleaned with ``Cleaner``. Six fake planets of decreasing contrast are injected in
it with ``evaluation.inject``, away from a faint point-like structure already present in the data at about 270 mas,
which is left untouched and not labelled, and away from the ring of the calibration spots at about 610 mas. The
masked U-Net is a prior trained with ``specklenet train`` on four other SPHERE sequences (three for training, one for
validation) that are not distributed with this repository, on the Mac GPU in ten minutes, with ``band_mode="mixed"``
masks. With ``--ttt`` it is then adapted to the sequence shown (``training.adapt``, all parameters, up to 1200 steps,
stopped by the loss on the held-out half of the frames), which the animation of the README uses; the prior alone
misses the wind-driven halo of this sequence, which none of its training sequences shows. The prediction of every
frame comes from ``inference.predict_cube`` with stratified passes, and the residual of every frame is the frame
minus the prediction.

The animation goes through the frames in the order of the observation. For each one it shows the frame, its
prediction and its residual, and the result so far, the residuals of the frames processed until then derotated to
align the sky and averaged over time and over the two bands, divided by the noise of its annulus so that the colour
reads as a signal-to-noise ratio. The noise of the residuals averages down as frames accumulate while the planets
add up, so the brighter planets appear first and the fainter ones later. A planet is labelled with its contrast when
its signal-to-noise ratio in the result, measured with ``vip_hci.metrics.snr``, exceeds 5.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python docs/make_detection_animation.py --cube SPHERE_FOLDER --run RUN_DIR --ttt \
        --device mps --cache residuals.npz
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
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
from specklenet_core.training import adapt  # noqa: E402

DOCS = Path(__file__).resolve().parent
OUT = DOCS / "figures" / "detection.gif"
# separation (mas), position angle (deg), contrast; brightest first
PLANETS = [(390, 100, 1.2e-4), (460, 150, 4.5e-5), (530, 250, 2.5e-5), (700, 200, 1.0e-5), (720, 290, 8.0e-6),
           (680, 20, 6.0e-6)]
FOV, K, SEED, DETECT = 128, 20, 0, 5.0
RING, STAR, TEXT = "#7fe3ff", "#ffd84a", "#222222"
STEP_MS, END_MS, HOLD_MS = 330, 900, 5000


def fmt(c):
    """``1.2e-05`` as ``1.2 × 10⁻⁵`` in matplotlib's math text."""
    m, e = f"{c:.1e}".split("e")
    m = m.rstrip("0").rstrip(".")
    return rf"${m}\times10^{{{int(e)}}}$" if m != "1" else rf"$10^{{{int(e)}}}$"


def compute(cube_path, run_dir, ttt=False, device=None):
    """Clean the sequence, inject the planets, predict every frame and return the residuals."""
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
    return adi, out, sampler


def cumulative(adi, res, r_in, r_out, fwhm):
    """Per number of frames ``t``: the mean over the first ``t`` frames and the two bands of the derotated
    residuals, and the same divided by the robust noise of each 1-px annulus."""
    der = np.stack([cube_derotate(res[c], adi.angles, imlib="vip-fft", interpolation="lanczos4")
                    for c in range(res.shape[0])])
    der = der.mean(axis=0)  # the two bands
    cy, cx = adi.center
    yy, xx = np.indices(der.shape[1:])
    r = np.hypot(yy - cy, xx - cx)
    rings = np.round(r).astype(int)
    field = (r >= r_in) & (r < r_out)
    means, maps = [], []
    running = np.zeros(der.shape[1:])
    for t in range(der.shape[0]):
        running += der[t]
        mean = running / (t + 1)
        means.append(mean)
        # the map shown is smoothed at the scale of the PSF, the usual way to read a final image by eye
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
    ap.add_argument("--cache", default=None, help="npz holding the residuals, written once and read afterwards")
    args = ap.parse_args()

    if args.cache and Path(args.cache).exists():
        adi = read_npz(Path(args.cache).with_suffix(".cube.npz"))
        with np.load(args.cache) as f:
            out = {k: f[k] for k in ("pred", "residual")}
            out["r_in_px"], out["r_out_px"] = float(f["r_in_px"]), float(f["r_out_px"])
    else:
        adi, out, _ = compute(args.cube, args.run, args.ttt, args.device)
        if args.cache:
            write_npz(adi, Path(args.cache).with_suffix(".cube.npz"))
            np.savez(args.cache, pred=out["pred"], residual=out["residual"], r_in_px=out["r_in_px"],
                     r_out_px=out["r_out_px"])
    r_in, r_out = out["r_in_px"], out["r_out_px"]
    means, maps = cumulative(adi, out["residual"], r_in, r_out, adi.fwhm)
    T = adi.n_frames
    pos = [companion_position(adi, sep, pa) for sep, pa, _ in PLANETS]
    snr = np.array([[vip_snr(means[t], (x, y), adi.fwhm) for (y, x) in pos] for t in range(T)])
    first = [int(np.argmax(snr[:, i] > DETECT)) if (snr[:, i] > DETECT).any() else None for i in range(len(PLANETS))]
    print("final S/N", np.round(snr[-1], 1), "first detection at frame", [None if f is None else f + 1 for f in first])

    cy, cx = adi.center
    half = int(np.ceil(r_out)) + 1
    sl = (slice(int(cy) - half, int(cy) + half + 1), slice(int(cx) - half, int(cx) + half + 1))
    yy, xx = np.indices(adi.cube.shape[-2:])
    field = (np.hypot(yy - cy, xx - cx) < r_out)[sl]
    raw, pred, res = adi.cube[0], out["pred"][0], out["residual"][0]
    work = (np.hypot(yy - cy, xx - cx) >= r_in)[sl] & field
    soft = np.percentile(raw[:, sl[0], sl[1]][:, work], 50)  # the asinh stretch is linear below the median level
    raw, pred = np.arcsinh(raw / soft), np.arcsinh(np.where(pred != 0, pred, 0.0) / soft)
    lo, hi = np.percentile(raw[:, sl[0], sl[1]][:, field], (1, 99.8))
    rr = np.percentile(np.abs(res[:, sl[0], sl[1]][:, work]), 99.0)
    vmax = max(float(np.nanpercentile(maps[-1], 99.9)), 8.0)
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad((1, 1, 1, 0))
    ring = 1.8 * adi.fwhm

    def shift(p):
        return p[1] - (cx - half), p[0] - (cy - half)

    def picture(t, end=False):
        fig = plt.figure(figsize=(12.0, 6.6), dpi=88)
        fig.patch.set_facecolor("white")
        small = [fig.add_axes((0.035, 0.66 - 0.29 * i, 0.22, 0.24)) for i in range(3)]
        big = fig.add_axes((0.33, 0.12, 0.47, 0.76))
        ang = adi.angles[t]
        panels = ((raw[t], dict(vmin=lo, vmax=hi), "Frame", "star light, speckles and planets"),
                  (pred[t], dict(vmin=lo, vmax=hi), "Prediction", "only the speckles"),
                  (res[t], dict(vmin=-0.4 * rr, vmax=rr), "Residual", "frame minus prediction"))
        for ax, (img, kw, title, sub) in zip(small, panels):
            ax.imshow(np.where(field, img[sl], np.nan), origin="lower", cmap=cmap, interpolation="nearest", **kw)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.text(-0.04, 0.5, title, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=11.5,
                    fontweight="bold", color=TEXT)
            ax.text(1.03, 0.5, sub, transform=ax.transAxes, rotation=90, ha="left", va="center", fontsize=9,
                    color="#666")
            ax.plot([half], [half], marker="*", ms=10, color=STAR, mec="#333", mew=0.6)
        fig.text(0.145, 0.935, f"Frame {t + 1} of {T}", ha="center", fontsize=12.5, fontweight="bold", color=TEXT)
        fig.text(0.145, 0.905, f"sky rotated by {abs(ang - adi.angles[0]):.0f}°", ha="center", fontsize=10,
                 color="#666")
        for ax, sym, yv in ((small[0], "−", 0.585), (small[1], "=", 0.295)):
            fig.text(0.145, yv, sym, ha="center", va="center", fontsize=18, color="#444")

        big.imshow(maps[t][sl], origin="lower", cmap=cmap, vmin=-3, vmax=vmax, interpolation="nearest")
        big.set_xticks([]), big.set_yticks([])
        for s in big.spines.values():
            s.set_visible(False)
        big.plot([half], [half], marker="*", ms=18, color=STAR, mec="#333", mew=0.8)
        n_det = 0
        for i, (p, (_, _, c)) in enumerate(zip(pos, PLANETS)):
            seen = first[i] is not None and t >= first[i]
            n_det += seen
            x, y = shift(p)
            big.add_patch(plt.Circle((x, y), ring, fill=False, color=RING, lw=2.2 if seen else 1.0,
                                     ls="-" if seen else (0, (3, 3)), alpha=1.0 if seen else 0.55))
            if seen:
                dy = ring + 1.5 if y < 2 * half - 12 else -(ring + 1.5)
                big.text(x, y + dy, fmt(c), color="white", ha="center", va="bottom" if dy > 0 else "top",
                         fontsize=12, fontweight="bold", path_effects=[withStroke(linewidth=2.6, foreground="#222")])
        fig.text(0.565, 0.935, f"Result after {t + 1} frame{'s' if t else ''}", ha="center", fontsize=14,
                 fontweight="bold", color=TEXT)
        fig.text(0.565, 0.902, "residuals derotated and averaged, H2 and H3 bands", ha="center", fontsize=10.5,
                 color="#666")
        cax = fig.add_axes((0.81, 0.2, 0.012, 0.6))
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-3, vmax), cmap=cmap), cax=cax)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=9, length=0)
        cb.set_label("signal-to-noise ratio", fontsize=10, color="#444")

        fig.text(0.915, 0.62, f"{n_det} of {len(PLANETS)}", ha="center", fontsize=22, fontweight="bold", color=TEXT)
        fig.text(0.915, 0.57, "planets\ndetected", ha="center", va="top", fontsize=11, color="#555", linespacing=1.3)
        fig.text(0.915, 0.42, "labelled with their\ncontrast to the star\nonce S/N > 5", ha="center", va="top",
                 fontsize=9, color="#888", linespacing=1.4)
        note = ("Fainter planets appear as more frames are added, first far from the star where the noise is lower."
                if end else "Real SPHERE sequence with six injected planets. The network never saw this sequence.")
        fig.text(0.5, 0.03, note, ha="center", fontsize=11, color="#333")
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        return im

    frames = [picture(t) for t in range(T)]
    durations = [STEP_MS] * T
    durations[-1] = END_MS
    frames.append(picture(T - 1, end=True)), durations.append(HOLD_MS)

    sheet = Image.new("RGB", (frames[0].width, 3 * frames[0].height))
    for i, f in enumerate((frames[0], frames[T // 2], frames[-1])):
        sheet.paste(f, (0, i * f.height))
    palette = sheet.quantize(colors=223, method=Image.Quantize.MEDIANCUT)
    greys = [int(v) for v in np.linspace(0, 255, 32) for _ in range(3)]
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
    print(out_path, f"{out_path.stat().st_size / 1e6:.2f} MB", len(frames), "pictures")


if __name__ == "__main__":
    main()
