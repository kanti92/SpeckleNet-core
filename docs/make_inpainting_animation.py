"""Animation at the top of the README: how SpeckleNet models the speckles of one frame, by inpainting.

Everything in it comes from the package and from the run of the notebook ``notebooks/01_end_to_end_synthetic.ipynb``,
which must have been executed first (it writes ``notebooks/demo_run``). The masked U-Net trained there on synthetic
sequences without companions is applied to the synthetic sequence with a companion of contrast 1e-5 at 350 mas,
which it never saw. Nothing is drawn by hand.

1. One frame of the sequence. At every pass a set of annuli is hidden, the masks of ``MaskSampler.strata`` that the
   inference uses, and the network predicts the hidden pixels from the visible ones and from the context channels.
2. The prediction is the mean over the passes in which a pixel was hidden, and it fills up pass after pass.
3. The residual of the frame, the frame minus the prediction, fills up with it.
4. The residuals of the 60 frames are derotated and combined into the final image, where the companion appears.

    python docs/make_inpainting_animation.py
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from specklenet_core import pipeline  # noqa: E402
from specklenet_core.config import load_config  # noqa: E402
from specklenet_core.inference import reduce  # noqa: E402
from specklenet_core.inference.reduce import _context_channels  # noqa: E402

DOCS = Path(__file__).resolve().parent
NOTEBOOKS = DOCS.parent / "notebooks"
OUT = DOCS / "figures" / "inpainting.gif"
CACHE = NOTEBOOKS / "demo_run" / "inpainting_animation.npz"
BAND, FRAME, K, SEED = 0, 0, 10, 0
COMPANION = (350.0, 60.0)  # sep (mas) and position angle (deg) of the companion in the derotated image
CROP = 47  # half width of the images in pixels, the outer edge of the working field
HIDDEN = "#b9bec6"
STEP_MS, PAUSE_MS, HOLD_MS, FADE_STEPS = 550, 1200, 3500, 6


def compute():
    """Run the network pass by pass on one frame, and the whole reduction of the cube."""
    os.chdir(NOTEBOOKS)  # the paths of the run are relative to the notebook folder
    root = Path("demo_run")
    model, sampler, normalizer, run_cfg = pipeline.load_run(root / "run")
    adi = pipeline.prepare_cube(load_config(root / "config.json"), root / "cubes" / "planet.npz", normalizer)[0]
    context = pipeline._run_context(run_cfg)
    norm = normalizer.transform(adi)
    ctx = _context_channels(norm, context)
    x = np.concatenate([norm.cube, ctx], axis=0) if ctx is not None else norm.cube
    strata = sampler.strata(K, model.n_bands, torch.Generator().manual_seed(SEED))  # (K, C, H, W)
    xb = torch.as_tensor(x[:, FRAME][None], dtype=torch.float32)
    passes = []
    with torch.no_grad():
        for k in range(K):
            out = model.predict_batch(xb, strata[k][None])
            passes.append(out[0, BAND].float().numpy())
    products = reduce(model, adi, normalizer, sampler, K=K, context=context,
                      generator=torch.Generator().manual_seed(SEED))
    cy, cx = adi.center
    return dict(raw=adi.cube[BAND, FRAME], norm=norm.cube[BAND, FRAME], masks=strata[:, BAND].numpy(),
                passes=np.stack(passes), final=products["final"][BAND],
                snr=products["snr"][BAND], valid=sampler.valid.numpy(), angle=float(adi.angles[FRAME]),
                center=np.array([cy, cx]), fwhm=float(adi.fwhm), sep_px=float(adi.mas_to_px(COMPANION[0])))


def load():
    if CACHE.exists():
        return dict(np.load(CACHE))
    d = compute()
    np.savez_compressed(CACHE, **d)
    return d


def main():
    d = load()
    os.chdir(NOTEBOOKS)
    normalizer = pipeline.load_run(Path("demo_run") / "run")[2]
    cy, cx = d["center"]
    sl = (slice(int(cy) - CROP, int(cy) + CROP + 1), slice(int(cx) - CROP, int(cx) + CROP + 1))
    valid = d["valid"].astype(bool)
    norm, raw, masks, passes = d["norm"], d["raw"], d["masks"].astype(bool), d["passes"]

    # running mean of the prediction over the passes in which each pixel was hidden
    sums, counts, states = np.zeros_like(norm, dtype=np.float64), np.zeros(norm.shape, int), []
    for k in range(K):
        sums += passes[k] * masks[k]
        counts += masks[k]
        filled = (counts > 0) & valid
        mean = np.where(filled, sums / np.maximum(counts, 1), np.nan)
        pred_raw = normalizer.inverse_array(np.nan_to_num(mean), BAND)
        res = np.where(filled, raw - pred_raw, np.nan)
        states.append((masks[k] & valid, mean, res))

    lo, hi = np.nanpercentile(norm[sl][valid[sl]], [1, 99.7])
    res_end = states[-1][2][sl]
    r_hi = np.nanpercentile(np.abs(res_end), 99.5)
    final = np.where(valid, d["final"], np.nan)[sl]
    f_hi = np.nanpercentile(np.abs(final), 99.8)

    th_frame = np.radians(COMPANION[1] - float(d["angle"]))
    th_sky = np.radians(COMPANION[1])
    pos_frame = (CROP + d["sep_px"] * np.cos(th_frame), CROP + d["sep_px"] * np.sin(th_frame))
    pos_sky = (CROP + d["sep_px"] * np.cos(th_sky), CROP + d["sep_px"] * np.sin(th_sky))
    snr_peak = float(np.nanmax(np.where(valid, d["snr"], np.nan)))

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad((1, 1, 1, 0))  # pixels not predicted yet, or outside the working field, are left blank
    grey = np.zeros(norm.shape + (4,))
    grey[..., :3] = matplotlib.colors.to_rgb(HIDDEN)
    titles = ["Frame, parts hidden", "Network prediction", "Frame minus prediction",
              "60 residual frames combined"]

    def picture(k, show_fill, final_alpha):
        fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.55), dpi=80)
        fig.patch.set_facecolor("white")
        hidden, mean, res = states[k]
        if not show_fill and k > 0:
            mean, res = states[k - 1][1], states[k - 1][2]
        elif not show_fill:
            mean, res = np.full_like(norm, np.nan), np.full_like(norm, np.nan)
        panels = [(norm, lo, hi), (np.where(valid, mean, np.nan), lo, hi), (res, -r_hi, r_hi)]
        for ax, (img, vmin, vmax) in zip(axes[:3], panels):
            ax.imshow(img[sl], origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        over = grey.copy()
        over[..., 3] = hidden
        axes[0].imshow(over[sl], origin="lower", interpolation="nearest")
        ax = axes[3]
        if final_alpha > 0:
            ax.imshow(final, origin="lower", cmap="inferno", vmin=-f_hi * 0.35, vmax=f_hi,
                      alpha=final_alpha, interpolation="nearest")
            if final_alpha >= 1:
                ax.add_patch(plt.Circle(pos_sky, 1.6 * d["fwhm"], fill=False, color="#7fe3ff", lw=1.6))
                ax.text(0.5, 0.13, f"planet, S/N {snr_peak:.0f}", transform=ax.transAxes, ha="center",
                        color="white", fontsize=10)
        for i, ax in enumerate(axes):
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_xlim(-0.5, 2 * CROP + 0.5), ax.set_ylim(-0.5, 2 * CROP + 0.5)
            ax.set_title(f"({'abcd'[i]}) {titles[i]}", fontsize=11.5)
            for s in ax.spines.values():
                s.set_visible(False)
        for ax in axes[:3]:
            ax.add_patch(plt.Circle(pos_frame, 1.6 * d["fwhm"], fill=False, color="#7fe3ff", lw=1.2, ls="--"))
        if final_alpha > 0:
            note = ("The residuals of the 60 frames, rotated back and combined, reveal the planet that the network "
                    "could not predict.")
        else:
            note = (f"Pass {k + 1} of {K}. The grey annuli are hidden from the network, which predicts them from the "
                    "rest of the frame and of the sequence. The dashed circle marks a faint planet.")
        fig.text(0.5, 0.02, note, ha="center", fontsize=10, color="#333")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.1, wspace=0.04)
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        return im

    frames, durations = [], []
    for k in range(K):
        frames.append(picture(k, False, 0)), durations.append(STEP_MS)
        frames.append(picture(k, True, 0)), durations.append(STEP_MS if k < K - 1 else PAUSE_MS)
    for i in range(1, FADE_STEPS + 1):
        frames.append(picture(K - 1, True, i / FADE_STEPS)), durations.append(90)
    durations[-1] = HOLD_MS

    sheet = Image.new("RGB", (frames[0].width, 3 * frames[0].height))
    for i, f in enumerate((frames[0], frames[K], frames[-1])):
        sheet.paste(f, (0, i * f.height))
    palette = sheet.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    q[0].save(OUT, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
    print(OUT, f"{OUT.stat().st_size / 1e6:.2f} MB", len(frames), "pictures")


if __name__ == "__main__":
    main()
