#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The two figures the CLI writes, one per command: the products of a reduction (raw frame, prediction,
    residual, final image, S/N map per band) and the contrast curves of a model against its baselines.
    Every map keeps the automatic colour scale of imshow; nothing here is needed to use the stages.
    Figures are written to a file and closed, so the backend in use does not matter.
"""

import matplotlib.pyplot as plt
import numpy as np


def _circle(ax, y, x, r, **kw):
    ax.add_patch(plt.Circle((x, y), r, fill=False, lw=1.0, ls="--", **kw))


def plot_reduction(adi, products, path, frame=0, title=None, bands=None, companion=None):
    """One row per band (all of them, or the indices ``bands``) and one column per product: the raw frame
    ``frame`` with the companion in it, the prediction of the speckle field for that frame, its residual, the
    final image of the whole sequence and its S/N map. ``companion`` = ``(sep_mas, pa_deg)`` of a known or
    injected companion in the derotated image draws a circle where it is, in that frame and in the final
    image; the circle is ``1.5 FWHM`` wide so that it does not cover the source."""
    final, snr, pred, res = products["final"], products.get("snr"), products.get("pred"), products.get("residual")
    bands = list(range(final.shape[0])) if bands is None else [int(b) for b in bands]
    T = adi.n_frames
    cols = [(f"raw frame {frame + 1} of {T}\n(speckles, star blocked at the centre)", lambda c: adi.cube[c, frame], "frame")]
    if pred is not None:
        cols.append((f"prediction of the speckle field for frame {frame + 1}\n(the network reproduces the speckles, not the companion)",
                     lambda c: pred[c, frame], "frame"))
    if res is not None:
        cols.append((f"residual of frame {frame + 1}\n(raw minus prediction)", lambda c: res[c, frame], "frame"))
    cols.append((f"final image\n({T} residuals derotated and median-combined)", lambda c: final[c], "sky"))
    if snr is not None:
        cols.append(("S/N map\nof the final image", lambda c: snr[c], "sky"))
    fig, axes = plt.subplots(len(bands), len(cols), figsize=(3.4 * len(cols), 3.6 * len(bands)), squeeze=False)
    cy, cx = adi.center
    for i, c in enumerate(bands):
        for j, (name, get, where) in enumerate(cols):
            ax = axes[i, j]
            im = ax.imshow(get(c), origin="lower", cmap="viridis")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            ax.set_xticks([]), ax.set_yticks([])
            if companion is not None:
                sep_px = float(adi.mas_to_px(companion[0]))
                pa = float(companion[1]) - (float(adi.angles[frame]) if where == "frame" else 0.0)
                th = np.deg2rad(pa)
                _circle(ax, cy + sep_px * np.sin(th), cx + sep_px * np.cos(th), 1.5 * float(adi.fwhm), color="w")
            if i == 0:
                ax.set_title(name, fontsize=9)
            if j == 0:
                ax.set_ylabel(str(adi.bands[c]) if adi.bands is not None else f"band {c}")
    if companion is not None:
        fig.text(0.5, 0.005, f"dashed circle: the companion, at {companion[0]:g} mas in the derotated image "
                 f"(it rotates with the sky from frame to frame, the speckles do not)", ha="center", fontsize=9)
    fig.suptitle(title or adi.name)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_contrast(curves, path, paired=None, title=None):
    """Left, the 5-sigma-equivalent contrast of every reduction in ``curves`` (``{name: DataFrame}``) against
    the separation; right, when ``paired`` (``{name: paired_dmag DataFrame}``) is given, the gain in magnitudes
    of the model over each baseline. Separations the reduction did not reach are drawn hollow."""
    n = 2 if paired else 1
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.0), squeeze=False)
    ax = axes[0, 0]
    for name, cv in curves.items():
        reached = cv["reached"].to_numpy(bool)
        line, = ax.plot(cv["sep_mas"], cv["contrast_5sigma_equivalent"], "-", label=name)
        ax.plot(cv["sep_mas"][reached], cv["contrast_5sigma_equivalent"][reached], "o", color=line.get_color())
        ax.plot(cv["sep_mas"][~reached], cv["contrast_5sigma_equivalent"][~reached], "o", mfc="none",
                color=line.get_color())
    ax.set_yscale("log")
    ax.set_xlabel("separation (mas)"), ax.set_ylabel("5-sigma-equivalent contrast")
    ax.grid(alpha=0.3), ax.legend()
    if paired:
        ax = axes[0, 1]
        for name, pd_ in paired.items():
            reached = pd_["reached"].to_numpy(bool)
            line, = ax.plot(pd_["sep_mas"], pd_["dmag"], "-", label=f"vs {name}")
            ax.plot(pd_["sep_mas"][reached], pd_["dmag"][reached], "o", color=line.get_color())
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xlabel("separation (mas)"), ax.set_ylabel("gain of the model (mag)")
        ax.grid(alpha=0.3), ax.legend()
    fig.suptitle(title or "")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_cube_summary(adi, path, n_frames=4):
    """A few raw frames of a cube with their parallactic angles, for notebooks and data checks."""
    idx = np.linspace(0, adi.n_frames - 1, n_frames).round().astype(int)
    C = adi.n_bands
    fig, axes = plt.subplots(C, n_frames, figsize=(3.0 * n_frames, 3.0 * C), squeeze=False)
    for c in range(C):
        for j, t in enumerate(idx):
            ax = axes[c, j]
            ax.imshow(adi.cube[c, t], origin="lower", cmap="viridis")
            ax.set_xticks([]), ax.set_yticks([])
            if c == 0:
                ax.set_title(f"frame {t}, {adi.angles[t]:.1f} deg")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_showcase(adi, products, path, frame=0, companion=None, contrast=None, cmap="magma"):
    """The figure of the README, first band only: raw frame and prediction on one common colour scale set by
    the working annulus of the raw frame, residual on a diverging scale symmetric about zero, final image and
    S/N map. Short titles, one line of caption, the companion marked with a dashed circle when given."""
    pred, res, final, snr = products["pred"], products["residual"], products["final"], products["snr"]
    r_in, r_out = products.get("r_in_px"), products.get("r_out_px")
    cy, cx = adi.center
    yy, xx = np.mgrid[: adi.size, : adi.size]
    rr = np.hypot(yy - cy, xx - cx)
    field = (rr >= (r_in or 0)) & (rr < (r_out or adi.size))
    raw = adi.cube[0, frame]
    lo, hi = np.percentile(raw[field], 0.5), np.percentile(raw[field], 99.8)
    a = np.percentile(np.abs(res[0, frame][field]), 99.5)
    panels = [("Raw frame", raw, dict(cmap=cmap, vmin=lo, vmax=hi), "frame"),
              ("Prediction", pred[0, frame], dict(cmap=cmap, vmin=lo, vmax=hi), "frame"),
              ("Residual", res[0, frame], dict(cmap="RdBu_r", vmin=-a, vmax=a), "frame"),
              ("Final image", final[0], dict(cmap=cmap), "sky"),
              ("S/N map", snr[0], dict(cmap=cmap), "sky")]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.9))
    for j, (ax, (name, img, kw, where)) in enumerate(zip(axes, panels)):
        im = ax.imshow(img, origin="lower", interpolation="nearest", **kw)
        ax.set_title(name, fontsize=13, pad=8)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8, length=0)
        if companion is not None:
            sep_px = float(adi.mas_to_px(companion[0]))
            th = np.deg2rad(float(companion[1]) - (float(adi.angles[frame]) if where == "frame" else 0.0))
            ax.add_patch(plt.Circle((cx + sep_px * np.cos(th), cy + sep_px * np.sin(th)), 1.6 * float(adi.fwhm),
                                    fill=False, lw=1.1, ls=(0, (3, 2)), color="w", alpha=0.9))
    sub = [f"frame {frame + 1} of {adi.n_frames}", "raw and prediction on one colour scale",
           f"final image = {adi.n_frames} residuals derotated and combined"]
    if companion is not None:
        sub.append(f"dashed circle = companion at {companion[0]:g} mas" + (f", contrast {contrast:.0e}" if contrast else ""))
    fig.text(0.5, 0.02, "   ·   ".join(sub).replace("e-0", "e-"), ha="center", fontsize=9.5, color="0.35")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path
