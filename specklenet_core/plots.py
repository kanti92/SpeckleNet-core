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


def plot_reduction(adi, products, path, frame=0, title=None, bands=None):
    """One row per band (all of them, or the indices ``bands``): raw frame ``frame``, its prediction, its
    residual, the final image and the S/N map."""
    final, snr, pred, res = products["final"], products.get("snr"), products.get("pred"), products.get("residual")
    bands = list(range(final.shape[0])) if bands is None else [int(b) for b in bands]
    cols = [("raw frame", lambda c: adi.cube[c, frame])]
    if pred is not None:
        cols.append(("prediction", lambda c: pred[c, frame]))
    if res is not None:
        cols.append(("residual", lambda c: res[c, frame]))
    cols.append(("final image", lambda c: final[c]))
    if snr is not None:
        cols.append(("S/N map", lambda c: snr[c]))
    fig, axes = plt.subplots(len(bands), len(cols), figsize=(3.2 * len(cols), 3.2 * len(bands)), squeeze=False)
    for i, c in enumerate(bands):
        for j, (name, get) in enumerate(cols):
            ax = axes[i, j]
            im = ax.imshow(get(c), origin="lower", cmap="viridis")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(name)
            if j == 0:
                ax.set_ylabel(str(adi.bands[c]) if adi.bands is not None else f"band {c}")
    fig.suptitle(title or adi.name)
    fig.tight_layout()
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
