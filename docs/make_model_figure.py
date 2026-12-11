"""Figure of the README: what the network receives and what it returns.

The thumbnails are real, taken from a masked U-Net trained on the synthetic sequences of
``notebooks/01_end_to_end_synthetic.ipynb`` (which must have been executed first, it writes ``notebooks/demo_run``)
with masks drawn the same in both channels, independently or in complementary regions with equal probability::

    specklenet train --config demo_run/config_mixed.json    # from the notebook folder

``config_mixed.json`` is the ``config.json`` of the notebook with ``mask.band_mode = "mixed"``,
``mask.band_probs = {"shared": 1, "independent": 1, "complementary": 1}`` and ``run_dir = "demo_run/run_mixed"``.
The thumbnails come from a synthetic sequence generated with the same settings. The
input of every network of the package follows the contract of ``models/base.py``: the bands with the hidden
pixels replaced by a learned token, one mask channel per band, and the context channels of
``data/context.py``, the median and the spread of every pixel over the other frames of the sequence in which the
planet has moved away, and the fraction of frames used.

    python docs/make_model_figure.py
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from specklenet_core import pipeline  # noqa: E402
from specklenet_core.config import load_config  # noqa: E402
from specklenet_core.data.io import write_npz  # noqa: E402
from specklenet_core.inference.reduce import _context_channels  # noqa: E402
from specklenet_core.masking import MaskSampler  # noqa: E402
from specklenet_core.synthetic import make_synthetic_cube  # noqa: E402

DOCS = Path(__file__).resolve().parent
NOTEBOOKS = DOCS.parent / "notebooks"
OUT = DOCS / "figures" / "model_inputs.png"
WORK = NOTEBOOKS / "demo_run" / "animation"
SYN = dict(star_counts=1e8, speckle_level=0.03, modulation=0.3)
PLANET = (350.0, 60.0, 1e-4)
FRAME, SEED = 0, 101
HIDDEN, INK, SOFT, ACCENT = "#8d96a3", "#222222", "#555555", "#2a7ab9"
ENC, DEC = "#cfe0f1", "#f6dcc4"


def compute():
    os.chdir(NOTEBOOKS)
    root = Path("demo_run")
    WORK.mkdir(parents=True, exist_ok=True)
    model, sampler, normalizer, run_cfg = pipeline.load_run(root / "run_mixed")
    path = WORK / "planet_bright.npz"
    write_npz(make_synthetic_cube(seed=SEED, companions=[PLANET], name="planet_bright", **SYN), path)
    adi = pipeline.prepare_cube(load_config(root / "config.json"), path, normalizer)[0]
    norm = normalizer.transform(adi)
    ctx = _context_channels(norm, pipeline._run_context(run_cfg))
    x = np.concatenate([norm.cube, ctx], axis=0)[:, FRAME]
    independent = MaskSampler(sampler.size, shape="annulus", band_mode="independent", width_px=6, ratio=0.5,
                              gap_px=4, r_in_px=sampler.r_in, r_out_px=sampler.r_out)
    mask = independent.sample(1, model.n_bands, torch.Generator().manual_seed(3))[0]  # a different mask per channel
    with torch.no_grad():
        pred = model.predict_batch(torch.as_tensor(x[None], dtype=torch.float32), mask[None])[0].numpy()
    cy, cx = adi.center
    return dict(x=x, mask=mask.numpy(), pred=pred, valid=sampler.valid.numpy(), center=(int(cy), int(cx)),
                r_out=float(sampler.r_out), n_params=sum(p.numel() for p in model.parameters()))


def main():
    d = compute()
    x, mask, pred, valid = d["x"], d["mask"].astype(bool), d["pred"], d["valid"].astype(bool)
    cy, cx = d["center"]
    half = int(np.ceil(d["r_out"])) + 1
    sl = (slice(cy - half, cy + half + 1), slice(cx - half, cx + half + 1))
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("white")
    gmap = plt.get_cmap("Greys").copy()
    gmap.set_bad("white")

    def scale(img):
        v = img[valid]
        return np.percentile(v, 1), np.percentile(v, 99.7)

    fig = plt.figure(figsize=(15.0, 5.0), dpi=110)
    fig.patch.set_facecolor("white")
    S = 0.075  # side of a thumbnail in figure width units
    aspect = 15.0 / 5.0

    def thumb(x0, y0, img, cm, lims=None, hidden=None, edge="#999"):
        ax = fig.add_axes((x0, y0, S, S * aspect))
        lo, hi = lims if lims is not None else scale(img)
        ax.imshow(img[sl], origin="lower", cmap=cm, vmin=lo, vmax=hi,
                  interpolation="nearest")
        if hidden is not None:
            over = np.zeros(hidden[sl].shape + (4,))
            over[..., :3] = matplotlib.colors.to_rgb(HIDDEN)
            over[..., 3] = hidden[sl]
            ax.imshow(over, origin="lower", interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_facecolor("white")
        for s in ax.spines.values():
            s.set_edgecolor("#666")
            s.set_linewidth(0.9)
        return ax

    def stack(x0, y0, items, dx=0.02, dy=0.05, tags=None):
        """Thumbnails drawn as a stack of channels, the first one in front, ``tags`` on their corner."""
        for j, item in reversed(list(enumerate(items))):
            ax = thumb(x0 + j * dx, y0 + j * dy, *item)
            if tags is not None:
                ax.text(0.04, 0.96, tags[j], transform=ax.transAxes, ha="left", va="top", fontsize=9.5,
                        fontweight="bold", color="white", bbox=dict(boxstyle="round,pad=0.2", fc="#333",
                                                                    ec="none", alpha=0.85))

    def label(xc, y, title, sub, size=12.5):
        fig.text(xc, y, title, ha="center", va="bottom", fontsize=size, fontweight="bold", color=INK)
        fig.text(xc, y - 0.008, sub, ha="center", va="top", fontsize=10.5, color=SOFT, linespacing=1.3)

    # -- input -----------------------------------------------------------------------------------------------
    lims = [scale(x[c]) for c in range(2)]
    obs = [(np.where(mask[c], np.nan, x[c]), cmap, lims[c], mask[c]) for c in range(2)]
    msk = [(mask[c].astype(float), gmap, (-0.1, 1.25)) for c in range(2)]
    ctx = [(x[2 + c], cmap) for c in range(4)] + [(x[6], gmap, (0, 1.4))]
    Y0, TY = 0.2, 0.69  # bottom of the thumbnails, height of the titles
    cols = (0.035, 0.16, 0.285)
    stack(cols[0], Y0, obs, tags=("ch 1", "ch 2"))
    stack(cols[1], Y0, msk, tags=("ch 1", "ch 2"))
    stack(cols[2], Y0, ctx, dx=0.009, dy=0.028)
    label(cols[0] + 0.048, TY, "Observation", "two channels (H2, H3),\nhidden pixels replaced\nby a learned token")
    label(cols[1] + 0.048, TY, "Mask", "what is hidden\nin each channel,\nhere different")
    label(cols[2] + 0.055, TY, "Sequence context", "median and spread\nover the frames where\nthe planet moved away")
    fig.text(0.21, 0.045, "Input, 9 channels", ha="center", fontsize=13, fontweight="bold", color=ACCENT)
    fig.add_artist(FancyBboxPatch((0.022, 0.13), 0.38, 0.72, boxstyle="round,pad=0.004,rounding_size=0.012",
                                  transform=fig.transFigure, fill=False, ec=ACCENT, lw=1.3, ls="--"))

    # -- network ---------------------------------------------------------------------------------------------
    nx0, nw, ymid = 0.44, 0.2, 0.34
    widths = (0.22, 0.16, 0.1, 0.06)
    step = nw / 8
    centers = []
    for i, hgt in enumerate(widths):  # encoder, then the decoder mirrored
        for side, colour in ((i, ENC), (7 - i, DEC)):
            xc = nx0 + (side + 0.5) * step
            fig.add_artist(FancyBboxPatch((xc - step * 0.32, ymid - hgt * aspect / 4), step * 0.64,
                                          hgt * aspect / 2, boxstyle="round,pad=0.002,rounding_size=0.004",
                                          transform=fig.transFigure, fc=colour, ec="#777", lw=0.8))
            centers.append((side, xc, hgt))
    top = {side: (xc, hgt) for side, xc, hgt in centers}
    for i in range(3):  # skip connections
        (xa, ha), (xb, _) = top[i], top[7 - i]
        fig.add_artist(FancyArrowPatch((xa, ymid + ha * aspect / 4), (xb, ymid + ha * aspect / 4),
                                       connectionstyle=f"bar,fraction={0.05 + 0.04 * i}", arrowstyle="-|>",
                                       mutation_scale=9, transform=fig.transFigure, color="#999", lw=0.9))
    label(nx0 + nw / 2, TY, "Masked U-Net", f"encoder and decoder with skip\nconnections, {d['n_params'] / 1e6:.1f} M "
          "parameters here")
    fig.text(nx0 + nw / 2, 0.06, "or a ViT (MAE), VideoMAE, ConvLSTM, 3-D U-Net\nbehind the same interface",
             ha="center", va="center", fontsize=10.5, color=SOFT, linespacing=1.3)

    # -- output ----------------------------------------------------------------------------------------------
    ox = 0.69
    out = [(np.where(mask[c], pred[c], np.nan), cmap, lims[c]) for c in range(2)]
    stack(ox, Y0, out, tags=("ch 1", "ch 2"))
    label(ox + 0.048, TY, "Prediction", "the hidden pixels\nof both channels")

    # -- loss ------------------------------------------------------------------------------------------------
    lx = 0.845
    fig.add_artist(FancyBboxPatch((lx, ymid - 0.2), 0.14, 0.4, boxstyle="round,pad=0.008,rounding_size=0.012",
                                  transform=fig.transFigure, fc="#f3f4f6", ec="#999", lw=1.0))
    fig.text(lx + 0.07, ymid + 0.15, "Loss", ha="center", va="center", fontsize=13, fontweight="bold", color=INK)
    fig.text(lx + 0.07, ymid - 0.03, "on the hidden\npixels only, in units\nof the photon noise,\nplus the temporal\n"
             "consistency of the\nwhole sequence", ha="center", va="center", fontsize=10, color=SOFT,
             linespacing=1.3)

    for a, b in (((0.403, ymid), (nx0 - 0.002, ymid)), ((nx0 + nw + 0.002, ymid), (ox - 0.006, ymid)),
                 ((ox + 0.105, ymid), (lx - 0.006, ymid))):
        fig.add_artist(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=18, transform=fig.transFigure,
                                       color=INK, lw=1.6))
    fig.savefig(OUT, dpi=110, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    print(OUT)


if __name__ == "__main__":
    main()
