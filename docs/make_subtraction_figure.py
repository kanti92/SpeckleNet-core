"""Figure of the README: speckle subtraction in one frame.

A small simulation, meant as an illustration, with the same ingredients as ``make_adi_sdi_figure.py``. The speckle
field comes from static aberrations of the optics, plus a small part that changes from one exposure to the next,
behind a perfect coronagraph, and a faint planet rotates around the star with the sky.

- Left: one exposure of the sequence.
- Centre: the model of its speckle noise, here the simplest classical one, the median of all the exposures. The
  planet moves from one exposure to the next, so it does not enter the median.
- Right: the exposure minus the model. Most of the speckles are gone, and the planet is still hard to tell from
  what remains of them.

    python docs/make_subtraction_figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import shift  # noqa: E402

N, NPUP = 256, 64  # array and pupil diameter in pixels, so one resolution element is N / NPUP = 4 pixels
N_FRAMES, ROTATION = 40, 90.0  # exposures and total rotation of the sky (degrees)
STATIC_RMS, CHANGING_RMS = 0.35, 0.10  # phase aberrations in radians, fixed and changing between exposures
RADIUS, START_ANGLE, PLANET = 50.0, 195.0, 2.8e-5  # planet: separation (pixels), first angle, brightness
HALF = 80  # half width of the panels in pixels
SHOWN = 13  # the exposure of the figure


def screen(rng, slope):
    """Random phase screen with a power-law spectrum, unit rms."""
    k = np.fft.fftfreq(N)
    k = np.hypot(*np.meshgrid(k, k))
    k[0, 0] = 1.0
    noise = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    phase = np.real(np.fft.fft2(noise * k ** (-slope / 2)))
    return phase / phase.std()


def image(field):
    return np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2


def planet_position(angle):
    """(x, y) offset from the star for a sky angle in degrees, counted from the top towards the left."""
    return -RADIUS * np.sin(np.radians(angle)), RADIUS * np.cos(np.radians(angle))


def main():
    rng = np.random.default_rng(11)
    y, x = np.mgrid[:N, :N] - N / 2 + 0.5
    pupil = ((np.hypot(x, y) <= NPUP / 2) & (np.hypot(x, y) >= NPUP * 0.07)).astype(float)
    inside = pupil > 0
    star = image(pupil)
    peak = star.max()
    star /= peak

    static = STATIC_RMS * screen(rng, 1.3)
    angles = START_ANGLE + np.linspace(0, ROTATION, N_FRAMES)  # orientation of the sky in every exposure
    frames = []
    for angle in angles:
        wave = pupil * np.exp(1j * (static + CHANGING_RMS * screen(rng, 1.3)))
        speckles = image(wave - wave[inside].mean() * pupil) / peak  # perfect coronagraph
        dx, dy = planet_position(angle)
        frames.append(speckles + PLANET * shift(star, (dy, dx), order=1))
    frames = np.array(frames)

    cut = slice(N // 2 - HALF, N // 2 + HALF)
    frame = frames[SHOWN][cut, cut]
    model = np.median(frames, axis=0)[cut, cut]
    residual = frame - model
    top = np.percentile(frame, 99.7)
    left = np.percentile(np.abs(residual), 99.7)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.75), facecolor="white")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.01, wspace=0.16)
    extent = [-HALF, HALF, -HALF, HALF]
    same = dict(origin="lower", cmap="inferno", extent=extent, vmin=0, vmax=top**0.5)
    axes[0].imshow(np.sqrt(np.clip(frame, 0, None)), **same)
    axes[1].imshow(np.sqrt(np.clip(model, 0, None)), **same)
    axes[2].imshow(residual, origin="lower", cmap="inferno", extent=extent, vmin=-left, vmax=left)
    for ax, title in zip(axes, ("One frame of the cube", "Model of its speckle noise", "Residual")):
        ax.set_title(title, fontsize=14, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.add_patch(plt.Circle((0, 0), 7, color="#3a3a3a"))
        ax.add_patch(plt.Circle(planet_position(angles[SHOWN]), 9, fill=False, ec="white", lw=1.5))
    for ax, sign in zip(axes[:2], ("−", "=")):  # the operation, written between the panels
        ax.text(1.08, 0.5, sign, transform=ax.transAxes, fontsize=34, ha="center", va="center")

    out = Path(__file__).parent / "figures" / "speckle_subtraction.png"
    fig.savefig(out, dpi=130)
    print(out, f"frame scale {top:.1e}, residual scale {left:.1e}, ratio {top / left:.0f}, planet {PLANET:.1e}")


if __name__ == "__main__":
    main()
