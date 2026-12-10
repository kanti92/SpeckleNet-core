"""Figure of the README: a sequence of exposures taken in angular differential imaging.

A small simulation, meant as an illustration. Four exposures of a sequence are built with a speckle field that
stays fixed on the detector (static aberrations of the optics, plus a small part that changes from one exposure to
the next) and a faint planet that rotates around the star with the sky.

    python docs/make_adi_figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import shift  # noqa: E402

N, NPUP = 256, 64  # array and pupil diameter in pixels, so one resolution element is N / NPUP = 4 pixels
N_FRAMES, ROTATION = 40, 70.0  # exposures and total rotation of the sky (degrees)
STATIC_RMS, CHANGING_RMS = 0.35, 0.08  # phase aberrations in radians, fixed and changing between exposures
RADIUS, START_ANGLE, PLANET = 46.0, 205.0, 5e-4  # planet: separation (pixels), first angle, brightness
HALF = 88  # half width of the panels in pixels
SHOWN = (0, 13, 26, 39)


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
    extent = [-HALF, HALF, -HALF, HALF]
    top = np.percentile(frames[:, cut, cut], 99.9)
    stretch = dict(origin="lower", cmap="inferno", extent=extent, vmin=0, vmax=top**0.5)
    arc = np.radians(np.linspace(angles[0], angles[-1], 100))

    fig, axes = plt.subplots(1, len(SHOWN), figsize=(13.6, 3.75), facecolor="white")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.01, wspace=0.03)

    def decorate(ax, title, circle=None):
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.add_patch(plt.Circle((0, 0), 7, color="#3a3a3a"))
        if circle is not None:
            ax.add_patch(plt.Circle(planet_position(circle), 8, fill=False, ec="white", lw=1.4))

    for ax, i in zip(axes, SHOWN):
        ax.imshow(np.sqrt(np.clip(frames[i][cut, cut], 0, None)), **stretch)
        ax.plot(-RADIUS * np.sin(arc), RADIUS * np.cos(arc), color="white", lw=0.9, ls=(0, (2, 3)), alpha=0.8)
        decorate(ax, f"Exposure {i + 1} of {N_FRAMES}", circle=angles[i])

    out = Path(__file__).parent / "figures" / "adi_principle.png"
    fig.savefig(out, dpi=130)
    print(out, f"speckles 99.9 % {top:.1e}, planet {PLANET:.1e}")


if __name__ == "__main__":
    main()
