"""Figure of the README: angular and spectral differential imaging in one sequence.

A small simulation, meant as an illustration. The speckle field comes from static aberrations of the optics, plus a
small part that changes from one exposure to the next, behind a perfect coronagraph. A faint planet is added.

- Top row (angular differential imaging): four exposures of the sequence in one colour. The speckles stay fixed on
  the detector and the planet rotates around the star with the sky.
- Bottom row (spectral differential imaging): the first exposure at four wavelengths. The aberrations are the same
  optical path error at every wavelength, so the speckle pattern keeps its shape and grows in proportion to the
  wavelength, while the planet stays where it is. Three bright speckles are followed with a square along the
  radial line they travel. The range of wavelengths is wider than the two neighbouring bands of a dual-band
  camera, so that the effect can be seen by eye.

    python docs/make_adi_sdi_figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import affine_transform, maximum_filter, shift  # noqa: E402

N, NPUP = 256, 64  # array and pupil diameter in pixels, so one resolution element is N / NPUP = 4 pixels
N_FRAMES, ROTATION = 40, 70.0  # exposures and total rotation of the sky (degrees)
STATIC_RMS, CHANGING_RMS = 0.35, 0.08  # phase aberrations in radians, fixed and changing between exposures
RADIUS, START_ANGLE, PLANET = 46.0, 205.0, 5e-4  # planet: separation (pixels), first angle, brightness
HALF = 88  # half width of the panels in pixels
SHOWN = (0, 13, 26, 39)
WAVELENGTHS = (1.25, 1.40, 1.55, 1.70)  # micron; the sequence of the top row is taken at the first one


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


def magnify(img, factor):
    """The image enlarged about the star by ``factor``, with its total flux kept."""
    centre = N / 2
    out = affine_transform(img, np.eye(2) / factor, offset=centre - centre / factor, order=1)
    return out / factor**2


def bright_speckles(img, avoid, number=3):
    """(x, y) offsets from the star of a few bright, well separated speckles, away from the planet."""
    peaks = (img == maximum_filter(img, size=9)).nonzero()
    found = []
    for iy, ix in sorted(zip(*peaks), key=lambda q: -img[q]):
        px, py = ix - N / 2, iy - N / 2
        apart = all(abs((np.arctan2(py, px) - np.arctan2(fy, fx) + np.pi) % (2 * np.pi) - np.pi) > 1.3 for fx, fy in found)
        if 24 < np.hypot(px, py) < 52 and np.hypot(px - avoid[0], py - avoid[1]) > 22 and apart:
            found.append((px, py))
        if len(found) == number:
            break
    return found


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
    frames, changing = [], []
    for angle in angles:
        changing.append(CHANGING_RMS * screen(rng, 1.3))
        wave = pupil * np.exp(1j * (static + changing[-1]))
        speckles = image(wave - wave[inside].mean() * pupil) / peak  # perfect coronagraph
        dx, dy = planet_position(angle)
        frames.append(speckles + PLANET * shift(star, (dy, dx), order=1))
    frames = np.array(frames)

    # the first exposure in every colour: same optical path error, so the phase scales as 1 / wavelength
    dx, dy = planet_position(angles[0])
    colours = []
    for wavelength in WAVELENGTHS:
        factor = wavelength / WAVELENGTHS[0]
        wave = pupil * np.exp(1j * (static + changing[0]) / factor)
        speckles = image(wave - wave[inside].mean() * pupil) / peak
        colours.append(magnify(speckles, factor) + PLANET * shift(magnify(star, factor), (dy, dx), order=1))

    cut = slice(N // 2 - HALF, N // 2 + HALF)
    extent = [-HALF, HALF, -HALF, HALF]
    top = np.percentile(frames[:, cut, cut], 99.9)
    stretch = dict(origin="lower", cmap="inferno", extent=extent, vmin=0, vmax=top**0.5)
    arc = np.radians(np.linspace(angles[0], angles[-1], 100))

    fig, axes = plt.subplots(2, len(SHOWN), figsize=(13.6, 7.25), facecolor="white")
    fig.subplots_adjust(left=0.035, right=0.995, top=0.955, bottom=0.008, wspace=0.03, hspace=0.11)
    growth = WAVELENGTHS[-1] / WAVELENGTHS[0]
    tracked = bright_speckles(colours[0], planet_position(angles[0]))

    def decorate(ax, title, circle=None):
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.add_patch(plt.Circle((0, 0), 7, color="#3a3a3a"))
        if circle is not None:
            ax.add_patch(plt.Circle(planet_position(circle), 8, fill=False, ec="white", lw=1.4))

    for ax, i in zip(axes[0], SHOWN):
        ax.imshow(np.sqrt(np.clip(frames[i][cut, cut], 0, None)), **stretch)
        ax.plot(-RADIUS * np.sin(arc), RADIUS * np.cos(arc), color="white", lw=0.9, ls=(0, (2, 3)), alpha=0.8)
        decorate(ax, f"Exposure {i + 1} of {N_FRAMES}", circle=angles[i])
    for ax, img, wavelength in zip(axes[1], colours, WAVELENGTHS):
        ax.imshow(np.sqrt(np.clip(img[cut, cut], 0, None)), **stretch)
        factor = wavelength / WAVELENGTHS[0]
        for sx, sy in tracked:  # the radial path of the speckle over the wavelengths, and where it is now
            ax.annotate("", xy=(sx * growth * 1.12, sy * growth * 1.12), xytext=(sx * 0.92, sy * 0.92),
                        arrowprops=dict(arrowstyle="->", color="white", lw=0.9, ls=(0, (2, 3)), alpha=0.85))
            ax.add_patch(plt.Rectangle((sx * factor - 5, sy * factor - 5), 10, 10, fill=False, ec="white", lw=1.3))
        decorate(ax, f"Wavelength {wavelength:.2f} micron", circle=angles[0])
    axes[0, 0].set_ylabel("ADI", fontsize=15, fontweight="bold", labelpad=8)
    axes[1, 0].set_ylabel("SDI", fontsize=15, fontweight="bold", labelpad=8)

    out = Path(__file__).parent / "figures" / "adi_sdi_principle.png"
    fig.savefig(out, dpi=130)
    print(out, f"speckles 99.9 % {top:.1e}, planet {PLANET:.1e}")


if __name__ == "__main__":
    main()
