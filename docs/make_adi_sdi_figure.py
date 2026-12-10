"""Figure of the README: angular and spectral differential imaging, drawn as stacks of images.

A small simulation, meant as an illustration. The speckle field comes from static aberrations of the optics, plus a
small part that changes from one exposure to the next, behind a perfect coronagraph. A faint planet is added.

- Left (angular differential imaging): four exposures of the sequence at one wavelength, stacked in time. The
  speckles stay fixed on the detector and the planet rotates around the star with the sky.
- Centre (spectral differential imaging): one exposure at four wavelengths, stacked in wavelength. The aberrations
  are the same optical path error at every wavelength, so the speckle pattern keeps its shape and grows in
  proportion to the wavelength, while the planet stays where it is. Three bright speckles are followed through the
  stack. The range of wavelengths is wider than the neighbouring bands of a real camera, so that the effect can be
  seen by eye.
- Right (both): one stack in time for every wavelength, the four-dimensional cube that the instrument delivers.

    python docs/make_adi_sdi_figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402
from scipy.ndimage import affine_transform, maximum_filter, shift  # noqa: E402

N, NPUP = 256, 64  # array and pupil diameter in pixels, so one resolution element is N / NPUP = 4 pixels
N_FRAMES, ROTATION = 40, 90.0  # exposures and total rotation of the sky (degrees)
STATIC_RMS, CHANGING_RMS = 0.35, 0.08  # phase aberrations in radians, fixed and changing between exposures
RADIUS, START_ANGLE, PLANET = 50.0, 195.0, 5e-4  # planet: separation (pixels), first angle, brightness
HALF = 80  # half width of the images in pixels
TRACK = "#7fe3ff"  # colour of the marks that follow a speckle
SHEAR, SQUASH, GAP = 0.42, 0.6, 106.0  # how an image is laid down in the drawing, and the step between two images
SHOWN = (0, 13, 26, 39)
WAVELENGTHS = (1.2, 1.5, 1.8, 2.1)  # micron; the sequence of the top row is taken at the first one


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


def bright_speckles(img, directions=(20.0, 160.0, 232.0), width=22.0):
    """(x, y) offsets from the star of the brightest speckle around each direction (degrees from the x axis)."""
    peaks = (img == maximum_filter(img, size=9)).nonzero()
    found = []
    for direction in directions:
        best = None
        for iy, ix in zip(*peaks):
            px, py = ix - N / 2, iy - N / 2
            off = abs((np.degrees(np.arctan2(py, px)) - direction + 180) % 360 - 180)
            if 26 < np.hypot(px, py) < 42 and off < width and (best is None or img[iy, ix] > img[best]):
                best = (iy, ix)
        found.append((best[1] - N / 2, best[0] - N / 2))
    return found


def planet_position(angle):
    """(x, y) offset from the star for a sky angle in degrees, counted from the top towards the left."""
    return -RADIUS * np.sin(np.radians(angle)), RADIUS * np.cos(np.radians(angle))


def project(u, v, level, x0=0.0, scale=1.0, y0=0.0):
    """Drawing coordinates of the point (u, v) of the image lying at ``level`` in a stack that starts at x0."""
    u, v, level = np.broadcast_arrays(u, v, level)
    return x0 + scale * (u + SHEAR * v), y0 + scale * (level * GAP + SQUASH * v)


def lay(ax, img, level, top, x0=0.0, scale=1.0, y0=0.0):
    """Draw one image of a stack and return the transform from its pixels to the drawing."""
    to_drawing = Affine2D.from_values(scale, 0, scale * SHEAR, scale * SQUASH, x0, y0 + scale * level * GAP) + ax.transData
    ax.imshow(np.sqrt(np.clip(img, 0, None)), origin="lower", cmap="inferno", vmin=0, vmax=top**0.5,
              extent=[-HALF, HALF, -HALF, HALF], transform=to_drawing, zorder=2 * level)
    ax.add_patch(plt.Rectangle((-HALF, -HALF), 2 * HALF, 2 * HALF, fill=False, ec="0.25", lw=0.9,
                               transform=to_drawing, zorder=2 * level + 1))
    ax.add_patch(plt.Circle((0, 0), 7, color="#3a3a3a", transform=to_drawing, zorder=2 * level + 1))
    return to_drawing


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
    changing = [CHANGING_RMS * screen(rng, 1.3) for _ in angles]
    cut = slice(N // 2 - HALF, N // 2 + HALF)

    def exposure(i, wavelength):
        """Exposure i at a wavelength: same optical path error at every wavelength, so the phase scales as 1 / it."""
        factor = wavelength / WAVELENGTHS[0]
        wave = pupil * np.exp(1j * (static + changing[i]) / factor)
        speckles = image(wave - wave[inside].mean() * pupil) / peak  # perfect coronagraph
        dx, dy = planet_position(angles[i])
        return (magnify(speckles, factor) + PLANET * shift(magnify(star, factor), (dy, dx), order=1))[cut, cut]

    in_time = [exposure(i, WAVELENGTHS[0]) for i in SHOWN]
    in_wavelength = [exposure(0, w) for w in WAVELENGTHS]
    top = np.percentile(in_time, 99.7)
    tracked = bright_speckles(np.pad(in_wavelength[0], N // 2 - HALF))
    levels = np.arange(len(SHOWN))
    white = dict(color="white", lw=1.0, alpha=0.8, zorder=50)

    # one drawing for the three stacks: ADI at x = 0, SDI at x = SDI_X, the four-dimensional cube from BOTH_X on
    sdi_x, both_x, scale = 440.0, 850.0, 0.8
    step = scale * 2 * HALF * (1 + SHEAR) + 14
    top_y = project(0, HALF, levels[-1])[1]
    fig, ax = plt.subplots(figsize=(15.5, 5.75), facecolor="white")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-235, both_x + 2 * step + scale * HALF * (1 + SHEAR) + 12)
    ax.set_ylim(-80, top_y + 58)

    def axis_arrow(start, end, text, at, **how):
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color="0.2", lw=1.6))
        ax.text(*at, text, fontsize=13, color="0.2", **how)

    def title(x, text):
        ax.text(x, top_y + 24, text, fontsize=16, fontweight="bold", ha="center", va="bottom")

    arc = np.linspace(angles[0], angles[-1], 100)
    side = HALF * (1 + SHEAR) + 18  # where the arrow of a stack stands, right of it
    # ADI: the planet goes round the star from one exposure to the next, the speckles do not move
    for level, i in zip(levels, SHOWN):
        to_drawing = lay(ax, in_time[level], level, top)
        on_sheet = dict(transform=to_drawing, zorder=2 * level + 1)
        ax.plot(*planet_position(arc), color="white", lw=1.2, ls=(0, (3, 2)), **on_sheet)  # its path on the detector
        ax.annotate("", xy=planet_position(arc[-1] + 12), xytext=planet_position(arc[-1] - 1), xycoords=to_drawing,
                    arrowprops=dict(arrowstyle="-|>", color="white", lw=1.2, shrinkA=0, shrinkB=0), zorder=2 * level + 1)
        ax.add_patch(plt.Circle(planet_position(angles[i]), 8, fill=False, ec="white", lw=1.7, **on_sheet))
        ax.text(*project(-HALF - 8, -HALF, level), f"Exposure {i + 1}", ha="right", va="bottom", fontsize=11.5)
    fine = np.linspace(0, levels[-1], 200)  # the path of the planet through the stack
    px, py = planet_position(np.interp(fine, levels, angles[list(SHOWN)]))
    ax.plot(*project(px, py, fine), ls=":", **white)
    ax.plot(*project(0, 0, levels[[0, -1]]), ls=":", **white)
    axis_arrow((side, 0), (side, top_y), "time", (side + 8, top_y / 2), rotation=90, va="center")
    title(0, "ADI")

    # SDI: the speckles move away from the star from one wavelength to the next, the planet does not move
    factors = np.array(WAVELENGTHS) / WAVELENGTHS[0]
    for level, wavelength in zip(levels, WAVELENGTHS):
        to_drawing = lay(ax, in_wavelength[level], level, top, sdi_x)
        ax.add_patch(plt.Circle(planet_position(angles[0]), 8, fill=False, ec="white", lw=1.5,
                                transform=to_drawing, zorder=2 * level + 1))
        for sx, sy in tracked:  # the radial line it travels, where it started and where it is at this wavelength
            f, far = factors[level], factors[-1] * 1.12
            ax.annotate("", xy=(sx * far, sy * far), xytext=(sx * 0.3, sy * 0.3), xycoords=to_drawing,
                        arrowprops=dict(arrowstyle="-|>", color=TRACK, lw=1.2, ls=(0, (3, 2)), shrinkA=0, shrinkB=0),
                        zorder=2 * level + 1)
            if level:
                ax.add_patch(plt.Rectangle((sx - 6, sy - 6), 12, 12, fill=False, ec=TRACK, lw=1.0, ls=(0, (2, 2)),
                                           alpha=0.6, transform=to_drawing, zorder=2 * level + 1))
            ax.add_patch(plt.Rectangle((sx * f - 6, sy * f - 6), 12, 12, fill=False, ec=TRACK, lw=1.7,
                                       transform=to_drawing, zorder=2 * level + 1))
        ax.text(*project(-HALF - 8, -HALF, level, sdi_x), f"{wavelength:.1f} micron", ha="right", va="bottom", fontsize=11.5)
    px, py = planet_position(angles[0])
    ax.plot(*project(px, py, levels[[0, -1]], sdi_x), ls=":", **white)
    ax.plot(*project(0, 0, levels[[0, -1]], sdi_x), ls=":", **white)
    for sx, sy in tracked:
        ax.plot(*project(sx * factors, sy * factors, levels, sdi_x), color=TRACK, lw=1.0, ls=":", alpha=0.8, zorder=50)
    axis_arrow((sdi_x + side, 0), (sdi_x + side, top_y), "wavelength", (sdi_x + side + 8, top_y / 2), rotation=90, va="center")
    title(sdi_x, "SDI")

    # both: one stack in time for every wavelength
    bands = (WAVELENGTHS[0], WAVELENGTHS[2], WAVELENGTHS[3])
    lift = (1 - scale) * top_y / 2  # the smaller stacks are centred on the height of the other two
    for column, wavelength in enumerate(bands):
        x0 = both_x + column * step
        for level, i in zip(levels, SHOWN):
            to_drawing = lay(ax, exposure(i, wavelength), level, top, x0, scale, lift)
            ax.add_patch(plt.Circle(planet_position(angles[i]), 8, fill=False, ec="white", lw=1.3,
                                    transform=to_drawing, zorder=2 * level + 1))
        ax.text(x0, lift - scale * SQUASH * HALF - 10, f"{wavelength:.1f} micron", ha="center", va="top", fontsize=11.5)
    left = both_x - scale * HALF * (1 + SHEAR) - 14
    axis_arrow((left, lift), (left, lift + scale * top_y), "time", (left - 8, top_y / 2), rotation=90, va="center", ha="right")
    axis_arrow((both_x - 40, lift - 78), (both_x + 2 * step + 40, lift - 78), "wavelength", (both_x + step, lift - 86),
               ha="center", va="top")
    title(both_x + step, "ADI + SDI, a four-dimensional cube")

    out = Path(__file__).parent / "figures" / "adi_sdi_principle.png"
    fig.savefig(out, dpi=130)
    print(out, f"speckles 99.9 % {top:.1e}, planet {PLANET:.1e}")


if __name__ == "__main__":
    main()
