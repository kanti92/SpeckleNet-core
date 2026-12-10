"""Animation of the README: the residual frames of an ADI sequence, rotated back and combined.

The same small simulation as ``make_subtraction_figure.py``. The speckle model is the median of the sequence and
the residual of an exposure is the exposure minus that model. The frames are drawn as sheets seen at an angle and
stacked in time, as in ``make_adi_sdi_figure.py``, and the animation has three parts.

1. Left: the cube of residuals as recorded builds up, four of its 40 frames. The planet lies at a different place
   in each of them.
2. Centre: the same cube, in which every frame is rotated back by the angle the sky has turned since the first
   exposure. The planet lines up through the cube.
3. The frames of the rotated cube come together into the final image, the mean of the 40 rotated frames, shown
   flat. The planet stays, the noise falls at different places and fades.
4. The final image is turned into a map of signal-to-noise ratio. The image is smoothed over one resolution
   element and every pixel is compared with the pixels at the same distance from the star, their median taken
   away and the result divided by their spread.

    python docs/make_combination_animation.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import gaussian_filter, map_coordinates, shift  # noqa: E402

N, NPUP = 256, 64  # array and pupil diameter in pixels, so one resolution element is N / NPUP = 4 pixels
N_FRAMES, ROTATION = 40, 90.0  # exposures and total rotation of the sky (degrees)
STATIC_RMS, CHANGING_RMS = 0.35, 0.05  # phase aberrations in radians, fixed and changing between exposures
RADIUS, START_ANGLE, PLANET = 50.0, 195.0, 5e-4  # planet: separation (pixels), first angle, brightness
HALF = 80  # half width of the images in pixels
SHEAR, SQUASH, GAP = 0.42, 0.6, 122.0  # how an image is laid down in the drawing, and the step between two images
SHOWN = (0, 13, 26, 39)  # the frames of the cube that are drawn
TURN_STEPS, MERGE_STEPS, FADE_STEPS = 12, 10, 6  # pictures of the rotation, of the merging and of a fade
FAST_MS, SLOW_MS, PAUSE_MS, HOLD_MS = 110, 150, 1200, 3000  # duration of the pictures of the animation
RED = "#d1495b"
BIG = 1.5  # the final image and its map are drawn larger than the frames of the cubes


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


def rotate_back(img, angle):
    """The image turned about the star so that a point at sky angle ``angle`` more than the first comes back to it."""
    y, x = np.mgrid[:N, :N] - N / 2
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return map_coordinates(img, [x * s + y * c + N / 2, x * c - y * s + N / 2], order=1)


def snr_map(img):
    """Signal-to-noise ratio of every pixel against the pixels at the same distance from the star."""
    smooth = gaussian_filter(img, N / NPUP / 2.355)
    y, x = np.mgrid[: img.shape[0], : img.shape[1]] - img.shape[0] / 2 + 0.5
    ring = np.hypot(x, y).astype(int)
    out = np.zeros_like(smooth)
    for r in np.unique(ring):
        here = ring == r
        centre = np.median(smooth[here])
        spread = 1.4826 * np.median(np.abs(smooth[here] - centre))
        out[here] = (smooth[here] - centre) / spread if spread > 0 else 0.0
    return out


def residual_frames():
    """Residuals of the simulated sequence and the orientation of the sky in every exposure."""
    rng = np.random.default_rng(11)
    y, x = np.mgrid[:N, :N] - N / 2 + 0.5
    pupil = ((np.hypot(x, y) <= NPUP / 2) & (np.hypot(x, y) >= NPUP * 0.07)).astype(float)
    inside = pupil > 0
    star = image(pupil)
    peak = star.max()
    star /= peak
    static = STATIC_RMS * screen(rng, 1.3)
    angles = START_ANGLE + np.linspace(0, ROTATION, N_FRAMES)
    frames = []
    for angle in angles:
        wave = pupil * np.exp(1j * (static + CHANGING_RMS * screen(rng, 1.3)))
        speckles = image(wave - wave[inside].mean() * pupil) / peak  # perfect coronagraph
        dx, dy = planet_position(angle)
        frames.append(speckles + PLANET * shift(star, (dy, dx), order=1))
    frames = np.array(frames)
    return frames - np.median(frames, axis=0), angles


def main():
    residuals, angles = residual_frames()
    turned = angles - angles[0]  # how far the sky has rotated in every exposure
    cut = slice(N // 2 - HALF, N // 2 + HALF)
    scale = np.percentile(np.abs(residuals[SHOWN[1]][cut, cut]), 99.7)
    levels = np.arange(len(SHOWN))
    centre_x, right_x, snr_x = 470.0, 950.0, 1310.0  # the second cube, the final image and its map; the first cube is at 0
    final = np.mean([rotate_back(r, t) for r, t in zip(residuals, turned)], axis=0)[cut, cut]
    snr = snr_map(final)
    snr[np.hypot(*np.mgrid[-HALF:HALF, -HALF:HALF] + 0.5) < 9] = 0.0  # nothing is measured under the mask
    top_y = levels[-1] * GAP
    middle = top_y / 2

    fig, ax = plt.subplots(figsize=(14.6, 5.2), facecolor="white")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-275, snr_x + BIG * HALF + 25)
    ax.set_ylim(-95, top_y + 135)

    def project(u, v, level, x0):
        """Drawing coordinates of the point (u, v) of the image lying at ``level`` in the stack standing at x0."""
        u, v, level = np.broadcast_arrays(u, v, level)
        return x0 + u + SHEAR * v, level * GAP + SQUASH * v

    def lay(img, level, x0, angle=0.0, planet=None, order=0, flat=0.0, alpha=1.0, size=1.0, **colours):
        """Draw one image of a stack, turned by ``angle`` in its own plane, with the circle of the planet. ``flat``
        goes from 0, the image lying in the stack, to 1, the image seen from the front, and ``size`` enlarges it."""
        shear, squash = SHEAR * (1 - flat), SQUASH + (1 - SQUASH) * flat
        sheet = (Affine2D().rotate_deg(-angle).scale(size) + Affine2D.from_values(1, 0, shear, squash, x0, level * GAP)
                 + ax.transData)
        z = 10 * order
        look = dict(cmap="inferno", vmin=-scale, vmax=scale) | colours
        ax.imshow(img, origin="lower", extent=[-HALF, HALF, -HALF, HALF], transform=sheet, zorder=z, alpha=alpha, **look)
        ax.add_patch(plt.Rectangle((-HALF, -HALF), 2 * HALF, 2 * HALF, fill=False, ec="0.2", lw=1.0, transform=sheet,
                                   zorder=z + 1, alpha=alpha))
        ax.add_patch(plt.Circle((0, 0), 7, color="#3a3a3a", transform=sheet, zorder=z + 1, alpha=alpha))
        if planet is not None:
            ax.add_patch(plt.Circle(planet_position(planet), 9, fill=False, ec="white", lw=1.6, transform=sheet,
                                    zorder=z + 1, alpha=alpha))

    def placeholder(level, x0, flat=False):
        u, v = np.array([-1, 1, 1, -1, -1]) * HALF, np.array([-1, -1, 1, 1, -1]) * HALF
        corners = (x0 + BIG * u, level * GAP + BIG * v) if flat else project(u, v, level, x0)
        ax.plot(*corners, color="0.78", lw=1.1, ls=(0, (4, 3)))

    def heading(x, text, on=True):
        ax.text(x, top_y + 98, text, fontsize=14, fontweight="bold", ha="center", va="bottom", color="black" if on else "0.75")

    def between(x, text, on):
        colour = "0.15" if on else "0.8"
        ax.add_patch(FancyArrowPatch((x - 32, middle), (x + 32, middle), arrowstyle="-|>", mutation_scale=22, lw=2.2,
                                     color=colour))
        ax.text(x, middle + 14, text, fontsize=12.5, ha="center", va="bottom", color=colour)

    def picture(part, sheets=len(SHOWN), step=1.0, merge=1.0, fade=1.0):
        """One picture of part 1 to 4: ``sheets`` frames laid in the first cube, the second cube turned by the
        fraction ``step`` of its angles, its frames a fraction ``merge`` of the way to the final image, and the
        image of the part, final image or map, faded in by ``fade``."""
        for artist in ax.images + ax.patches + ax.lines + ax.texts:
            artist.remove()
        through = dict(color="white", lw=1.1, ls=":", zorder=200)
        # the cube as recorded
        heading(0, "Cube of residuals")
        for level, k in list(zip(levels, SHOWN))[:sheets]:
            lay(residuals[k][cut, cut], level, 0, planet=angles[k], order=level)
            ax.text(*project(-HALF - 8, -HALF, level, 0), f"Exposure {k + 1}", ha="right", va="bottom", fontsize=11.5)
        if sheets > 1:  # the path of the planet through the cube
            fine = np.linspace(0, sheets - 1, 150)
            px, py = planet_position(np.interp(fine, levels, angles[list(SHOWN)]))
            ax.plot(*project(px, py, fine, 0), **through)
        # the cube rotated back
        heading(centre_x, "Rotated back", part >= 2)
        between(centre_x / 2 + 20, "rotate back", part >= 2)
        for level, k in zip(levels, SHOWN):
            if part == 1:
                placeholder(level, centre_x)
                continue
            lay(residuals[k][cut, cut], level, centre_x, turned[k] * step, planet=angles[k], order=level)
            ax.text(*project(HALF + 62, -HALF, level, centre_x), f"{turned[k] * step:.0f}\N{DEGREE SIGN}", ha="right",
                    va="bottom", fontsize=12, color=RED, fontweight="bold")
        if part >= 2:
            px, py = planet_position(angles[list(SHOWN)] - turned[list(SHOWN)] * step)
            fine = np.linspace(0, levels[-1], 150)
            ax.plot(*project(np.interp(fine, levels, px), np.interp(fine, levels, py), fine, centre_x), **through)
        # the mean of the rotated frames, seen from the front
        mid = levels.mean()
        heading(right_x, "Final image", part >= 3)
        between((centre_x + right_x) / 2 + 40, "average", part >= 3 and merge == 1)
        if part == 3 and merge < 1:  # the frames of the rotated cube leave it and come together
            ease = merge * merge * (3 - 2 * merge)
            for level, k in zip(levels, SHOWN):
                lay(rotate_back(residuals[k], turned[k])[cut, cut], level + (mid - level) * ease,
                    centre_x + (right_x - centre_x) * ease, flat=ease, order=20 + level, size=1 + (BIG - 1) * ease)
        elif part >= 3:
            if fade < 1 and part == 3:  # the frames have met, their mean takes over
                lay(rotate_back(residuals[SHOWN[-1]], turned[SHOWN[-1]])[cut, cut], mid, right_x, flat=1.0, order=20, size=BIG)
            lay(final, mid, right_x, planet=angles[0], flat=1.0, order=21, size=BIG, alpha=fade if part == 3 else 1.0)
            ax.text(right_x, middle - BIG * HALF - 10, f"mean of the {N_FRAMES} rotated frames", ha="center", va="top",
                    fontsize=12, color="0.15", alpha=fade if part == 3 else 1.0)
        if part < 3 or merge < 1:
            placeholder(mid, right_x, flat=True)
        # its map of signal-to-noise ratio
        heading(snr_x, "S/N map", part == 4)
        between((right_x + snr_x) / 2, "to S/N", part == 4)
        if part == 4:
            lay(final, mid, snr_x, flat=1.0, order=20, size=BIG)
            lay(snr, mid, snr_x, planet=angles[0], flat=1.0, order=21, size=BIG, alpha=fade, cmap="viridis", vmin=snr.min(),
                vmax=snr.max())
            ax.text(snr_x, middle - BIG * HALF - 10, "signal divided by noise", ha="center", va="top",
                    fontsize=12, color="0.15", alpha=fade)
        else:
            placeholder(mid, snr_x, flat=True)
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    pictures, durations = [], []

    def show(duration, *args, **kwargs):
        pictures.append(picture(*args, **kwargs))
        durations.append(duration)

    for sheets in range(1, len(SHOWN) + 1):  # part 1, the cube as recorded builds up
        show(650, 1, sheets)
    durations[-1] = PAUSE_MS
    for step in np.linspace(0, 1, TURN_STEPS):  # part 2, every frame is rotated back
        show(SLOW_MS, 2, step=step)
    durations[-TURN_STEPS], durations[-1] = PAUSE_MS, PAUSE_MS
    for merge in np.linspace(0, 1, MERGE_STEPS)[1:-1]:  # part 3, the rotated frames come together
        show(SLOW_MS, 3, merge=merge)
    for fade in np.linspace(0, 1, FADE_STEPS):  # ... and their mean appears
        show(SLOW_MS, 3, fade=fade)
    durations[-1] = PAUSE_MS * 1.5
    for fade in np.linspace(0, 1, FADE_STEPS):  # part 4, the map of signal-to-noise ratio
        show(SLOW_MS, 4, fade=fade)
    durations[-1] = HOLD_MS

    out = Path(__file__).parent / "figures" / "residual_combination.gif"
    palette = pictures[-1].quantize(colors=128, dither=Image.Dither.NONE)
    pictures = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
    pictures[0].save(out, save_all=True, append_images=pictures[1:], duration=durations, loop=0, optimize=True)
    print(out, f"{len(pictures)} pictures, {sum(durations) / 1000:.0f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
