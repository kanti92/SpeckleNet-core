"""Animation of the README: an SDI observation, from the cube as recorded to the final image.

A small simulation, meant as an illustration, of one exposure recorded at 40 wavelengths. The speckle field comes
from static aberrations of the optics, plus a small part that differs from one wavelength to the next, behind a
perfect coronagraph. The aberrations are the same optical path error at every wavelength, so the speckle pattern
grows in proportion to the wavelength, while a faint planet stays where it is. The frames are drawn as sheets seen
at an angle and stacked in wavelength, as in ``make_adi_sdi_figure.py``. All of them have the same size, what
changes is what they contain. The animation has six parts.

1. The cube as recorded builds up, four of its 40 frames. Three speckles are followed with a square, they lie
   further from the star the longer the wavelength, and the planet does not move.
2. The content of every frame is shrunk in proportion to its wavelength. The speckles now coincide through the
   cube and it is the planet that moves.
3. The model of the speckles, the median of the shrunk frames, is subtracted from every frame, which gives the
   cube of residuals.
4. The content of every residual frame is enlarged back. The planet lines up through the cube again.
5. The frames of that cube come together into the final image, the mean of the 40 frames, shown flat.
6. The final image is turned into a map of signal-to-noise ratio. The image is smoothed over one resolution
   element and every pixel is compared with the pixels at the same distance from the star, their median taken
   away and the result divided by their spread.

    python docs/make_sdi_combination_animation.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import affine_transform, gaussian_filter, maximum_filter, shift  # noqa: E402

N, NPUP = 400, 100  # array and pupil diameter in pixels, so one resolution element is N / NPUP = 4 pixels
N_FRAMES, SHORTEST, LONGEST = 40, 1.2, 2.1  # wavelengths of the cube and their range in micron
STATIC_RMS, CHANGING_RMS = 0.35, 0.05  # phase aberrations in radians, common to the wavelengths and not
RADIUS, ANGLE, PLANET = 50.0, 250.0, 5e-4  # planet: separation (pixels), position angle, brightness
HALF = 80  # half width of the images in pixels
SHEAR, SQUASH, GAP = 0.42, 0.6, 122.0  # how an image is laid down in the drawing, and the step between two images
SHOWN = (0, 13, 26, 39)  # the frames of the cube that are drawn
SCALE_STEPS, MERGE_STEPS, FADE_STEPS = 12, 10, 6  # pictures of a change of scale, of the merging and of a fade
SLOW_MS, PAUSE_MS, HOLD_MS = 150, 1300, 3000  # duration of the pictures of the animation
RED, TRACK = "#d1495b", "#7fe3ff"
BIG = 1.5  # the final image and its map are drawn larger than the frames of the cubes
PLANET_AT = np.array([-RADIUS * np.sin(np.radians(ANGLE)), RADIUS * np.cos(np.radians(ANGLE))])  # (x, y) from the star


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


def rescale(img, factor):
    """The content of the image enlarged about the star by ``factor``. Empty where it has no data."""
    centre = N / 2
    return affine_transform(img, np.eye(2) / factor, offset=centre - centre / factor, order=3, cval=np.nan)


def bright_speckles(img, directions=(75.0, 160.0, 232.0), width=22.0):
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
        found.append(np.array([best[1] - N / 2, best[0] - N / 2]))
    return found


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


def observe():
    """The simulated cube, its residuals in the shrunk frames, and the factor of every wavelength."""
    rng = np.random.default_rng(11)
    y, x = np.mgrid[:N, :N] - N / 2 + 0.5
    pupil = ((np.hypot(x, y) <= NPUP / 2) & (np.hypot(x, y) >= NPUP * 0.07)).astype(float)
    inside = pupil > 0
    star = image(pupil)
    peak = star.max()
    star /= peak
    static = STATIC_RMS * screen(rng, 1.3)
    factors = np.linspace(SHORTEST, LONGEST, N_FRAMES) / SHORTEST
    frames = []
    for factor in factors:
        # same optical path error at every wavelength, so the phase scales as 1 / wavelength
        wave = pupil * np.exp(1j * (static + CHANGING_RMS * screen(rng, 1.3)) / factor)
        speckles = image(wave - wave[inside].mean() * pupil) / peak  # perfect coronagraph
        frame = np.nan_to_num(rescale(speckles, factor)) / factor**2
        frames.append(frame + PLANET * shift(np.nan_to_num(rescale(star, factor)) / factor**2, PLANET_AT[::-1], order=1))
    frames = np.array(frames)
    shrunk = np.array([rescale(f, 1 / factor) for f, factor in zip(frames, factors)])  # the speckles now coincide
    ring = (np.hypot(x, y) > 15) & (np.hypot(x, y) < 60)
    level = np.array([np.nanmedian(frame[ring]) for frame in shrunk])  # the speckles are fainter in the red
    model = np.nanmedian(shrunk / level[:, None, None], axis=0)
    residuals = np.nan_to_num(shrunk - model * level[:, None, None])
    return frames, residuals, factors


def main():
    frames, residuals, factors = observe()
    microns = factors * SHORTEST
    cut = slice(N // 2 - HALF, N // 2 + HALF)
    back = np.array([np.nan_to_num(rescale(r, f)) for r, f in zip(residuals, factors)])
    final = back.mean(axis=0)[cut, cut]
    snr = snr_map(final)
    snr[np.hypot(*np.mgrid[-HALF:HALF, -HALF:HALF] + 0.5) < 9] = 0.0  # nothing is measured under the mask
    bright = [np.percentile(frames[k][cut, cut], 99.7) for k in SHOWN]  # the speckles are fainter in the red
    scale = np.percentile(np.abs(back[SHOWN[1]][cut, cut]), 99.7)
    tracked = bright_speckles(frames[0])
    levels = np.arange(len(SHOWN))
    centre_x, right_x, snr_x = 500.0, 980.0, 1340.0  # the cube of residuals, the final image and its map
    top_y = levels[-1] * GAP
    middle = top_y / 2

    fig, ax = plt.subplots(figsize=(15.0, 5.35), facecolor="white")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-285, snr_x + BIG * HALF + 25)
    ax.set_ylim(-125, top_y + 135)

    def project(u, v, level, x0):
        """Drawing coordinates of the point (u, v) of the image lying at ``level`` in the stack standing at x0."""
        u, v, level = np.broadcast_arrays(u, v, level)
        return x0 + u + SHEAR * v, level * GAP + SQUASH * v

    def lay(img, level, x0, planet=None, order=0, flat=0.0, alpha=1.0, size=1.0, squares=(), **colours):
        """Draw one image of a stack, with a circle at ``planet`` and squares at ``squares``. ``flat`` goes from 0,
        the image lying in the stack, to 1, the image seen from the front, and ``size`` enlarges it."""
        shear, squash = SHEAR * (1 - flat), SQUASH + (1 - SQUASH) * flat
        sheet = (Affine2D().scale(size) + Affine2D.from_values(1, 0, shear, squash, x0, level * GAP)
                 + ax.transData)
        z = 10 * order
        look = dict(cmap="inferno", vmin=-scale, vmax=scale) | colours
        ax.imshow(img, origin="lower", extent=[-HALF, HALF, -HALF, HALF], transform=sheet, zorder=z, alpha=alpha, **look)
        ax.add_patch(plt.Rectangle((-HALF, -HALF), 2 * HALF, 2 * HALF, fill=False, ec="0.2", lw=1.0, transform=sheet,
                                   zorder=z + 1, alpha=alpha))
        ax.add_patch(plt.Circle((0, 0), 7, color="#3a3a3a", transform=sheet, zorder=z + 1, alpha=alpha))
        if planet is not None:
            ax.add_patch(plt.Circle(planet, 9, fill=False, ec="white", lw=1.6, transform=sheet, zorder=z + 1, alpha=alpha))
        for at in squares:
            ax.add_patch(plt.Rectangle(at - 6, 12, 12, fill=False, ec=TRACK, lw=1.4, transform=sheet, zorder=z + 1))

    def placeholder(level, x0, flat=False):
        u, v = np.array([-1, 1, 1, -1, -1]) * HALF, np.array([-1, -1, 1, 1, -1]) * HALF
        corners = (x0 + BIG * u, level * GAP + BIG * v) if flat else project(u, v, level, x0)
        ax.plot(*corners, color="0.78", lw=1.1, ls=(0, (4, 3)))

    def heading(x, text, on=True):
        ax.text(x, top_y + 98, text, fontsize=14, fontweight="bold", ha="center", va="bottom", color="black" if on else "0.75")

    def state(x, text, colour="0.15"):
        ax.text(x, -SQUASH * HALF - 22, text, fontsize=12, ha="center", va="top", color=colour, linespacing=1.25)

    def between(x, text, on):
        colour = "0.15" if on else "0.8"
        ax.add_patch(FancyArrowPatch((x - 32, middle), (x + 32, middle), arrowstyle="-|>", mutation_scale=22, lw=2.2,
                                     color=colour))
        ax.text(x, middle + 14, text, fontsize=12.5, ha="center", va="bottom", color=colour, linespacing=1.2)

    def through(points, x0, colour="white"):
        """A dotted line that joins the same object through a cube, ``points`` being its place in every frame."""
        points = np.array(points)
        fine = np.linspace(0, len(points) - 1, 100)
        ax.plot(*project(np.interp(fine, levels[: len(points)], points[:, 0]),
                         np.interp(fine, levels[: len(points)], points[:, 1]), fine, x0),
                color=colour, lw=1.1, ls=":", zorder=200)

    def factor_label(level, x0, value):
        ax.text(*project(HALF + 10, -HALF, level, x0), f"\N{MULTIPLICATION SIGN} {value:.2f}", ha="left", va="bottom",
                fontsize=12, color=RED, fontweight="bold")

    def picture(part, sheets=len(SHOWN), shrink=0.0, grow=0.0, merge=1.0, fade=1.0):
        """One picture of part 1 to 6. ``sheets`` frames are laid in the first cube, whose content is a fraction
        ``shrink`` of the way to coinciding speckles. The content of the residuals is a fraction ``grow`` of the
        way back, their frames a fraction ``merge`` of the way to the final image, and the image of the part,
        residuals, final image or map, is faded in by ``fade``."""
        for artist in ax.images + ax.patches + ax.lines + ax.texts:
            artist.remove()
        chosen = factors[list(SHOWN)]
        # the cube, as recorded and then shrunk
        heading(0, "SDI cube")
        by = 1 / (1 + (chosen - 1) * shrink)  # the factor applied so far to the content of every frame
        for level, k in list(zip(levels, SHOWN))[:sheets]:
            content = frames[k] if shrink == 0 else np.nan_to_num(rescale(frames[k], by[level]))
            lay(np.sqrt(np.clip(content[cut, cut], 0, None)), level, 0, planet=PLANET_AT * by[level], order=level,
                squares=[s * chosen[level] * by[level] for s in tracked], cmap="inferno", vmin=0,
                vmax=bright[level] ** 0.5)
            ax.text(*project(-HALF - 8, -HALF, level, 0), f"{microns[k]:.1f} micron", ha="right", va="bottom", fontsize=11.5)
            if part >= 2:
                factor_label(level, 0, by[level])
        if sheets > 1:
            through([PLANET_AT * b for b in by[:sheets]], 0)
            for s in tracked:
                through([s * f * b for f, b in zip(chosen[:sheets], by[:sheets])], 0, TRACK)
        if part == 1:
            state(0, "as recorded, the speckles (squares)\nmove outwards, the planet (circle) does not")
        else:
            state(0, "every frame shrunk in proportion to its\nwavelength, the speckles now coincide")
        # the cube of residuals, shrunk and then enlarged back
        heading(centre_x, "Cube of residuals", part >= 3)
        between(centre_x / 2 + 25, "subtract\nthe model", part >= 3)
        by = (1 + (chosen - 1) * grow) / chosen  # the scale of the content of every residual frame
        for level, k in zip(levels, SHOWN):
            if part < 3:
                placeholder(level, centre_x)
                continue
            content = residuals[k] if grow == 0 else np.nan_to_num(rescale(residuals[k], by[level] * chosen[level]))
            lay(content[cut, cut], level, centre_x, planet=PLANET_AT * by[level], order=level,
                alpha=fade if part == 3 else 1.0)
            if part >= 4:
                factor_label(level, centre_x, by[level] * chosen[level])
        if part >= 3:
            through([PLANET_AT * b for b in by], centre_x)
            through([(0, 0)] * len(SHOWN), centre_x)
            if part == 3:
                state(centre_x, "the speckles are gone,\nthe planet is left")
            else:
                state(centre_x, "every frame enlarged back,\nthe planet lines up")
        # the mean of the enlarged frames, seen from the front
        mid = levels.mean()
        heading(right_x, "Final image", part >= 5)
        between((centre_x + right_x) / 2 + 40, "average", part >= 5 and merge == 1)
        if part == 5 and merge < 1:  # the frames of the cube leave it and come together
            ease = merge * merge * (3 - 2 * merge)
            for level, k in zip(levels, SHOWN):
                lay(back[k][cut, cut], level + (mid - level) * ease, centre_x + (right_x - centre_x) * ease, flat=ease,
                    order=20 + level, size=1 + (BIG - 1) * ease)
        elif part >= 5:
            if fade < 1 and part == 5:  # the frames have met, their mean takes over
                lay(back[SHOWN[-1]][cut, cut], mid, right_x, flat=1.0, order=20, size=BIG)
            lay(final, mid, right_x, planet=PLANET_AT, flat=1.0, order=21, size=BIG, alpha=fade if part == 5 else 1.0)
            ax.text(right_x, middle - BIG * HALF - 10, f"mean of the {N_FRAMES} frames", ha="center", va="top",
                    fontsize=12, color="0.15", alpha=fade if part == 5 else 1.0)
        if part < 5 or merge < 1:
            placeholder(mid, right_x, flat=True)
        # its map of signal-to-noise ratio
        heading(snr_x, "S/N map", part == 6)
        between((right_x + snr_x) / 2, "to S/N", part == 6)
        if part == 6:
            lay(final, mid, snr_x, flat=1.0, order=20, size=BIG)
            lay(snr, mid, snr_x, planet=PLANET_AT, flat=1.0, order=21, size=BIG, alpha=fade, cmap="viridis",
                vmin=snr.min(), vmax=snr.max())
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
    durations[-1] = PAUSE_MS * 2
    for shrink in np.linspace(0, 1, SCALE_STEPS)[1:]:  # part 2, the content of every frame is shrunk
        show(SLOW_MS, 2, shrink=shrink)
    durations[-1] = PAUSE_MS * 1.5
    for fade in np.linspace(0, 1, FADE_STEPS)[1:]:  # part 3, the model is subtracted
        show(SLOW_MS, 3, shrink=1.0, fade=fade)
    durations[-1] = PAUSE_MS * 1.5
    for grow in np.linspace(0, 1, SCALE_STEPS)[1:]:  # part 4, the content of every residual frame is enlarged back
        show(SLOW_MS, 4, shrink=1.0, grow=grow)
    durations[-1] = PAUSE_MS * 1.5
    for merge in np.linspace(0, 1, MERGE_STEPS)[1:-1]:  # part 5, the frames come together
        show(SLOW_MS, 5, shrink=1.0, grow=1.0, merge=merge)
    for fade in np.linspace(0, 1, FADE_STEPS):  # ... and their mean appears
        show(SLOW_MS, 5, shrink=1.0, grow=1.0, fade=fade)
    durations[-1] = PAUSE_MS * 1.5
    for fade in np.linspace(0, 1, FADE_STEPS):  # part 6, the map of signal-to-noise ratio
        show(SLOW_MS, 6, shrink=1.0, grow=1.0, fade=fade)
    durations[-1] = HOLD_MS

    out = Path(__file__).parent / "figures" / "residual_combination_sdi.gif"
    palette = pictures[-1].quantize(colors=128, dither=Image.Dither.NONE)
    pictures = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
    pictures[0].save(out, save_all=True, append_images=pictures[1:], duration=durations, loop=0, optimize=True)
    print(out, f"{len(pictures)} pictures, {sum(durations) / 1000:.0f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
