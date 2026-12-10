"""Animation of the README: an ADI observation, from the cube as recorded to the final image.

A small simulation, meant as an illustration, of a sequence of 40 exposures at one wavelength. The
speckle field comes from static aberrations of the optics, plus a small part that changes from one exposure to
the next, behind a perfect coronagraph, and a faint planet rotates around the star with the sky. The frames are
drawn as sheets seen at an angle and stacked in time, as in ``make_adi_sdi_figure.py``. The animation has six
parts, labelled (a) to (f) in the headings so that the text of the README can refer to them.

1. The cube as recorded builds up, four of its 40 frames. Three speckles are followed with a square, they do not
   move, and the planet lies at a different place in each frame.
2. The model of the speckles is built, here the median of the 40 frames, the same for every frame. The planet
   moves from one frame to the next, so it is not in it.
3. The model is subtracted from every frame, which gives the cube of residuals.
4. Every residual frame is rotated back by the angle the sky has turned since the first exposure. The planet
   lines up through the cube.
5. The frames of that cube come together into the final image, the mean of the 40 frames, shown flat.
6. The final image is turned into a map of signal-to-noise ratio. The image is smoothed over one resolution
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
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, shift  # noqa: E402

N, NPUP = 256, 64  # array and pupil diameter in pixels, so one resolution element is N / NPUP = 4 pixels
N_FRAMES, ROTATION = 40, 90.0  # exposures and total rotation of the sky (degrees)
STATIC_RMS, CHANGING_RMS = 0.35, 0.10  # phase aberrations in radians, fixed and changing between exposures
RADIUS, START_ANGLE, PLANET = 50.0, 195.0, 2.8e-5  # planet: separation (pixels), first angle, brightness
HALF = 80  # half width of the images in pixels
SHEAR, SQUASH, GAP = 0.42, 0.6, 122.0  # how an image is laid down in the drawing, and the step between two images
SHOWN = (0, 13, 26, 39)  # the frames of the cube that are drawn
TURN_STEPS, MERGE_STEPS, FADE_STEPS = 12, 10, 6  # pictures of the rotation, of the merging and of a fade
SLOW_MS, PAUSE_MS, HOLD_MS = 150, 1300, 3000  # duration of the pictures of the animation
RED, TRACK = "#d1495b", "#7fe3ff"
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
    """The simulated sequence, its residuals and the orientation of the sky in every exposure."""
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
    return frames, frames - np.median(frames, axis=0), angles


def main():
    frames, residuals, angles = observe()
    turned = angles - angles[0]  # how far the sky has rotated in every exposure
    cut = slice(N // 2 - HALF, N // 2 + HALF)
    back = np.array([rotate_back(r, t) for r, t in zip(residuals, turned)])
    final = back.mean(axis=0)[cut, cut]
    snr = snr_map(final)
    radius = np.hypot(*np.mgrid[-HALF:HALF, -HALF:HALF] + 0.5)
    snr[radius < 12] = 0.0  # nothing is measured under the mask and right next to it
    faint = np.percentile(np.abs(final[radius > 9]), 99.8)  # the final image is much fainter than one residual
    bright = np.percentile(frames[0][cut, cut], 99.7)
    scale = np.percentile(np.abs(residuals[SHOWN[1]][cut, cut]), 99.7)
    model = np.median(frames, axis=0)
    tracked = bright_speckles(model)
    places = [np.array(planet_position(angles[k])) for k in SHOWN]  # the planet in the frames that are drawn
    levels = np.arange(len(SHOWN))
    model_x, centre_x, right_x, snr_x = 335.0, 700.0, 1100.0, 1425.0  # model, residuals, final image and its map
    top_y = levels[-1] * GAP
    middle = top_y / 2

    fig, ax = plt.subplots(figsize=(15.6, 5.4), facecolor="white")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-245, snr_x + BIG * HALF + 20)
    ax.set_ylim(-125, top_y + 135)

    def project(u, v, level, x0):
        """Drawing coordinates of the point (u, v) of the image lying at ``level`` in the stack standing at x0."""
        u, v, level = np.broadcast_arrays(u, v, level)
        return x0 + u + SHEAR * v, level * GAP + SQUASH * v

    def lay(img, level, x0, angle=0.0, planet=None, order=0, flat=0.0, alpha=1.0, size=1.0, squares=(), **colours):
        """Draw one image of a stack, turned by ``angle`` in its own plane, with a circle at ``planet`` and squares
        at ``squares``. ``flat`` goes from 0, the image lying in the stack, to 1, the image seen from the front,
        and ``size`` enlarges it."""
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
            ax.add_patch(plt.Circle(planet, 9, fill=False, ec="white", lw=1.6, transform=sheet, zorder=z + 1, alpha=alpha))
        for at in squares:
            ax.add_patch(plt.Rectangle(at - 6, 12, 12, fill=False, ec=TRACK, lw=1.4, transform=sheet, zorder=z + 1))

    def placeholder(level, x0, flat=False):
        u, v = np.array([-1, 1, 1, -1, -1]) * HALF, np.array([-1, -1, 1, 1, -1]) * HALF
        corners = (x0 + BIG * u, level * GAP + BIG * v) if flat else project(u, v, level, x0)
        ax.plot(*corners, color="0.78", lw=1.1, ls=(0, (4, 3)))

    def heading(x, text, on=True):
        ax.text(x, top_y + 98, text, fontsize=14, fontweight="bold", ha="center", va="bottom", color="black" if on else "0.75")

    def state(x, text):
        ax.text(x, -SQUASH * HALF - 22, text, fontsize=12, ha="center", va="top", color="0.15", linespacing=1.25)

    def sign(x, text, on):
        ax.text(x, middle, text, fontsize=34, ha="center", va="center", color="0.15" if on else "0.8")

    def between(x, text, on):
        colour = "0.15" if on else "0.8"
        ax.add_patch(FancyArrowPatch((x - 32, middle), (x + 32, middle), arrowstyle="-|>", mutation_scale=22, lw=2.2,
                                     color=colour))
        ax.text(x, middle + 14, text, fontsize=12.5, ha="center", va="bottom", color=colour, linespacing=1.2)

    def colourbar(x, cmap, low, high, ticks, label, alpha=1.0):
        """A horizontal colour bar under the flat image standing at x, with its ticks, its label and a note."""
        left, width, y = x - BIG * HALF, 2 * BIG * HALF, middle - BIG * HALF - 20
        ax.imshow(np.linspace(0, 1, 256)[None], cmap=cmap, extent=[left, left + width, y, y + 10], alpha=alpha, zorder=5)
        ax.add_patch(plt.Rectangle((left, y), width, 10, fill=False, ec="0.2", lw=0.8, alpha=alpha, zorder=6))
        for value, text in ticks:
            at = left + width * (value - low) / (high - low)
            ax.plot([at, at], [y - 4, y], color="0.2", lw=0.8, alpha=alpha)
            ax.text(at, y - 6, text, fontsize=10.5, ha="center", va="top", color="0.15", alpha=alpha)
        ax.text(x, y - 27, label, fontsize=12, ha="center", va="top", color="0.15", alpha=alpha)

    def through(points, x0, colour="white"):
        """A dotted line that joins the same object through a cube, ``points`` being its place in every frame."""
        points = np.array(points)
        fine = np.linspace(0, len(points) - 1, 100)
        ax.plot(*project(np.interp(fine, levels[: len(points)], points[:, 0]),
                         np.interp(fine, levels[: len(points)], points[:, 1]), fine, x0),
                color=colour, lw=1.1, ls=":", zorder=200)

    def planet_path(sheets, x0, step=0.0):
        """The dotted line of the planet through a cube whose frames are rotated back by the fraction ``step``."""
        fine = np.linspace(0, sheets - 1, 100)
        sky = np.interp(fine, levels, angles[list(SHOWN)] - turned[list(SHOWN)] * step)
        ax.plot(*project(*planet_position(sky), fine, x0), color="white", lw=1.1, ls=":", zorder=200)

    def picture(part, sheets=len(SHOWN), step=0.0, merge=1.0, fade=1.0):
        """One picture of part 1 to 6. ``sheets`` frames are laid in the first cube. The residual frames are rotated
        back by the fraction ``step`` of their angles, they are a fraction ``merge`` of the way to the final image,
        and the image of the part, model, residuals, final image or map, is faded in by ``fade``."""
        for artist in ax.images + ax.patches + ax.lines + ax.texts:
            artist.remove()
        # the cube as recorded
        heading(0, "(a) ADI cube")
        for level, k in list(zip(levels, SHOWN))[:sheets]:
            lay(np.sqrt(np.clip(frames[k][cut, cut], 0, None)), level, 0, planet=places[level], order=level,
                squares=tracked, cmap="inferno", vmin=0, vmax=bright**0.5)
            ax.text(*project(-HALF - 8, -HALF, level, 0), f"Exposure {k + 1}", ha="right", va="bottom", fontsize=11.5)
        if sheets > 1:
            planet_path(sheets, 0)
            for s in tracked:
                through([s] * sheets, 0, TRACK)
        state(0, "as recorded, the speckles (squares)\ndo not move, the planet (circle) does")
        # the model of the speckles, the same for every frame
        out = part > 2 or (part == 2 and fade == 1)  # the model is fully there
        heading(model_x, "(b) Speckle model", part > 2 or (part == 2 and fade > 0))
        if part == 2:
            between(model_x / 2, "model", True)
        else:
            sign(model_x / 2, "\N{MINUS SIGN}", part >= 3)
        for level in levels:
            if part < 2:
                placeholder(level, model_x)
                continue
            lay(np.sqrt(np.clip(model[cut, cut], 0, None)), level, model_x, order=level, squares=tracked if out else (), cmap="inferno",
                vmin=0, vmax=bright**0.5, alpha=fade if part == 2 else 1.0)
        if out:
            for s in tracked:
                through([s] * len(SHOWN), model_x, TRACK)
            state(model_x, f"median of the {N_FRAMES} frames,\nthe planet is not in it")
        # the cube of residuals, as subtracted and then rotated back
        heading(centre_x, "(d) Rotated residuals" if part >= 4 else "(c) Cube of residuals", part >= 3)
        sign((model_x + centre_x) / 2 + 5, "=", part >= 3)
        for level, k in zip(levels, SHOWN):
            if part < 3:
                placeholder(level, centre_x)
                continue
            lay(residuals[k][cut, cut], level, centre_x, turned[k] * step, planet=places[level], order=level,
                alpha=fade if part == 3 else 1.0)
            if part >= 4:
                ax.text(*project(HALF + 62, -HALF, level, centre_x), f"{turned[k] * step:.0f}\N{DEGREE SIGN}", ha="right",
                        va="bottom", fontsize=12, color=RED, fontweight="bold")
        if part >= 3:
            planet_path(len(SHOWN), centre_x, step)
            if part == 3:
                state(centre_x, "most of the speckles are gone, the\nplanet is still lost in what remains")
            else:
                state(centre_x, "every frame rotated back,\nthe planet lines up (circles)")
        # the mean of the rotated frames, seen from the front
        mid = levels.mean()
        heading(right_x, "(e) Final image", part >= 5)
        between((centre_x + right_x) / 2 + 22, "average", part >= 5 and merge == 1)
        if part == 5 and merge < 1:  # the frames of the cube leave it and come together
            ease = merge * merge * (3 - 2 * merge)
            for level, k in zip(levels, SHOWN):
                lay(back[k][cut, cut], level + (mid - level) * ease, centre_x + (right_x - centre_x) * ease, flat=ease,
                    order=20 + level, size=1 + (BIG - 1) * ease)
        elif part >= 5:
            if fade < 1 and part == 5:  # the frames have met, their mean takes over
                lay(back[SHOWN[-1]][cut, cut], mid, right_x, flat=1.0, order=20, size=BIG)
            lay(final, mid, right_x, planet=places[0], flat=1.0, order=21, size=BIG, alpha=fade if part == 5 else 1.0,
                vmin=-faint, vmax=faint)
            colourbar(right_x, "inferno", -faint, faint, [(-faint, f"\N{MINUS SIGN}{faint * 1e5:.1f}"), (0, "0"),
                                                          (faint, f"{faint * 1e5:.1f}")],
                      "Residual flux intensity\n(1e-5 of the star)", alpha=fade if part == 5 else 1.0)
        if part < 5 or merge < 1:
            placeholder(mid, right_x, flat=True)
        # its map of signal-to-noise ratio
        heading(snr_x, "(f) S/N map", part == 6)
        between((right_x + snr_x) / 2, "to S/N", part == 6)
        if part == 6:
            lay(final, mid, snr_x, flat=1.0, order=20, size=BIG, vmin=-faint, vmax=faint)
            lay(snr, mid, snr_x, planet=places[0], flat=1.0, order=21, size=BIG, alpha=fade, cmap="viridis",
                vmin=0, vmax=snr.max())
            colourbar(snr_x, "viridis", 0, snr.max(), [(v, f"{v:.0f}") for v in np.arange(0, snr.max(), 2)], "S/N", alpha=fade)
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
    for fade in np.linspace(0, 1, FADE_STEPS)[1:]:  # part 2, the model of the speckles is built
        show(SLOW_MS, 2, fade=fade)
    durations[-1] = PAUSE_MS * 2
    for fade in np.linspace(0, 1, FADE_STEPS)[1:]:  # part 3, the model is subtracted
        show(SLOW_MS, 3, fade=fade)
    durations[-1] = PAUSE_MS * 2
    for step in np.linspace(0, 1, TURN_STEPS)[1:]:  # part 4, every residual frame is rotated back
        show(SLOW_MS, 4, step=step)
    durations[-1] = PAUSE_MS * 1.5
    for merge in np.linspace(0, 1, MERGE_STEPS)[1:-1]:  # part 5, the frames come together
        show(SLOW_MS, 5, step=1.0, merge=merge)
    for fade in np.linspace(0, 1, FADE_STEPS):  # ... and their mean appears
        show(SLOW_MS, 5, step=1.0, fade=fade)
    durations[-1] = PAUSE_MS * 1.5
    for fade in np.linspace(0, 1, FADE_STEPS):  # part 6, the map of signal-to-noise ratio
        show(SLOW_MS, 6, step=1.0, fade=fade)
    durations[-1] = HOLD_MS

    out = Path(__file__).parent / "figures" / "residual_combination.gif"
    # one palette for the whole animation: both colour maps in full, greys for the text, and the colours of the marks
    colours = [plt.get_cmap(name)(np.linspace(0, 1, 100))[:, :3] for name in ("inferno", "viridis")]
    colours += [np.repeat(np.linspace(0, 1, 52)[:, None], 3, axis=1), matplotlib.colors.to_rgba_array([RED, TRACK])[:, :3],
                np.array([[0.99, 0.99, 0.99], [0.83, 0.29, 0.36]])]
    palette = Image.new("P", (1, 1))
    palette.putpalette((np.concatenate(colours) * 255).round().astype(np.uint8).ravel().tolist())
    pictures = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
    pictures[0].save(out, save_all=True, append_images=pictures[1:], duration=durations, loop=0, optimize=True)
    at = np.unravel_index(snr.argmax(), snr.shape)
    print(f"highest S/N {snr.max():.1f} at {at[1] - HALF, at[0] - HALF}, planet at {np.round(places[0])}")
    print(out, f"{len(pictures)} pictures, {sum(durations) / 1000:.0f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
