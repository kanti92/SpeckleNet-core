"""Animation of the README: the residual frames of an ADI sequence, rotated back and combined.

The same small simulation as ``make_subtraction_figure.py``. The speckle model is the median of the sequence and
the residual of an exposure is the exposure minus that model. The animation goes through the 40 exposures.

- Left: the residual of the exposure as recorded, with the planet somewhere along its arc.
- Centre: the same residual being rotated back by the angle the sky has turned since the first exposure.
- Right: the mean of the residuals rotated back so far. The planet always falls at the same place and stays,
  the noise falls at different places and fades.

Four exposures are shown slowly, with the rotation in steps, and the others quickly.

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
from scipy.ndimage import map_coordinates, shift  # noqa: E402

N, NPUP = 256, 64  # array and pupil diameter in pixels, so one resolution element is N / NPUP = 4 pixels
N_FRAMES, ROTATION = 40, 90.0  # exposures and total rotation of the sky (degrees)
STATIC_RMS, CHANGING_RMS = 0.35, 0.05  # phase aberrations in radians, fixed and changing between exposures
RADIUS, START_ANGLE, PLANET = 50.0, 195.0, 5e-4  # planet: separation (pixels), first angle, brightness
HALF, VIEW = 80, 128  # half width of the images and of the panels, which leave room for a rotated image
SLOW, STEPS = (0, 13, 26, 39), 7  # exposures shown slowly, and the steps of their rotation
FAST_MS, SLOW_MS, HOLD_MS = 110, 170, 2600  # duration of the pictures of the animation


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
    scale = np.percentile(np.abs(residuals[SLOW[1]][cut, cut]), 99.7)
    shown = dict(origin="lower", cmap="inferno", extent=[-HALF, HALF, -HALF, HALF], vmin=-scale, vmax=scale)
    arc = np.linspace(angles[0], angles[-1], 100)

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), facecolor="white")
    fig.subplots_adjust(left=0.0, right=1.0, top=0.98, bottom=0.0, wspace=0.2)
    for ax in axes:
        ax.set_xlim(-VIEW, VIEW)
        ax.set_ylim(-VIEW, VIEW)
        ax.set_aspect("equal")
        ax.axis("off")
    title = dict(fontsize=13.5, fontweight="bold", ha="center", va="bottom")
    note = dict(fontsize=12, ha="center", va="top", color="0.15")
    for left, right, text in zip(axes[:2], axes[1:], ("rotate back", "add")):  # what happens between the panels
        x = (left.get_position().x1 + right.get_position().x0) / 2
        fig.add_artist(FancyArrowPatch((x - 0.032, 0.49), (x + 0.032, 0.49), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=22, lw=2.2, color="0.15"))
        fig.text(x, 0.535, text, fontsize=12.5, ha="center", va="bottom", color="0.15")

    def picture(k, step, count, mean):
        """One picture: exposure k, rotated back by the fraction ``step`` of its angle, and the mean of ``count``."""
        for ax in axes:
            for artist in ax.images + ax.patches + ax.lines + ax.texts:
                artist.remove()
        frame = residuals[k][cut, cut]
        at = turned[k] * step  # rotation applied so far
        # as recorded
        ax = axes[0]
        ax.imshow(frame, **shown)
        ax.plot(*planet_position(arc), color="white", lw=1.1, ls=(0, (3, 2)))
        ax.add_patch(plt.Circle(planet_position(angles[k]), 9, fill=False, ec="white", lw=1.6))
        ax.add_patch(plt.Circle((0, 0), 7, color="#3a3a3a"))
        ax.text(0, VIEW - 12, f"Residual of exposure {k + 1} of {N_FRAMES}", **title)
        ax.text(0, -HALF * 2**0.5 - 2, f"the sky has rotated by {turned[k]:.0f}\N{DEGREE SIGN}", **note)
        # being rotated back, the whole picture turns
        ax = axes[1]
        turn = Affine2D().rotate_deg(-at) + ax.transData
        ax.imshow(frame, **shown, transform=turn)
        ax.add_patch(plt.Rectangle((-HALF, -HALF), 2 * HALF, 2 * HALF, fill=False, ec="0.2", lw=1.2, transform=turn))
        ax.plot(*planet_position(arc), color="white", lw=1.1, ls=(0, (3, 2)), transform=turn)
        ax.add_patch(plt.Circle(planet_position(angles[k]), 9, fill=False, ec="white", lw=1.6, transform=turn))
        ax.add_patch(plt.Circle((0, 0), 7, color="#3a3a3a"))
        if at > 1:  # the turn made so far, drawn outside the picture from its starting corner
            sweep = np.radians(45 - np.linspace(0, at, 60))
            r = HALF * 2**0.5 + 2
            ax.plot(r * np.cos(sweep), r * np.sin(sweep), color="#d1495b", lw=2.2)
            ax.annotate("", xy=(r * np.cos(sweep[-1]), r * np.sin(sweep[-1])),
                        xytext=(r * np.cos(sweep[-3]), r * np.sin(sweep[-3])),
                        arrowprops=dict(arrowstyle="-|>", color="#d1495b", lw=2.2, mutation_scale=18))
        ax.text(0, VIEW - 12, "Rotated back", **title)
        ax.text(0, -HALF * 2**0.5 - 2, f"by {at:.0f}\N{DEGREE SIGN}", fontsize=12, ha="center", va="top",
                color="#d1495b", fontweight="bold")
        # the combination so far
        ax = axes[2]
        if count:
            ax.imshow(mean, **shown)
        ax.add_patch(plt.Rectangle((-HALF, -HALF), 2 * HALF, 2 * HALF, fill=False, ec="0.2", lw=1.2))
        ax.add_patch(plt.Circle(planet_position(angles[0]), 9, fill=False, ec="white" if count else "0.6", lw=1.6))
        ax.add_patch(plt.Circle((0, 0), 7, color="#3a3a3a"))
        ax.text(0, VIEW - 12, "Final image", **title)
        ax.text(0, -HALF * 2**0.5 - 2, f"mean of {count} rotated residual{'s' if count != 1 else ''}", **note)
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    pictures, durations = [], []
    total = np.zeros((N, N))
    for k in range(N_FRAMES):
        before = (k, total[cut, cut] / max(k, 1))
        if k in SLOW:
            for step in np.linspace(0, 1, STEPS):
                pictures.append(picture(k, step, *before))
                durations.append(SLOW_MS * (3 if step in (0, 1) else 1))
        total += rotate_back(residuals[k], turned[k])
        pictures.append(picture(k, 1.0, k + 1, total[cut, cut] / (k + 1)))
        durations.append(SLOW_MS * 4 if k in SLOW else FAST_MS)
    durations[-1] = HOLD_MS

    out = Path(__file__).parent / "figures" / "residual_combination.gif"
    palette = pictures[-1].quantize(colors=128, dither=Image.Dither.NONE)
    pictures = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
    pictures[0].save(out, save_all=True, append_images=pictures[1:], duration=durations, loop=0, optimize=True)
    print(out, f"{len(pictures)} pictures, {sum(durations) / 1000:.0f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
