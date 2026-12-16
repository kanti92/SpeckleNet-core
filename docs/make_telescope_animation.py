"""Figure 1 of the README: a telescope observation, the image sequence that comes out of it.

A short animation (GIF) on a card, as the other README figures. A large telescope points at a star, its light goes
through a coronagraph to a camera and an image sequence comes out, frame after frame, stacked in time. The star, the
speckle noise and a planet are then pointed at in the front frame.

The frames are a small simulation, meant as an illustration, of a sequence at one wavelength. The speckle field
comes from static aberrations of the optics, plus a small part that changes from one exposure to the next, behind a
perfect coronagraph, and a faint planet rotates around the star with the sky.

    python docs/make_telescope_animation.py --theme dark
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import maximum_filter, shift  # noqa: E402

N, NPUP = 256, 64  # array and pupil diameter in pixels, so one resolution element is N / NPUP = 4 pixels
N_FRAMES, ROTATION = 40, 90.0  # exposures and total rotation of the sky (degrees)
STATIC_RMS, CHANGING_RMS = 0.35, 0.10  # phase aberrations in radians, fixed and changing between exposures
RADIUS, START_ANGLE, PLANET = 50.0, 195.0, 2.8e-5  # planet: separation (pixels), first angle, brightness
HALF = 80  # half width of the images in pixels
DX, DY = 24.0, 17.0  # the step from one frame to the one behind it, in the drawing
SHOWN = (0, 10, 20, 30, 39)  # the frames drawn, in time order, the last one in front
SIZE = 1.5  # the frames are drawn this much larger than HALF
SLOW_MS, PAUSE_MS, FRAME_MS = 190, 1800, 450  # duration of the pictures of the animation
TRACK = "#7fe3ff"
THEMES = {  # light for the light theme of GitHub, dark for its dark theme (background #0d1117)
    "light": dict(bg="white", title="black", text="0.15", line="0.2", dash="0.78", sub="#59636e", mark="#0b7fa6",
                  card="#f6f8fa", border="#d0d7de", accent="#1f6feb", arrow="#1f6feb", ray="#c99a06"),
    "dark": dict(bg="#0d1117", title="#e6edf3", text="#e6edf3", line="#8b949e", dash="#484f58", sub="#8b949e",
                 mark=TRACK, card="#161b22", border="#30363d", accent="#1f6feb", arrow="#e6edf3", ray="#fcffa4"),
}
T = dict(THEMES["light"])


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


def observe():
    """The simulated sequence and the orientation of the sky in every exposure."""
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
    return np.array(frames), angles


def main(out):
    frames, angles = observe()
    cut = slice(N // 2 - HALF, N // 2 + HALF)
    shown = [np.sqrt(np.clip(frames[k][cut, cut], 0, None)) for k in SHOWN]
    bright = np.percentile(frames[0][cut, cut], 99.7) ** 0.5
    tracked = bright_speckles(frames.mean(axis=0))
    planet = np.array(planet_position(angles[SHOWN[-1]]))  # in the front frame

    xlim, ylim = (-275, 1765.0 + 1.5 * HALF + 50), (-25, 445)
    margin, inch = 0.1, 15.6 / 1870  # inches, and inches per unit of the drawing
    width, height = inch * (xlim[1] - xlim[0]), inch * (ylim[1] - ylim[0])
    fig = plt.figure(figsize=(width, height), facecolor=T["bg"])
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    fig.patches.append(FancyBboxPatch((margin, margin), width - 2 * margin, height - 2 * margin,
                                      boxstyle="round,pad=0,rounding_size=0.12", transform=fig.dpi_scale_trans,
                                      fc=T["card"], ec=T["border"], lw=1.2, zorder=-1))
    x0, y0 = 760.0, 160.0  # centre of the front frame
    n = len(SHOWN)

    def place(u, v, depth):
        """Drawing coordinates of the point (u, v) of the frame at ``depth`` (0 front, n - 1 back)."""
        return x0 + SIZE * np.asarray(u) + DX * depth, y0 + SIZE * np.asarray(v) + DY * depth

    def lay(img, depth, alpha=1.0, marks=False):
        sheet = Affine2D().scale(SIZE).translate(*place(0, 0, depth)) + ax.transData
        z = 10 * (n - depth)
        ax.imshow(img, origin="lower", extent=[-HALF, HALF, -HALF, HALF], transform=sheet, zorder=z, alpha=alpha,
                  cmap="inferno", vmin=0, vmax=bright)
        ax.add_patch(plt.Rectangle((-HALF, -HALF), 2 * HALF, 2 * HALF, fill=False, ec=T["line"], lw=1.0,
                                   transform=sheet, zorder=z + 1, alpha=alpha))
        ax.add_patch(plt.Circle((0, 0), 7, color="#3a3a3a", transform=sheet, zorder=z + 1, alpha=alpha))
        if marks:
            ax.add_patch(plt.Circle(planet, 9, fill=False, ec="white", lw=1.6, transform=sheet, zorder=z + 2))
            for at in tracked:
                ax.add_patch(plt.Rectangle(at - 6, 12, 12, fill=False, ec=TRACK, lw=1.4, transform=sheet,
                                           zorder=z + 2))

    def telescope(x, y, star):
        """A large telescope on an alt-azimuth fork mount standing at (x, y), its open tube pointed at ``star``.
        Returns the two ends of its top ring, where the light of the star comes in."""
        line, fill = dict(color=T["sub"], lw=1.6, zorder=50), dict(fc=T["card"], ec=T["sub"], lw=1.6, zorder=47)
        ax.plot([x - 150, x + 150], [y, y], **line)  # the ground
        ax.add_patch(plt.Polygon([(x - 50, y), (x + 50, y), (x + 34, y + 55), (x - 34, y + 55)], **fill))  # pier
        ax.add_patch(plt.Rectangle((x - 60, y + 55), 120, 12, **fill))  # the turntable
        pivot = np.array([x, y + 135.0])
        u = np.subtract(star, pivot) / np.hypot(*np.subtract(star, pivot))
        nrm = np.array([-u[1], u[0]])
        bottom, ring, half = pivot - 50 * u, pivot + 165 * u, 44.0
        for side in (-1, 1):  # the arms of the fork
            ax.add_patch(plt.Polygon([(x + side * 50 - 7, y + 67), (x + side * 50 + 7, y + 67),
                                      (x + side * 50 + 5, y + 142), (x + side * 50 - 5, y + 142)], **fill))
        corners = [bottom - half * nrm, bottom + half * nrm, ring + half * nrm, ring - half * nrm]
        ax.add_patch(plt.Polygon(corners, fc=T["card"], ec="none", zorder=48))  # the tube hides the fork behind it
        for side in (-1, 1):  # the rails of the tube and its truss
            ax.plot(*zip(bottom + side * half * nrm, ring + side * half * nrm), **line)
        for t0, t1 in ((0.0, 0.33), (0.33, 0.66), (0.66, 1.0)):
            a0, a1 = bottom + (ring - bottom) * t0, bottom + (ring - bottom) * t1
            ax.plot(*zip(a0 - half * nrm, a1 + half * nrm), color=T["sub"], lw=0.9, zorder=50)
            ax.plot(*zip(a0 + half * nrm, a1 - half * nrm), color=T["sub"], lw=0.9, zorder=50)
        ax.plot(*zip(bottom - (half + 6) * nrm, bottom + (half + 6) * nrm), color=T["title"], lw=4.5, zorder=51)
        ax.plot(*zip(ring - (half + 5) * nrm, ring + (half + 5) * nrm), color=T["sub"], lw=3.5, zorder=51)
        ax.add_patch(plt.Circle(pivot, 7, **fill))
        return ring - half * nrm, ring + half * nrm

    def picture(ray=0.0, beam=0.0, count=0, labels=0):
        """The light of the star comes down to the telescope (``ray``, 0 to 1), goes on to the camera (``beam``),
        ``count`` frames of the sequence come out and ``labels`` of the three pointers are written."""
        for artist in ax.images + ax.patches + ax.lines + ax.texts:
            artist.remove()
        ax.add_patch(plt.Circle((-215, 405), 19, color=T["accent"], zorder=400))
        ax.text(-215, 405, "1", fontsize=17, fontweight="bold", ha="center", va="center", color="white", zorder=401)
        ax.text(-180, 405, "What does a telescope observation look like?", fontsize=21, fontweight="bold", ha="left", va="center", color=T["title"])
        ax.text(-180, 368, "an image sequence of a star taken through a coronagraph, up to 200 frames over one night at two wavelengths", fontsize=13.5,
                ha="left", va="center", color=T["sub"])
        star = np.array([500.0, 340.0])
        ends = telescope(220.0, 20.0, star)
        ax.plot(*star, marker="*", markersize=22, color="#fcffa4", mec="#f8a53a", zorder=60)
        for end in ends:  # the light of the star, down to the telescope
            ax.plot(*zip(star, star + (end - star) * ray), color=T["ray"], lw=1.3, ls=(0, (4, 3)), zorder=55)
        if beam > 0:  # from the telescope to the camera
            start, stop = np.array([300.0, 70.0]), np.array([x0 - SIZE * HALF - 14, y0 - 40])
            ax.add_patch(FancyArrowPatch(start, start + (stop - start) * beam, arrowstyle="-|>", mutation_scale=18,
                                         lw=2.0, color=T["title"], zorder=60, connectionstyle="arc3,rad=0.2"))
            if beam == 1:
                ax.text((start[0] + stop[0]) / 2 + 10, (start[1] + stop[1]) / 2 - 45, "coronagraph\nand camera",
                        fontsize=12, ha="center", va="top", color=T["sub"], linespacing=1.2)
        # the frames come out one after the other, the newest in front, the older ones pushed back
        for i in range(count):
            depth = count - 1 - i  # shown[i] is the i-th frame in time
            lay(shown[i], depth, marks=labels > 0 and depth == 0)
        if count == 0:
            ax.plot(*place([-HALF, HALF, HALF, -HALF, -HALF], [-HALF, -HALF, HALF, HALF, -HALF], 0),
                    color=T["dash"], lw=1.1, ls=(0, (4, 3)))
        if count == n:  # the time axis along the stack
            a, b = np.add(place(HALF, -HALF, 0), (18, -14)), np.add(place(HALF, -HALF, n - 1), (18, -14))
            ax.add_patch(FancyArrowPatch(b, a, arrowstyle="-|>", mutation_scale=14, lw=1.4, color=T["sub"],
                                         zorder=300))
            ax.text((a[0] + b[0]) / 2 + 10, (a[1] + b[1]) / 2 - 6, "time", fontsize=12, ha="left", va="top",
                    color=T["sub"])
        at = dict(speckle=place(*tracked[0], 0), star=place(0, 0, 0), planet=place(*planet, 0))
        tx = x0 + SIZE * HALF + DX * (n - 1) + 120
        rows = [("speckle", y0 + 115, "Speckle noise (squares)", "starlight scattered by the optics, same size and\n"
                 "shape as a planet, it changes slowly in time", T["mark"]),
                ("star", y0 - 85, "The star", "at the centre, behind the coronagraph", T["title"]),
                ("planet", y0 + 10, "A planet (circle)", "faint, hidden in the noise", T["title"])]
        for key, ty, title, note, colour in rows[:labels]:
            ax.add_patch(FancyArrowPatch((tx - 12, ty), at[key], arrowstyle="-|>", mutation_scale=16, lw=1.6,
                                         color=T["arrow"], shrinkB=10, zorder=300, connectionstyle="arc3,rad=0.15"))
            ax.text(tx, ty, title, fontsize=15, fontweight="bold", ha="left", va="center", color=colour)
            ax.text(tx, ty - 18, note, fontsize=12.5, ha="left", va="top", color=T["sub"], linespacing=1.2)
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    colours = [plt.get_cmap("inferno")(np.linspace(0, 1, 120))[:, :3], np.repeat(np.linspace(0, 1, 40)[:, None], 3,
                                                                                 axis=1),
               matplotlib.colors.to_rgba_array([TRACK, "#fcffa4", "#f8a53a"])[:, :3],
               matplotlib.colors.to_rgba_array([T[k] for k in ("bg", "title", "line", "sub", "mark", "card", "border",
                                                                "accent", "arrow", "dash", "ray")])[:, :3]]
    palette = Image.new("P", (1, 1))
    palette.putpalette((np.concatenate(colours) * 255).round().astype(np.uint8).ravel().tolist())

    steps = [(picture(), 1200)]  # the telescope and the star
    steps += [(picture(ray=r), SLOW_MS) for r in np.linspace(0, 1, 8)[1:]]
    steps += [(picture(ray=1, beam=b), SLOW_MS) for b in np.linspace(0, 1, 7)[1:]]
    steps += [(picture(ray=1, beam=1, count=c), FRAME_MS) for c in range(1, n + 1)]
    steps[-1] = (steps[-1][0], PAUSE_MS)
    steps += [(picture(ray=1, beam=1, count=n, labels=k), PAUSE_MS) for k in (1, 2, 3)]
    pictures, durations = zip(*steps)
    pictures = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
    pictures[0].save(out, save_all=True, append_images=pictures[1:], duration=list(durations), optimize=True)
    print(out, f"{len(pictures)} pictures, {sum(durations) / 1000:.0f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theme", default="light", choices=("light", "dark"))
    ap.add_argument("--out", default=None, help="docs/figures/telescope_observation[_dark].gif when not given")
    args = ap.parse_args()
    T.update(THEMES[args.theme])
    dark = "_dark" if args.theme == "dark" else ""
    main(Path(args.out) if args.out else Path(__file__).parent / "figures" / f"telescope_observation{dark}.gif")
