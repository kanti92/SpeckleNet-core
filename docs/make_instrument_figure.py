"""Figure of the README: the image of a star without correction, with adaptive optics, and with adaptive optics
and a coronagraph. A simple Fourier-optics simulation, meant as an illustration and not as an instrument model.

- Telescope: circular pupil of 8.2 m with a central obstruction of 1.1 m, observed at 1.65 micron.
- Atmosphere: von Karman phase screens (Fried parameter 0.15 m at 0.5 micron, outer scale 25 m). Each panel is the
  average of independent screens, that is, a long exposure.
- Adaptive optics: the spatial frequencies below the cut-off of a 40 x 40 actuator mirror are removed, except for a
  small residual. Static aberrations of 30 nm (the optics of the instrument) are not corrected.
- Coronagraph: a perfect coronagraph, which removes the coherent part of the wave in the pupil. The grey disc
  is the area hidden by its mask (radius 0.09 arcseconds).

    python docs/make_instrument_figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

N, NPUP = 512, 128  # array and pupil diameter in pixels, so one resolution element (lambda / D) is N / NPUP pixels
DIAMETER, OBSTRUCTION, WAVELENGTH = 8.2, 1.1, 1.65e-6  # metres
R0_500, OUTER_SCALE = 0.15, 25.0  # metres
ACTUATORS, AO_RESIDUAL, STATIC_NM = 40, 0.08, 30.0  # actuators across, residual variance (rad^2), static rms (nm)
N_SCREENS, HALF_FIELD, MASK = 60, 1.25, 0.0925  # screens per panel, half width and mask radius in arcseconds


def frequencies():
    """Spatial frequency of every Fourier mode, in cycles per metre."""
    k = np.fft.fftfreq(N, d=DIAMETER / NPUP)
    return np.hypot(*np.meshgrid(k, k))


def screen(psd, rng):
    """One random phase screen (radians) with the given power spectral density."""
    noise = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    dk = NPUP / (N * DIAMETER)
    return np.real(np.fft.fft2(noise * np.sqrt(psd) * dk))


def image(field):
    return np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2


def main():
    rng = np.random.default_rng(3)
    y, x = (np.mgrid[:N, :N] - N / 2 + 0.5) * DIAMETER / NPUP
    r = np.hypot(x, y)
    pupil = ((r <= DIAMETER / 2) & (r >= OBSTRUCTION / 2)).astype(float)
    inside = pupil > 0

    k = frequencies()
    r0 = R0_500 * (WAVELENGTH / 0.5e-6) ** 1.2
    psd = 0.023 * r0 ** (-5 / 3) * (k**2 + OUTER_SCALE**-2) ** (-11 / 6)
    psd[0, 0] = 0.0
    corrected = k < ACTUATORS / (2 * DIAMETER)  # what the deformable mirror can reach

    static_psd = np.where(k > 0, np.maximum(k, 1 / DIAMETER) ** -2.0, 0.0)
    static = screen(static_psd, rng)
    static *= STATIC_NM * 1e-9 * 2 * np.pi / WAVELENGTH / static[inside].std()

    peak = image(pupil).max()  # the star at the resolution limit of the telescope
    panels = {"seeing": 0.0, "ao": 0.0, "coronagraph": 0.0}
    for _ in range(N_SCREENS):
        phase = screen(psd, rng)
        spectrum = np.fft.fft2(phase)
        low = np.real(np.fft.ifft2(spectrum * corrected))
        high = phase - low
        low *= np.sqrt(AO_RESIDUAL) / low[inside].std()
        after_ao = high + low + static
        wave = pupil * np.exp(1j * after_ao)
        coherent = wave[inside].mean()
        panels["seeing"] += image(pupil * np.exp(1j * phase))
        panels["ao"] += image(wave)
        panels["coronagraph"] += image(wave - coherent * pupil)
    panels = {name: img / N_SCREENS / peak for name, img in panels.items()}

    pixel = np.degrees(WAVELENGTH / DIAMETER) * 3600 * NPUP / N  # arcseconds per pixel
    half = int(round(HALF_FIELD / pixel))
    cut = slice(N // 2 - half, N // 2 + half)
    extent = [-half * pixel, half * pixel, -half * pixel, half * pixel]
    titles = {"seeing": "No correction", "ao": "Adaptive optics", "coronagraph": "Adaptive optics and coronagraph"}

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5), facecolor="white")
    fig.subplots_adjust(left=0.01, right=0.9, top=0.9, bottom=0.03, wspace=0.03)
    for ax, (name, title) in zip(axes, titles.items()):
        shown = np.log10(np.clip(panels[name][cut, cut], 1e-7, None))
        im = ax.imshow(shown, origin="lower", cmap="inferno", vmin=-6, vmax=0, extent=extent)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.plot([-1.1, -0.6], [-1.08, -1.08], color="white", lw=2)
        ax.text(-0.85, -1.02, '0.5"', color="white", ha="center", va="bottom", fontsize=11)
        if name == "coronagraph":
            ax.add_patch(plt.Circle((0, 0), MASK, color="#3a3a3a"))
    cax = fig.add_axes([0.912, 0.03, 0.014, 0.87])
    bar = fig.colorbar(im, cax=cax, ticks=range(-6, 1))
    bar.ax.set_yticklabels([f"$10^{{{t}}}$" for t in range(-6, 1)])
    bar.set_label("intensity relative to the peak of a perfect image", fontsize=10.5)
    out = Path(__file__).parent / "figures" / "instrument_steps.png"
    fig.savefig(out, dpi=130)
    print(out, {name: f"{img.max():.2e}" for name, img in panels.items()})


if __name__ == "__main__":
    main()
