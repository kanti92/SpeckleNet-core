#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The one object that travels through the pipeline, an angular-differential-imaging sequence with
    everything the later stages need to know about it. It is produced by data.io, transformed in
    place of its arrays by data.clean and data.normalize, written to the training file by
    data.build, and read back by inference and evaluation. No stage keeps state outside of it.
"""

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass
class ADICube:
    """An ADI sequence.

    cube        (C, T, H, W) float32, C spectral bands (channels), T frames, the star at the frame
                centre as given by vip_hci.var.frame_center
    angles      (T,) parallactic angles in degrees, in the convention of vip_hci.preproc.cube_derotate
                (a frame is derotated by -angle to put north up)
    psf         (C, h, w) off-axis PSF normalised with vip_hci.fm.normalize_psf (unit flux in a
                1-FWHM aperture), odd size
    fwhm        full width at half maximum of the PSF in pixels, one value for all bands, not rounded
    pixel_scale plate scale in milliarcseconds per pixel
    star_flux   (C,) flux of the raw (un-normalised) PSF in a 1-FWHM aperture, the unit of contrast
    bands       names of the channels, e.g. ("H2", "H3")
    name        identifier of the sequence (folder or file stem), never a catalogue name by itself
    meta        anything else (header keywords, cleaning report, normalisation statistics); JSON-able
    """

    cube: np.ndarray
    angles: np.ndarray
    psf: np.ndarray
    fwhm: float
    pixel_scale: float
    star_flux: np.ndarray
    bands: tuple = ("band0",)
    name: str = "cube"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.cube = np.asarray(self.cube, dtype=np.float32)
        self.angles = np.asarray(self.angles, dtype=np.float64)
        self.psf = np.asarray(self.psf, dtype=np.float32)
        self.star_flux = np.atleast_1d(np.asarray(self.star_flux, dtype=np.float64))
        if self.cube.ndim == 3:
            self.cube = self.cube[None]
        if self.psf.ndim == 2:
            self.psf = self.psf[None]
        self.bands = tuple(self.bands)
        if len(self.bands) != self.cube.shape[0]:
            raise ValueError(f"{len(self.bands)} band names for a cube with {self.cube.shape[0]} channels")
        if self.angles.shape != (self.cube.shape[1],):
            raise ValueError(f"angles has shape {self.angles.shape}, cube has {self.cube.shape[1]} frames")
        if self.psf.shape[0] != self.cube.shape[0]:
            raise ValueError("one PSF per band is required")
        if self.star_flux.shape != (self.cube.shape[0],):
            raise ValueError("one star flux per band is required")

    # -- convenience ---------------------------------------------------------------------------
    @property
    def n_bands(self):
        return self.cube.shape[0]

    @property
    def n_frames(self):
        return self.cube.shape[1]

    @property
    def size(self):
        return self.cube.shape[-1]

    @property
    def center(self):
        """(cy, cx) of the star, the VIP convention for the frame size."""
        from vip_hci.var import frame_center
        return frame_center(self.cube[0, 0])

    def mas_to_px(self, mas):
        return np.asarray(mas, float) / self.pixel_scale

    def px_to_mas(self, px):
        return np.asarray(px, float) * self.pixel_scale

    def with_cube(self, cube, **meta):
        """A copy with a new cube array (and optional meta entries); the rest is shared."""
        return replace(self, cube=cube, meta={**self.meta, **meta})

    def select_frames(self, idx):
        idx = np.asarray(idx)
        return replace(self, cube=self.cube[:, idx], angles=self.angles[idx])

    def to_dict(self):
        """Arrays and scalars for np.savez / h5py; meta goes as a JSON string."""
        import json
        return {"cube": self.cube, "angles": self.angles, "psf": self.psf, "fwhm": self.fwhm,
                "pixel_scale": self.pixel_scale, "star_flux": self.star_flux, "bands": np.array(self.bands),
                "name": self.name, "meta": json.dumps(self.meta, default=str)}

    @classmethod
    def from_dict(cls, d):
        import json
        meta = d["meta"]
        meta = json.loads(str(meta)) if not isinstance(meta, dict) else meta
        return cls(cube=d["cube"], angles=d["angles"], psf=d["psf"], fwhm=float(d["fwhm"]),
                   pixel_scale=float(d["pixel_scale"]), star_flux=d["star_flux"],
                   bands=tuple(str(b) for b in np.atleast_1d(d["bands"])), name=str(d["name"]), meta=meta)
