#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    From a list of cubes to the training file. The builder cleans every cube, caps its frames, splits
    the cubes by name, fits the normaliser on the training cubes only, and writes the normalised frames
    with their context channels (and optionally patches) to one HDF5 file, cube by cube so that the
    whole dataset never sits in memory. The meta block records everything needed to reproduce the
    preprocessing on a new cube at inference and to recover the parallactic angle of every row from its
    cube_id and frame_idx.
"""

import json
import time
from pathlib import Path

import h5py
import numpy as np

from ..types import ADICube
from .clean import cap_frames
from .context import context_channel_names, cube_context
from .io import cube_name, read_cube, read_npz, sphere_dc_paths
from .normalize import Normalizer
from .patches import extract_patches
from .split import split_cubes

LAYOUT_VERSION = "1.0"
SPLITS = ("train", "valid", "test")


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)


def _append(group, name, array, store_dtype=None):
    """Append ``array`` along the first axis of a resizable dataset, creating it on first use."""
    array = np.asarray(array)
    if store_dtype is not None:
        array = array.astype(store_dtype)
    if name not in group:
        group.create_dataset(name, data=array, maxshape=(None,) + array.shape[1:], chunks=(1,) + array.shape[1:]
                             if array.ndim > 1 else True)
        return
    ds = group[name]
    n = ds.shape[0]
    ds.resize(n + array.shape[0], axis=0)
    ds[n:] = array


def load_cube(item):
    """An ADICube from an ADICube, a ``.npz`` written by :func:`io.write_npz`, or a folder in the
    SPHERE Data Centre layout."""
    if isinstance(item, ADICube):
        return item
    path = Path(item)
    if path.is_dir():
        return read_cube(*sphere_dc_paths(path), name=cube_name(path))
    if path.suffix == ".npz":
        return read_npz(path)
    raise ValueError(f"cannot load a cube from {path}")


def read_meta(path):
    """The meta block of a dataset file."""
    with h5py.File(str(path), "r") as f:
        return json.loads(f["meta"][()])


class DatasetBuilder:
    """Build the HDF5 training file.

    Parameters
    ----------
    cleaner : Cleaner or None
        Applied to every cube; ``None`` takes the cubes as they are.
    normalizer : Normalizer or None
        Fitted on the training cubes when not fitted yet (the default normaliser otherwise).
    context : bool or dict
        Append the context channels of :func:`context.cube_context` (a dict passes its parameters).
    frames : bool
        Write the full frames.
    patches : dict or None
        Parameters of :func:`patches.extract_patches` (``size``, ``n_per_frame``, ``r_in_fwhm``,
        ``r_out``) to write patches as well.
    max_frames : int or None
        Final cap on the frames of a cleaned cube, evenly spread.
    val_frac, test_frac, seed : float, float, int
        The split by cube (:func:`split.split_cubes`); ``seed`` also seeds the patch centres.
    store_dtype : str
        dtype of the frames and patches on disk (float16 halves the file; normalised values are of
        order one, far above its precision).
    """

    def __init__(self, cleaner=None, normalizer=None, context=True, frames=True, patches=None, max_frames=200,
                 val_frac=0.15, test_frac=0.0, seed=0, store_dtype="float16"):
        self.cleaner = cleaner
        self.normalizer = normalizer if normalizer is not None else Normalizer()
        self.context = {} if context is True else (dict(context) if context else None)
        self.frames = bool(frames)
        self.patches = None if patches is None else dict(patches)
        self.max_frames = max_frames
        self.val_frac, self.test_frac, self.seed = float(val_frac), float(test_frac), int(seed)
        self.store_dtype = str(store_dtype)
        if not self.frames and self.patches is None:
            raise ValueError("nothing to write: frames=False and patches=None")

    def prepare(self, cubes):
        """Load, clean and cap the cubes. Returns ``(cleaned, dropped)`` with ``dropped`` the names and
        reasons of the cubes left out (a broken centring, no frame left)."""
        cleaned, dropped = [], {}
        for item in cubes:
            adi = load_cube(item)
            if self.cleaner is not None:
                adi = self.cleaner.run(adi)
            centre = adi.meta.get("clean", {}).get("centre")
            if centre is not None and centre.get("status") == "broken":
                dropped[adi.name] = f"star {centre['offset']:.1f} px off the centre"
                continue
            adi = cap_frames(adi, self.max_frames)
            if adi.n_frames == 0:
                dropped[adi.name] = "no frame left after cleaning"
                continue
            cleaned.append(adi)
        names = [adi.name for adi in cleaned]
        if len(set(names)) != len(names):
            raise ValueError("cube names must be unique")
        if not cleaned:
            raise ValueError("no cube left to write")
        for adi in cleaned[1:]:
            if adi.bands != cleaned[0].bands:
                raise ValueError(f"{adi.name} has bands {adi.bands}, expected {cleaned[0].bands}")
            if adi.size != cleaned[0].size and self.frames:
                raise ValueError(f"{adi.name} has frames of {adi.size} px, expected {cleaned[0].size} "
                                 "(use Cleaner(fov_size=...))")
            if not np.isclose(adi.pixel_scale, cleaned[0].pixel_scale):
                raise ValueError(f"{adi.name} has a pixel scale of {adi.pixel_scale}, "
                                 f"expected {cleaned[0].pixel_scale}")
        return cleaned, dropped

    def build(self, cubes, out_path):
        """Write the dataset of ``cubes`` (ADICubes, ``.npz`` files or data-centre folders) to ``out_path``."""
        t0 = time.time()
        out_path = Path(out_path)
        cleaned, dropped = self.prepare(cubes)
        split = split_cubes([adi.name for adi in cleaned], self.val_frac, self.test_frac, self.seed)
        side = {name: s for s, names in split.items() for name in names}
        train = [adi for adi in cleaned if side[adi.name] == "train"]
        if not self.normalizer.fitted:
            self.normalizer.fit(train if train else cleaned)
        bands = list(cleaned[0].bands)
        channel_names = bands + (context_channel_names(bands) if self.context is not None else [])
        by_name = sorted(cleaned, key=lambda a: a.name)
        cube_id = {adi.name: i for i, adi in enumerate(by_name)}

        meta = {
            "version": LAYOUT_VERSION,
            "bands": bands,
            "channel_names": channel_names,
            "n_bands": len(bands),
            "size": int(cleaned[0].size),
            "pixel_scale": float(cleaned[0].pixel_scale),
            "cube_names": {cube_id[a.name]: a.name for a in by_name},
            "split": side,
            "angles": {cube_id[a.name]: a.angles.tolist() for a in by_name},
            "fwhm": {cube_id[a.name]: float(a.fwhm) for a in by_name},
            "star_flux": {cube_id[a.name]: a.star_flux.tolist() for a in by_name},
            "clean": None if self.cleaner is None else self.cleaner.to_dict(),
            "clean_reports": {cube_id[a.name]: a.meta.get("clean", {}) for a in by_name},
            "normalizer": self.normalizer.to_dict(),
            "context": self.context,
            "frames": self.frames,
            "patches": self.patches,
            "max_frames": self.max_frames,
            "split_params": {"val_frac": self.val_frac, "test_frac": self.test_frac, "seed": self.seed},
            "store_dtype": self.store_dtype,
            "dropped": dropped,
        }

        with h5py.File(str(out_path), "w") as f:
            for adi in by_name:
                cid = cube_id[adi.name]
                grp = f.require_group(side[adi.name])
                norm = self.normalizer.transform(adi)
                if self.frames:
                    x = np.transpose(norm.cube, (1, 0, 2, 3))                               # (T, C, H, W)
                    if self.context is not None:
                        ctx = np.transpose(cube_context(norm, **self.context), (1, 0, 2, 3))
                        x = np.concatenate([x, ctx], axis=1)
                    _append(grp, "frames", x, self.store_dtype)
                    _append(grp, "cube_id", np.full(adi.n_frames, cid, dtype=np.int32))
                    _append(grp, "frame_idx", np.arange(adi.n_frames, dtype=np.int32))
                    _append(grp, "angle", adi.angles.astype(np.float32))
                if self.patches is not None:
                    # one stream per cube, so the patches of a cube do not depend on the other cubes
                    rng = np.random.default_rng([self.seed, cid])
                    patches, centres, frame_idx = extract_patches(norm, rng=rng, **self.patches)
                    _append(grp, "patches", patches, self.store_dtype)
                    _append(grp, "patch_cube_id", np.full(len(patches), cid, dtype=np.int32))
                    _append(grp, "patch_frame_idx", frame_idx.astype(np.int32))
                    _append(grp, "patch_centre", centres.astype(np.int32))
            meta["sizes"] = {s: int(f[s]["frames" if self.frames else "patches"].shape[0]) for s in SPLITS if s in f}
            meta["elapsed_s"] = float(time.time() - t0)
            f.create_dataset("meta", data=json.dumps(meta, default=_json_default))
        return out_path
