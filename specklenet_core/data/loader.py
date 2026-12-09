#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Reading the training file back as torch datasets. Items are dicts of tensors so that a batch
    carries, next to the frame, the parallactic angle and the provenance (cube_id, frame_idx) that
    the temporal loss and the per-cube diagnostics need. Reference frames are built on the fly from
    the other frames of the same cube in the split, which keeps the file small (they are n copies of the
    data). The samplers give every cube the same weight whatever its length, and the sequence sampler
    yields whole sequences of one cube spread over its field rotation for the temporal loss.
"""

import json

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler

from .context import TAG_NAMES, reference_frames_single, reference_indices, slot_channel_names

TORCH_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16,
                "float64": torch.float64}
REFERENCE_DEFAULTS = {"n": 8, "mode": "mosaic", "sep_mas": 500.0, "tags": True, "min_rot_fwhm": 1.0,
                      "annulus_fwhm": 1.0}


def _read_meta(h5_path):
    with h5py.File(str(h5_path), "r") as f:
        return json.loads(f["meta"][()])


def _read(h5_path, split, name):
    with h5py.File(str(h5_path), "r") as f:
        key = f"{split}/{name}"
        if key not in f:
            raise KeyError(f"{key} not in {h5_path}")
        return f[key][()]


def _channel_selection(meta, bands, context):
    """Indices and names of the channels to serve: the requested data bands, then their context
    channels (median, std) and the shared ``n_ref`` when the file has them and ``context`` is on."""
    names = list(meta["channel_names"])
    data_bands = list(meta["bands"])
    bands = data_bands if bands is None else [str(b) for b in bands]
    for b in bands:
        if b not in data_bands:
            raise ValueError(f"band {b!r} not in {data_bands}")
    idx = [names.index(b) for b in bands]
    if context and "n_ref" in names:
        idx += [names.index(f"{stat}_{b}") for stat in ("med", "std") for b in bands] + [names.index("n_ref")]
    return idx, [names[i] for i in idx], bands


class FrameDataset(Dataset):
    """Full frames of one split.

    Parameters
    ----------
    h5_path, split : path, {"train", "valid", "test"}
    bands : sequence of str, optional
        Data bands to serve (all by default); their context channels follow them.
    context : bool
        Serve the context channels when the file has them.
    reference : None, int or dict
        Reference frames built on the fly: a number of slots, or a dict with ``n``, ``mode``,
        ``sep_mas``, ``tags``, ``min_rot_fwhm``, ``annulus_fwhm`` (see :func:`context.reference_frames`).
    dtype : str
        dtype of the served tensors.
    in_memory : bool
        Load the frames once (in their stored dtype) or read them from the file per item.

    Items are dicts: ``x (Cin, H, W)``, ``angle``, ``cube_id``, ``frame_idx`` and ``ref (n, S, H, W)``
    when reference frames are requested. ``channel_names`` lists the channels of ``x`` and
    ``ref_channel_names`` those of one reference slot.
    """

    def __init__(self, h5_path, split, bands=None, context=True, reference=None, dtype="float32", in_memory=True):
        self.h5_path, self.split = str(h5_path), str(split)
        self.meta = _read_meta(h5_path)
        self.dtype = TORCH_DTYPES[str(dtype)]
        self.channel_idx, self.channel_names, self.bands = _channel_selection(self.meta, bands, context)
        self.n_bands = len(self.bands)
        self.cube_ids = _read(h5_path, split, "cube_id").astype(np.int64)
        self.frame_idx = _read(h5_path, split, "frame_idx").astype(np.int64)
        self.angles = _read(h5_path, split, "angle").astype(np.float32)
        self.cube_rotation = np.zeros_like(self.angles)
        for cid in np.unique(self.cube_ids):
            rows = self.cube_ids == cid
            self.cube_rotation[rows] = np.ptp(self.angles[rows]) if rows.sum() > 1 else 0.0
        self.size = int(self.meta["size"])
        self.in_memory = bool(in_memory)
        self._frames = _read(h5_path, split, "frames") if self.in_memory else None
        self._file = None
        self.ref_cfg = None
        self.ref_channel_names = []
        if reference:
            cfg = {"n": int(reference)} if isinstance(reference, (int, np.integer)) else dict(reference)
            self.ref_cfg = {**REFERENCE_DEFAULTS, **cfg}
            self.ref_channel_names = slot_channel_names(self.bands, self.ref_cfg["tags"])
            self._cubes = {}
            for cid in np.unique(self.cube_ids):
                rows = np.flatnonzero(self.cube_ids == cid)
                rows = rows[np.argsort(self.frame_idx[rows], kind="stable")]
                self._cubes[int(cid)] = {"rows": rows, "pos": {int(r): k for k, r in enumerate(rows)},
                                         "angles": self.angles[rows].astype(np.float64),
                                         "fwhm": float(self.meta["fwhm"][str(cid)]), "idx": None}

    def __len__(self):
        return self.cube_ids.shape[0]

    def _raw(self, i):
        """Stored row ``i`` as numpy, all channels."""
        if self._frames is not None:
            return self._frames[i]
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")       # opened lazily, once per worker
        return self._file[f"{self.split}/frames"][i]

    def _reference(self, i):
        cube = self._cubes[int(self.cube_ids[i])]
        cfg = self.ref_cfg
        if cube["idx"] is None:
            sep_px = cfg["sep_mas"] / float(self.meta["pixel_scale"])
            cube["idx"] = reference_indices(cube["angles"], cube["fwhm"], self.size, cfg["n"], cfg["mode"], sep_px,
                                            cfg["min_rot_fwhm"], cfg["annulus_fwhm"])
        data_idx = self.channel_idx[: self.n_bands]

        def fetch(k):
            rows = cube["rows"][np.asarray(k)]
            return np.stack([np.asarray(self._raw(int(r)), dtype=np.float32)[data_idx] for r in rows])

        return reference_frames_single(fetch, cube["angles"], cube["fwhm"], cube["pos"][int(i)], cfg["n"], self.size,
                                       self.n_bands, cfg["mode"], tags=cfg["tags"], precomputed=cube["idx"])

    def __getitem__(self, i):
        i = int(i)
        x = torch.as_tensor(np.asarray(self._raw(i), dtype=np.float32)[self.channel_idx]).to(self.dtype)
        item = {"x": x, "angle": torch.tensor(float(self.angles[i]), dtype=torch.float32),
                "cube_id": torch.tensor(int(self.cube_ids[i])), "frame_idx": torch.tensor(int(self.frame_idx[i]))}
        if self.ref_cfg is not None:
            item["ref"] = torch.as_tensor(self._reference(i)).to(self.dtype)
        return item


class PatchDataset(Dataset):
    """Patches of one split: items ``x (C, p, p)``, ``angle``, ``cube_id``, ``frame_idx``, ``centre (2,)``."""

    def __init__(self, h5_path, split, bands=None, dtype="float32", in_memory=True):
        self.h5_path, self.split = str(h5_path), str(split)
        self.meta = _read_meta(h5_path)
        self.dtype = TORCH_DTYPES[str(dtype)]
        data_bands = list(self.meta["bands"])
        self.bands = data_bands if bands is None else [str(b) for b in bands]
        self.channel_idx = [data_bands.index(b) for b in self.bands]
        self.cube_ids = _read(h5_path, split, "patch_cube_id").astype(np.int64)
        self.frame_idx = _read(h5_path, split, "patch_frame_idx").astype(np.int64)
        self.centres = _read(h5_path, split, "patch_centre").astype(np.int64)
        angles = {int(k): np.asarray(v, dtype=np.float32) for k, v in self.meta["angles"].items()}
        self.angles = np.array([angles[c][f] for c, f in zip(self.cube_ids, self.frame_idx)], dtype=np.float32)
        self.in_memory = bool(in_memory)
        self._patches = _read(h5_path, split, "patches") if self.in_memory else None
        self._file = None

    def __len__(self):
        return self.cube_ids.shape[0]

    def _raw(self, i):
        if self._patches is not None:
            return self._patches[i]
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")
        return self._file[f"{self.split}/patches"][i]

    def __getitem__(self, i):
        i = int(i)
        x = torch.as_tensor(np.asarray(self._raw(i), dtype=np.float32)[self.channel_idx]).to(self.dtype)
        return {"x": x, "angle": torch.tensor(float(self.angles[i]), dtype=torch.float32),
                "cube_id": torch.tensor(int(self.cube_ids[i])), "frame_idx": torch.tensor(int(self.frame_idx[i])),
                "centre": torch.as_tensor(self.centres[i])}


class WindowDataset(Dataset):
    """Windows of ``window`` consecutive frames of one cube for VideoMAE: items ``x (W, Cin, H, W)``,
    ``angles (W,)``, ``cube_id``, ``start``. Windows start every ``stride`` frames (1 by default, every
    window once); a cube shorter than the window is repeated cyclically."""

    def __init__(self, h5_path, split, window=16, stride=1, bands=None, context=False, dtype="float32"):
        self.h5_path, self.split = str(h5_path), str(split)
        self.meta = _read_meta(h5_path)
        self.dtype = TORCH_DTYPES[str(dtype)]
        self.window = int(window)
        self.channel_idx, self.channel_names, self.bands = _channel_selection(self.meta, bands, context)
        self.cube_ids = _read(h5_path, split, "cube_id").astype(np.int64)
        self.frame_idx = _read(h5_path, split, "frame_idx").astype(np.int64)
        self.angles = _read(h5_path, split, "angle").astype(np.float32)
        self._frames = _read(h5_path, split, "frames")
        self.registry = []                                    # (rows of the cube in time order, start)
        for cid in np.unique(self.cube_ids):
            rows = np.flatnonzero(self.cube_ids == cid)
            rows = rows[np.argsort(self.frame_idx[rows], kind="stable")]
            starts = range(0, rows.size - self.window + 1, max(1, int(stride))) if rows.size >= self.window else [0]
            self.registry += [(rows, int(s)) for s in starts]

    def __len__(self):
        return len(self.registry)

    def __getitem__(self, i):
        rows, start = self.registry[int(i)]
        sel = rows[(start + np.arange(self.window)) % rows.size]
        x = torch.as_tensor(np.asarray(self._frames[sel], dtype=np.float32)[:, self.channel_idx]).to(self.dtype)
        return {"x": x, "angles": torch.as_tensor(self.angles[sel]),
                "cube_id": torch.tensor(int(self.cube_ids[rows[0]])), "start": torch.tensor(start)}


def make_loader(dataset, batch_size, shuffle=True, num_workers=0, generator=None, balance_cubes=False, min_frames=20):
    """A DataLoader over ``dataset``. With ``balance_cubes`` the rows are drawn with replacement with a
    probability inversely proportional to the length of their cube (floored at ``min_frames`` so a tiny
    cube is not repeated endlessly), so every cube weighs the same per epoch."""
    sampler = None
    if balance_cubes:
        _, inv, counts = np.unique(dataset.cube_ids, return_inverse=True, return_counts=True)
        weights = 1.0 / np.maximum(counts, int(min_frames)).astype(np.float64)[inv]
        sampler = WeightedRandomSampler(torch.as_tensor(weights), num_samples=len(dataset), replacement=True,
                                        generator=generator)
        shuffle = False
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=bool(shuffle), sampler=sampler,
                      num_workers=int(num_workers), generator=generator, drop_last=False)


class CubeSequenceSampler(Sampler):
    """Indices of whole sequences of ``seq_frames`` frames of one cube each, concatenated, so a batch of
    a multiple of ``seq_frames`` holds whole sequences. Cubes are drawn uniformly; the frames of a
    sequence are evenly spaced along the cube sorted by angle (the whole field rotation in every
    sequence) with a random offset, repeated when the cube is shorter than the sequence."""

    def __init__(self, dataset, seq_frames, generator=None, num_samples=None, min_frames=2, min_rot_deg=0.0):
        ids, ang = np.asarray(dataset.cube_ids), np.asarray(dataset.angles, dtype=np.float64)
        rot = dataset.cube_rotation
        self.cubes = []
        for cid in np.unique(ids):
            rows = np.flatnonzero(ids == cid)
            if rows.size < int(min_frames) or rot[rows[0]] < min_rot_deg:
                continue
            self.cubes.append(rows[np.argsort(ang[rows], kind="stable")])
        if not self.cubes:
            raise ValueError("no cube with enough frames and rotation")
        self.seq_frames = int(seq_frames)
        self.n_seq = max(int(num_samples or len(dataset)) // self.seq_frames, 1)
        self.generator = generator
        rots = np.array([rot[c[0]] for c in self.cubes])
        self.info = {"n_cubes": len(self.cubes), "n_sequences": self.n_seq, "seq_frames": self.seq_frames,
                     "rotation_min": float(rots.min()), "rotation_median": float(np.median(rots)),
                     "rotation_max": float(rots.max())}

    def __iter__(self):
        T = self.seq_frames
        choice = torch.randint(0, len(self.cubes), (self.n_seq,), generator=self.generator).tolist()
        offsets = torch.rand(self.n_seq, generator=self.generator).tolist()
        out = []
        for c, u in zip(choice, offsets):
            rows = self.cubes[c]
            n = rows.size
            if n >= T:
                step = n / T
                pos = np.minimum((u * step + np.arange(T) * step).astype(int), n - 1)
            else:
                pos = np.sort(np.minimum((np.arange(T) * n / T + u * n / T).astype(int), n - 1))
            out.extend(rows[pos].tolist())
        return iter(out)

    def __len__(self):
        return self.n_seq * self.seq_frames


def cube_sequence_sampler(dataset, seq_frames, generator=None, num_samples=None, min_frames=2, min_rot_deg=0.0):
    """See :class:`CubeSequenceSampler`; use it as the ``sampler`` of a DataLoader whose ``batch_size``
    is a multiple of ``seq_frames``."""
    return CubeSequenceSampler(dataset, seq_frames, generator, num_samples, min_frames, min_rot_deg)


__all__ = ["FrameDataset", "PatchDataset", "WindowDataset", "make_loader", "cube_sequence_sampler",
           "CubeSequenceSampler", "TAG_NAMES"]
