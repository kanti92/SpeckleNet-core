#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The builder writes the HDF5 layout of the contract from synthetic cubes and the loaders read it back:
    shapes, angles recoverable from cube_id and frame_idx, on-the-fly reference frames equal to the
    whole-cube ones, patches and windows, balanced loaders and the sequence sampler.
"""

import h5py
import numpy as np
import pytest
import torch

from specklenet_core.data.build import DatasetBuilder, read_meta
from specklenet_core.data.clean import Cleaner, cap_frames
from specklenet_core.data.context import reference_frames
from specklenet_core.data.io import write_npz
from specklenet_core.data.loader import (CubeSequenceSampler, FrameDataset, PatchDataset, WindowDataset,
                                         cube_sequence_sampler, make_loader)
from specklenet_core.data.normalize import Normalizer
from specklenet_core.synthetic import make_synthetic_cube


@pytest.fixture(scope="module")
def cubes():
    return [make_synthetic_cube(n_frames=24, size=64, n_bands=2, seed=s, name=f"syn{s}") for s in range(3)]


@pytest.fixture(scope="module")
def dataset(cubes, tmp_path_factory):
    out = tmp_path_factory.mktemp("data") / "ds.h5"
    builder = DatasetBuilder(cleaner=Cleaner(bad_pixels=False), normalizer=Normalizer("signed_log", "annular"),
                             patches={"size": 16, "n_per_frame": 4}, max_frames=20, val_frac=0.34, test_frac=0.0,
                             seed=0)
    builder.build(cubes, out)
    return out


def test_layout(dataset, cubes):
    meta = read_meta(dataset)
    assert meta["bands"] == ["band0", "band1"]
    assert meta["channel_names"] == ["band0", "band1", "med_band0", "med_band1", "std_band0", "std_band1", "n_ref"]
    assert set(meta["cube_names"].values()) == {c.name for c in cubes}
    assert sorted(meta["split"].values()) == ["train", "train", "valid"]
    assert set(meta) >= {"angles", "fwhm", "pixel_scale", "clean", "normalizer", "version", "star_flux"}
    assert meta["normalizer"]["kind"] == "signed_log" and meta["normalizer"]["stats"] is not None
    with h5py.File(dataset, "r") as f:
        for split, n_cubes in (("train", 2), ("valid", 1)):
            g = f[split]
            n = 20 * n_cubes
            assert g["frames"].shape == (n, 7, 64, 64) and g["frames"].dtype == np.float16
            assert g["cube_id"].shape == (n,) and g["cube_id"].dtype == np.int32
            assert g["frame_idx"].shape == (n,) and g["angle"].shape == (n,)
            assert g["patches"].shape == (n * 4, 2, 16, 16) and g["patch_centre"].shape == (n * 4, 2)
            assert g["patch_cube_id"].shape == (n * 4,) and g["patch_frame_idx"].shape == (n * 4,)
            # angles recoverable from cube_id / frame_idx
            for row in (0, n - 1):
                cid, fidx = int(g["cube_id"][row]), int(g["frame_idx"][row])
                assert np.isclose(meta["angles"][str(cid)][fidx], g["angle"][row])
        assert "test" not in f


def test_normalizer_fitted_on_train_only(cubes, tmp_path):
    meta = read_meta(DatasetBuilder(cleaner=None, normalizer=Normalizer("standardize"), context=False, max_frames=None,
                                    val_frac=0.34, seed=0).build(cubes, tmp_path / "a.h5"))
    train = [c for c in cubes if meta["split"][c.name] == "train"]
    assert len(train) == 2
    pooled = np.concatenate([c.cube[0].ravel() for c in train])
    assert np.isclose(meta["normalizer"]["stats"]["band0"]["loc"], pooled.mean(), rtol=1e-5)
    assert meta["channel_names"] == ["band0", "band1"]


def test_build_from_paths_and_errors(cubes, tmp_path):
    paths = [write_npz(c, tmp_path / f"{c.name}.npz") for c in cubes]
    out = DatasetBuilder(cleaner=None, context=False, max_frames=5, val_frac=0.34).build(paths, tmp_path / "p.h5")
    assert read_meta(out)["sizes"] == {"train": 10, "valid": 5}
    with pytest.raises(ValueError):
        DatasetBuilder(cleaner=None, frames=False)
    small = make_synthetic_cube(n_frames=4, size=48, n_bands=2, seed=9, name="small")
    with pytest.raises(ValueError):
        DatasetBuilder(cleaner=None).build(cubes + [small], tmp_path / "bad.h5")


def test_frame_dataset(dataset, cubes):
    ds = FrameDataset(dataset, "train", reference=4)
    assert len(ds) == 40 and ds.channel_names[:2] == ["band0", "band1"]
    item = ds[3]
    assert item["x"].shape == (7, 64, 64) and item["x"].dtype == torch.float32
    assert item["ref"].shape == (4, 5, 64, 64) and ds.ref_channel_names == ["band0", "band1", "dang", "dt", "ok"]
    meta = ds.meta
    assert np.isclose(meta["angles"][str(int(item["cube_id"]))][int(item["frame_idx"])], float(item["angle"]))
    # the on-the-fly reference equals reference_frames on the stored frames of that cube
    cid = int(item["cube_id"])
    rows = np.flatnonzero(ds.cube_ids == cid)
    rows = rows[np.argsort(ds.frame_idx[rows])]
    stored = np.transpose(ds._frames[rows][:, :2].astype(np.float32), (1, 0, 2, 3))
    adi = [c for c in cubes if c.name == meta["cube_names"][str(cid)]][0]
    z = cap_frames(adi, 20).with_cube(stored)
    ref, _ = reference_frames(z, n=4)
    assert np.allclose(item["ref"].numpy(), ref[int(item["frame_idx"])])
    # band selection, context off, lazy reading
    one = FrameDataset(dataset, "train", bands=["band1"])
    assert one.channel_names == ["band1", "med_band1", "std_band1", "n_ref"] and one[0]["x"].shape == (4, 64, 64)
    raw = FrameDataset(dataset, "valid", context=False, in_memory=False)
    assert raw[0]["x"].shape == (2, 64, 64) and len(raw) == 20
    assert torch.equal(raw[0]["x"], FrameDataset(dataset, "valid", context=False)[0]["x"])
    half = FrameDataset(dataset, "train", dtype="float16")
    assert half[0]["x"].dtype == torch.float16


def test_patch_and_window_datasets(dataset):
    pd = PatchDataset(dataset, "train")
    assert len(pd) == 160
    item = pd[7]
    assert item["x"].shape == (2, 16, 16) and item["centre"].shape == (2,)
    assert np.isclose(pd.meta["angles"][str(int(item["cube_id"]))][int(item["frame_idx"])], float(item["angle"]))
    assert PatchDataset(dataset, "train", bands=["band0"])[0]["x"].shape == (1, 16, 16)
    wd = WindowDataset(dataset, "train", window=8, stride=4)
    assert len(wd) == 2 * ((20 - 8) // 4 + 1)
    w = wd[1]
    assert w["x"].shape == (8, 2, 64, 64) and w["angles"].shape == (8,) and int(w["start"]) == 4
    assert np.all(np.diff(w["angles"].numpy()) > 0)                       # consecutive frames of one cube
    long = WindowDataset(dataset, "train", window=32, context=True)
    assert len(long) == 2 and long[0]["x"].shape == (32, 7, 64, 64)


def test_loaders_and_sequence_sampler(dataset):
    ds = FrameDataset(dataset, "train")
    g = torch.Generator().manual_seed(0)
    batch = next(iter(make_loader(ds, 8, shuffle=True, generator=g)))
    assert batch["x"].shape == (8, 7, 64, 64) and batch["angle"].shape == (8,)
    balanced = make_loader(ds, 8, generator=g, balance_cubes=True)
    assert sum(b["x"].shape[0] for b in balanced) == len(ds)
    sampler = cube_sequence_sampler(ds, seq_frames=4, generator=torch.Generator().manual_seed(1), num_samples=16)
    assert isinstance(sampler, CubeSequenceSampler) and len(sampler) == 16 and sampler.info["n_cubes"] == 2
    idx = np.asarray(list(iter(sampler))).reshape(-1, 4)
    for seq in idx:
        assert len(set(ds.cube_ids[seq])) == 1                            # one cube per sequence
        ang = np.sort(ds.angles[seq])
        steps = np.diff(ang)
        assert steps.min() > 0 and steps.max() / steps.min() < 1.6         # evenly spaced in angle
        assert ang[-1] - ang[0] > 0.6 * ds.cube_rotation[seq[0]]           # spanning the rotation
    # the same generator seed gives the same sequences
    again = np.asarray(list(iter(cube_sequence_sampler(ds, 4, torch.Generator().manual_seed(1), 16))))
    assert np.array_equal(again.ravel(), idx.ravel())
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=8, sampler=sampler)))
    assert batch["cube_id"][:4].unique().numel() == 1 and batch["cube_id"][4:].unique().numel() == 1
