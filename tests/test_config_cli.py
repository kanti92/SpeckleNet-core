#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

import json

import numpy as np

import h5py
import pytest

from specklenet_core.cli import main
from specklenet_core.config import load_config


def test_load_config_defaults_overrides_and_unknown_keys(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"data": {"root": "x"}, "mask": {"width_px": 4}, "train": {"epochs": 3}}))
    cfg = load_config(p, ["train.epochs=5", "model.kwargs.depth=2", "mask.ratio=0.3", "run_dir=runs/t"])
    assert cfg.train["epochs"] == 5 and cfg.model.kwargs == {"depth": 2} and cfg.mask.ratio == 0.3
    assert cfg.mask.width_px == 4 and cfg.mask.layout == "cyclic" and cfg.run_dir == "runs/t"
    p.write_text(json.dumps({"mask": {"widht_px": 4}}))
    with pytest.raises(ValueError):
        load_config(p)


def test_cli_synthetic_and_build(tmp_path):
    cubes = tmp_path / "cubes"
    cubes.mkdir()
    for k in range(3):
        main(["synthetic", "--out", str(cubes / f"c{k}.npz"), "--frames", "12", "--size", "48", "--seed", str(k),
              "--companion", "300,40,0.001"])
    cfg = tmp_path / "build.json"
    cfg.write_text(json.dumps({"data": {"root": str(cubes), "pattern": "*.npz", "output": str(tmp_path / "train.h5"),
                                        "cleaner": {"bad_frames": False, "bad_pixels": False},
                                        "builder": {"val_frac": 0.34, "patches": {"size": 16, "n_per_frame": 4}}},
                               "run_dir": str(tmp_path / "run")}))
    main(["build", "--config", str(cfg), "data.builder.max_frames=10"])
    with h5py.File(tmp_path / "train.h5", "r") as f:
        meta = json.loads(f["meta"][()])
        assert set(f["train"]) >= {"frames", "cube_id", "frame_idx", "angle", "patches"}
        assert f["train/frames"].shape[-1] == 48 and len(meta["cube_names"]) == 3
        assert all(len(a) <= 10 for a in meta["angles"].values())
    assert (tmp_path / "run" / "build_config.json").exists()


def test_synthetic_generator_knobs(tmp_path):
    from specklenet_core.data.io import read_npz
    from specklenet_core.synthetic import make_synthetic_cube

    base = make_synthetic_cube(n_frames=6, size=48, seed=3)
    same = make_synthetic_cube(n_frames=6, size=48, seed=3, modulation=0.0, speckle_level=1.0)
    assert np.array_equal(base.cube, same.cube)
    faint = make_synthetic_cube(n_frames=6, size=48, seed=3, speckle_level=0.1, noise=0.0)
    loud = make_synthetic_cube(n_frames=6, size=48, seed=3, speckle_level=1.0, noise=0.0)
    assert np.allclose(faint.cube, 0.1 * loud.cube, rtol=1e-4, atol=1e-3)   # speckles and halo scale together
    mod = make_synthetic_cube(n_frames=6, size=48, seed=3, modulation=0.3, noise=0.0)
    assert not np.allclose(mod.cube, loud.cube)
    assert np.allclose(mod.cube.sum(axis=(2, 3)), loud.cube.sum(axis=(2, 3)), rtol=0.2)  # a pattern, not a brightening
    main(["synthetic", "--out", str(tmp_path / "s.npz"), "--frames", "4", "--size", "32", "--star-counts", "1e8",
          "--speckle-level", "0.03", "--modulation", "0.3", "--companion", "150,30,1e-5"])
    adi = read_npz(tmp_path / "s.npz")
    assert adi.cube.shape == (2, 4, 32, 32) and adi.star_flux[0] == 1e8 and adi.meta["truth"][0]["contrast"] == 1e-5
