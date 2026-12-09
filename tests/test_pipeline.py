#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The CLI from a folder of synthetic cubes to a trained prior and an adapted copy, through the JSON
    configuration, at a size that runs in seconds.
"""

import json

import pytest

from specklenet_core.cli import main


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    cubes = root / "cubes"
    cubes.mkdir()
    for k in range(3):
        main(["synthetic", "--out", str(cubes / f"c{k}.npz"), "--frames", "12", "--size", "48", "--seed", str(k)])
    cfg = {"data": {"root": str(cubes), "pattern": "*.npz", "output": str(root / "train.h5"),
                    "cleaner": {"bad_frames": False, "bad_pixels": False},
                    "builder": {"val_frac": 0.34, "patches": {"size": 32, "n_per_frame": 4, "r_in_fwhm": 1.0}}},
           "mask": {"width_px": 4, "gap_px": 4},
           "model": {"name": "unet", "kwargs": {"base_channels": 8, "depth": 2, "blocks_per_level": 1}},
           "train": {"epochs": 2, "batch_size": 8, "lr": 3e-3},
           "ttt": {"params": "norm", "steps": 4, "lr": 1e-3, "eval_every": 2},
           "run_dir": str(root / "run"), "seed": 0}
    path = root / "config.json"
    path.write_text(json.dumps(cfg))
    main(["build", "--config", str(path)])
    return root, path, cfg


def test_train_command_writes_the_run(run):
    root, path, cfg = run
    main(["train", "--config", str(path)])
    run_dir = root / "run"
    for f in ("best.pt", "last.pt", "history.json", "config.json", "run_config.json"):
        assert (run_dir / f).exists(), f
    saved = json.loads((run_dir / "config.json").read_text())
    assert saved["model"]["name"] == "unet" and saved["model"]["n_bands"] == 2 and saved["model"]["n_context"] == 5
    hist = json.loads((run_dir / "history.json").read_text())
    assert len(hist["train_loss"]) == 2


def test_train_other_families_through_the_config(run):
    root, path, cfg = run
    for name, kwargs, extra in [("construct", {"filters": 4}, {}),
                                ("vae", {"size": 32, "latent_dim": 4, "base_channels": 4, "hidden": 16}, {"task": "denoise"}),
                                ("unet_frame_attention", {"base_channels": 8, "depth": 2, "blocks_per_level": 1, "n_ref": 2}, {})]:
        over = [f"model.name={name}", f"model.kwargs={json.dumps(kwargs)}", f"run_dir={root / ('run_' + name)}",
                "train.epochs=1"] + [f"train.{k}={json.dumps(v)}" for k, v in extra.items()]
        main(["train", "--config", str(path)] + over)
        assert (root / ("run_" + name) / "best.pt").exists()


def test_ttt_command_adapts_a_cube(run):
    root, path, cfg = run
    main(["ttt", "--config", str(path), "--cube", str(root / "cubes" / "c0.npz")])
    out = root / "run" / "ttt" / "c0"
    assert (out / "adapted.pt").exists() and (out / "trajectory.csv").exists() and (out / "summary.json").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["params"] == "norm" and summary["stopped_at"] == 4
