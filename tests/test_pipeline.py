#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The CLI from a folder of synthetic cubes to a trained prior and an adapted copy, through the JSON
    configuration, at a size that runs in seconds.
"""

import json

import numpy as np
import pandas as pd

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


def test_predict_command_writes_the_products(run):
    root, path, cfg = run
    main(["train", "--config", str(path)])
    main(["predict", "--config", str(path), "--cube", str(root / "cubes" / "c1.npz"), "predict.K=2",
          "predict.save_cubes=true"])
    out = root / "run" / "predict" / "c1"
    for f in ("products.npz", "summary.json", "reduction.png"):
        assert (out / f).exists(), f
    prod = np.load(out / "products.npz")
    assert prod["final"].shape == (2, 48, 48) and prod["snr"].shape == (2, 48, 48)
    assert prod["pred"].shape[0] == 2 and prod["residual"].shape == prod["pred"].shape
    assert (prod["coverage"] >= 1).any() and np.isfinite(prod["final"]).all()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["cube"] == "c1" and summary["K"] == 2 and len(summary["peak"]) == 2
    assert summary["weights"].endswith("best.pt")
    # the adapted weights of a cube are used when weights = "ttt"
    main(["ttt", "--config", str(path), "--cube", str(root / "cubes" / "c1.npz")])
    main(["predict", "--config", str(path), "--cube", str(root / "cubes" / "c1.npz"), "predict.K=2",
          "predict.weights=ttt", f"predict.out={root / 'adapted_predict'}", "predict.figure=false"])
    again = json.loads((root / "adapted_predict" / "summary.json").read_text())
    assert again["weights"].endswith("adapted.pt") and not (root / "adapted_predict" / "reduction.png").exists()
    with pytest.raises(FileNotFoundError):
        main(["predict", "--config", str(path), "--cube", str(root / "cubes" / "c2.npz"), "predict.weights=ttt"])


def test_evaluate_command_writes_the_curves(run):
    root, path, cfg = run
    main(["train", "--config", str(path)])
    main(["evaluate", "--config", str(path), "--cube", str(root / "cubes" / "c1.npz"), "evaluate.K=2",
          "evaluate.seps_mas=[150, 200]", "evaluate.n_positions=2", "evaluate.contrast=0.01",
          'evaluate.baselines=[{"algo": "median"}, {"algo": "pca", "ncomp": 2}]', "evaluate.imlib=opencv"])
    out = root / "run" / "evaluate" / "c1"
    for f in ("curve_model.csv", "curve_median.csv", "curve_pca_k2.csv", "paired_median.csv", "paired_pca_k2.csv",
              "summary.json", "contrast.png"):
        assert (out / f).exists(), f
    curve = pd.read_csv(out / "curve_model.csv")
    assert list(curve["sep_mas"]) == [150.0, 200.0] and (curve["n_positions"] == 2).all()
    assert np.isfinite(curve["contrast_5sigma_equivalent"]).all()
    paired = pd.read_csv(out / "paired_median.csv")
    assert list(paired.columns) == ["sep_mas", "contrast_a", "contrast_b", "dmag", "reached"]
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["gain_mag"]) == {"median", "pca_k2"} and summary["seps_mas"] == [150.0, 200.0]


def test_train_without_a_validation_split(tmp_path):
    cubes = tmp_path / "cubes"
    cubes.mkdir()
    main(["synthetic", "--out", str(cubes / "c0.npz"), "--frames", "12", "--size", "48", "--seed", "0"])
    cfg = {"data": {"root": str(cubes), "pattern": "*.npz", "output": str(tmp_path / "train.h5"),
                    "cleaner": {"bad_frames": False, "bad_pixels": False}, "builder": {"val_frac": 0.2}},
           "mask": {"width_px": 4, "gap_px": 4},
           "model": {"name": "unet", "kwargs": {"base_channels": 8, "depth": 2, "blocks_per_level": 1}},
           "train": {"epochs": 1, "batch_size": 8, "lr": 3e-3}, "run_dir": str(tmp_path / "run"), "seed": 0}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    main(["build", "--config", str(path)])
    main(["train", "--config", str(path)])
    assert (tmp_path / "run" / "best.pt").exists()


def test_weights_of_another_run_named_best_are_loaded(run):
    import torch

    from specklenet_core.config import load_config
    from specklenet_core.pipeline import _load_for_cube

    root, path, cfg = run
    main(["train", "--config", str(path)])
    other = root / "run_other"
    main(["train", "--config", str(path), f"run_dir={other}", "train.epochs=1", "seed=1"])
    run_cfg = load_config(str(path))
    model, *_, weights = _load_for_cube(run_cfg, root / "cubes" / "c1.npz", {"weights": str(other / "best.pt")})
    assert weights == other / "best.pt"
    expected = torch.load(other / "best.pt", map_location="cpu", weights_only=False)["model"]
    for k, v in model.state_dict().items():
        assert torch.equal(v.cpu(), expected[k].cpu()), k


def test_evaluate_rejects_separations_outside_the_field(run):
    root, path, cfg = run
    main(["train", "--config", str(path)])
    with pytest.raises(ValueError, match="outside the field"):
        main(["evaluate", "--config", str(path), "--cube", str(root / "cubes" / "c1.npz"), "evaluate.K=2",
              "evaluate.seps_mas=[150, 1000]", "evaluate.n_positions=2"])
