#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Command line of the package, one sub-command per stage in the order of the pipeline,

        specklenet build    --config build.json       cubes -> HDF5 training file
        specklenet train    --config train.json       HDF5 -> trained prior (best.pt, history.json)
        specklenet ttt      --config ttt.json         prior + one cube -> adapted weights
        specklenet predict  --config predict.json     prior + one cube -> residual, final image, S/N map
        specklenet evaluate --config eval.json        prior + one cube -> contrast curve against a baseline
        specklenet synthetic --out cube.npz           a synthetic cube to try the pipeline

    Every value of the JSON can be overridden on the command line as `section.key=value`.
"""

import argparse
import logging
from pathlib import Path

from .config import load_config, save_config

log = logging.getLogger("specklenet")


def cmd_synthetic(args):
    from .data.io import write_npz
    from .synthetic import make_synthetic_cube
    companions = [tuple(float(v) for v in c.split(",")) for c in args.companion] if args.companion else []
    adi = make_synthetic_cube(n_frames=args.frames, size=args.size, n_bands=args.bands, companions=companions,
                              star_counts=args.star_counts, speckle_level=args.speckle_level, modulation=args.modulation,
                              seed=args.seed, name=Path(args.out).stem)
    write_npz(adi, args.out)
    log.info("wrote %s, %s", args.out, adi.cube.shape)


def cmd_build(args):
    from .data.build import DatasetBuilder
    from .data.clean import Cleaner
    from .data.normalize import Normalizer
    cfg = load_config(args.config, args.override)
    cleaner = Cleaner(**cfg.data.cleaner) if cfg.data.cleaner is not None else None
    builder = DatasetBuilder(cleaner=cleaner, normalizer=Normalizer(**cfg.data.normalizer), **cfg.data.builder)
    out = builder.build(cfg.data.sources(), cfg.data.output)
    save_config(cfg, Path(cfg.run_dir) / "build_config.json")
    log.info("wrote %s", out)


def cmd_train(args):
    from .pipeline import train_from_config
    cfg = load_config(args.config, args.override)
    train_from_config(cfg)


def cmd_ttt(args):
    from .pipeline import ttt_from_config
    cfg = load_config(args.config, args.override)
    ttt_from_config(cfg, args.cube)


def cmd_predict(args):
    from .pipeline import predict_from_config
    cfg = load_config(args.config, args.override)
    predict_from_config(cfg, args.cube)


def cmd_evaluate(args):
    from .pipeline import evaluate_from_config
    cfg = load_config(args.config, args.override)
    evaluate_from_config(cfg, args.cube)


def build_parser():
    p = argparse.ArgumentParser(prog="specklenet", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("synthetic", help="write a synthetic cube as .npz")
    s.add_argument("--out", required=True)
    s.add_argument("--frames", type=int, default=60)
    s.add_argument("--size", type=int, default=96)
    s.add_argument("--bands", type=int, default=2)
    s.add_argument("--companion", action="append", help="sep_mas,pa_deg,contrast (repeatable)")
    s.add_argument("--star-counts", type=float, default=1e5, help="flux of the star in a 1-FWHM aperture (photon noise)")
    s.add_argument("--speckle-level", type=float, default=1.0, help="speckles and halo relative to the star (1 = modest coronagraph)")
    s.add_argument("--modulation", type=float, default=0.0, help="structured drift of the speckle field over the sequence")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_synthetic)

    for name, func, needs_cube in [("build", cmd_build, False), ("train", cmd_train, False), ("ttt", cmd_ttt, True),
                                   ("predict", cmd_predict, True), ("evaluate", cmd_evaluate, True)]:
        s = sub.add_parser(name)
        s.add_argument("--config", required=True)
        if needs_cube:
            s.add_argument("--cube", required=True, help=".npz cube or data-centre folder")
        s.add_argument("override", nargs="*", help="section.key=value")
        s.set_defaults(func=func)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
