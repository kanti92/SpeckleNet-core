# Usage

This page complements the [Quickstart](../README.md#quickstart) of the README.

## Configuration

Every command takes one JSON configuration and `section.key=value` overrides on the command line, for example `specklenet train --config configs/train.json model.name=mae train.epochs=50`. The run directory holds the weights (`best.pt`, `last.pt`), the resume point, the history and a `config.json` from which inference rebuilds the model, the mask sampler and the normaliser. `predict` and `evaluate` take `predict.weights=ttt` and `evaluate.weights=ttt` to use the adapted weights of the cube.

## Real data

The reader in `specklenet_core/data/io.py` loads a sequence, its parallactic angles and its point-spread function from FITS files into one `ADICube`, and `cubes` or `root` plus `pattern` in the `data` section point the builder at them. The reader covers the layout of one instrument's archive; another instrument needs a reader of a few lines returning the same object.

## The stages as a library

The stages can also be used directly from Python.

```python
from specklenet_core.synthetic import make_synthetic_cube
from specklenet_core.data import Cleaner, Normalizer
from specklenet_core.masking import MaskSampler
from specklenet_core.models import build_model
from specklenet_core.inference import reduce

adi = Cleaner(bad_frames=True).run(make_synthetic_cube(seed=0))   # ADICube (bands, frames, H, W)
normalizer = Normalizer(kind="signed_log").fit([adi])
sampler = MaskSampler(adi.size, shape="annulus", width_px=8, ratio=0.5, r_in_px=6)
model = build_model("unet", n_bands=2, n_context=5, base_channels=32, depth=4)   # untrained here
products = reduce(model, adi, normalizer, sampler, K=20)       # pred, residual, final, snr, coverage
```
