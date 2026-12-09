#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    From the prediction of the speckle field to the products an astronomer looks at. The residual is the
    raw cube minus the prediction in the units of the raw cube, restricted to the working annulus (the
    star and the corners are not modelled and would only drag light into the ring when the frames turn);
    an optional ridge gain per pixel rescales the prediction over time before the subtraction. The
    residual frames are derotated with VIP about VIP's frame centre and collapsed into the final image,
    and the S/N map of Mawet et al. (2014) is computed on the annulus. reduce runs the whole chain for one
    cube and one model, and baseline_reduce gives the same products for the classical reductions so that
    everything downstream compares like with like.
"""

import numpy as np
from vip_hci.metrics import snrmap
from vip_hci.preproc import cube_collapse, cube_derotate
from vip_hci.psfsub import pca, pca_annular
from vip_hci.var import frame_center

from ..data.context import cube_context, reference_frames
from ..data.loader import REFERENCE_DEFAULTS
from ..types import ADICube
from .predict import predict_cube

GAINS = (None, "ridge")
DELTA_ROT_FALLBACK = ((0.1, 1), 0.1, 0)   # VIP's default exclusion, a constant one, and none at all


def working_annulus(shape, r_in_px=None, r_out_px=None):
    """Boolean ``(H, W)`` of the pixels between ``r_in_px`` (inclusive) and ``r_out_px`` (exclusive) from
    ``frame_center``; the whole frame when both are None, the largest inscribed circle minus one pixel by
    default for the outer radius."""
    H, W = shape[-2], shape[-1]
    cy, cx = frame_center(np.zeros((H, W)))
    yy, xx = np.mgrid[:H, :W]
    r = np.hypot(yy - cy, xx - cx)
    r_in = 0.0 if r_in_px is None else float(r_in_px)
    r_out = min(H, W) / 2.0 - 1.0 if r_out_px is None else float(r_out_px)
    return (r >= r_in) & (r < r_out)


def ridge_gain(pred, target, alpha=0.1):
    """Per-pixel gain ``beta = sum_t(X Z) / (sum_t X^2 + alpha)`` of the prediction ``X`` on the residual
    ``Z = target - X`` over time, the closed-form ridge of the research code. ``pred`` and ``target`` are
    ``(..., T, H, W)``; returns ``(..., H, W)``. The subtraction ``Z - beta X`` then removes what the raw
    prediction still leaves in proportion to itself; a companion fixed on the detector in no frame is not
    proportional to the prediction and survives, a slowly rotating one is partly absorbed."""
    X = np.asarray(pred, dtype=np.float64)
    Z = np.asarray(target, dtype=np.float64) - X
    num = np.sum(X * Z, axis=-3)
    den = np.sum(X * X, axis=-3) + float(alpha)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0).astype(np.float32)


def residual(adi_raw, pred_denorm, gain=None, alpha=0.1, r_in_px=None, r_out_px=None, return_gain=False):
    """Residual ``raw - prediction`` in the units of the raw cube, zero outside the working annulus.

    Parameters
    ----------
    adi_raw : ADICube or np.ndarray (C, T, H, W)
        The raw cube (after cleaning, before normalisation).
    pred_denorm : np.ndarray (C, T, H, W)
        The prediction in the same units (``Normalizer.inverse`` of ``predict_cube``).
    gain : None or "ridge"
        ``"ridge"`` rescales the prediction of every pixel by :func:`ridge_gain` before the subtraction.
    alpha : float
        Ridge penalty, in squared raw units.
    r_in_px, r_out_px : float, optional
        The working annulus; outside it the residual is zero.
    return_gain : bool
        Also return the ``(C, H, W)`` gain map (zeros without ``gain``).

    Returns
    -------
    np.ndarray (C, T, H, W) float32 [, gain (C, H, W) float32]
    """
    if gain not in GAINS:
        raise ValueError(f"gain must be one of {GAINS}, got {gain!r}")
    raw = adi_raw.cube if isinstance(adi_raw, ADICube) else np.asarray(adi_raw)
    raw = np.asarray(raw, dtype=np.float32)
    pred = np.asarray(pred_denorm, dtype=np.float32)
    if raw.ndim == 3:
        raw = raw[None]
    if pred.ndim == 3:
        pred = pred[None]
    if raw.shape != pred.shape:
        raise ValueError(f"raw cube {raw.shape} and prediction {pred.shape} differ in shape")
    field = working_annulus(raw.shape, r_in_px, r_out_px)
    raw = np.where(field, raw, 0.0).astype(np.float32)
    pred = np.where(field, pred, 0.0).astype(np.float32)
    beta = np.zeros(raw.shape[:1] + raw.shape[-2:], dtype=np.float32)
    if gain == "ridge":
        beta = ridge_gain(pred, raw, alpha) * field
    res = (raw - pred * (1.0 + beta[:, None])).astype(np.float32)
    return (res, beta) if return_gain else res


def derotate_collapse(cube, angles, imlib="vip-fft", interpolation="lanczos4", collapse="median", nproc=1):
    """Derotate every frame by its angle with ``vip_hci.preproc.cube_derotate`` (about ``frame_center``) and
    collapse the frames.

    Parameters
    ----------
    cube : np.ndarray (C, T, H, W) or (T, H, W)
    angles : array (T,)
    imlib : {"vip-fft", "opencv", "skimage"}
        ``vip-fft`` for the products, ``opencv`` (Lanczos-4, tens of times faster, flux within 0.2 per cent)
        where many reductions are needed.
    interpolation : str
        Interpolation of the non-FFT libraries.
    collapse : {"median", "mean", "sum", "trimmean", "max", "absmean", "wmean"}
        As ``vip_hci.preproc.cube_collapse``.
    nproc : int
        Processes of the derotation.

    Returns
    -------
    np.ndarray (C, H, W) float32, or (H, W) for a ``(T, H, W)`` input.
    """
    cube = np.asarray(cube, dtype=np.float32)
    angles = np.asarray(angles, dtype=np.float64)
    if cube.ndim == 3:
        return derotate_collapse(cube[None], angles, imlib, interpolation, collapse, nproc)[0]
    if cube.ndim != 4 or cube.shape[1] != angles.shape[0]:
        raise ValueError(f"cube {cube.shape} and angles {angles.shape} do not match")
    out = []
    for c in range(cube.shape[0]):
        derot = cube_derotate(cube[c], angles, imlib=imlib, interpolation=interpolation, nproc=max(1, int(nproc)))
        out.append(cube_collapse(derot, mode=collapse))
    return np.stack(out).astype(np.float32)


def snr_map(final, fwhm, r_in_px=None, r_out_px=None, exclude_candidate=True, nproc=1):
    """S/N map of the final image(s) on the working annulus.

    Parameters
    ----------
    final : np.ndarray (C, H, W) or (H, W)
    fwhm : float
    r_in_px, r_out_px : float, optional
        The working annulus; the image is zeroed outside it before the map (so that the un-modelled
        centre never enters the noise) and the map is zero there.
    exclude_candidate : bool
        True gives the S/N of Mawet et al. (2014) as ``vip_hci.metrics.snrmap`` computes it, the aperture
        at the pixel against the other apertures of its ring, the candidate's own aperture left out of the
        noise and the small-sample penalty applied. False gives VIP's approximated map (a tophat-smoothed
        image against the standard deviation of its 1-px ring), which is faster but lets the candidate
        into the noise; it is here for comparisons only.
    nproc : int
        Processes of the map (one by default; the pool of VIP costs more than it saves at small sizes).

    Returns
    -------
    np.ndarray (C, H, W) float32, or (H, W) for a 2-D input.
    """
    final = np.asarray(final, dtype=np.float32)
    if final.ndim == 2:
        return snr_map(final[None], fwhm, r_in_px, r_out_px, exclude_candidate, nproc)[0]
    field = working_annulus(final.shape, r_in_px, r_out_px)
    out = np.zeros_like(final)
    for c in range(final.shape[0]):
        img = np.where(field, np.nan_to_num(final[c]), 0.0).astype(np.float32)
        s = snrmap(img, float(fwhm), approximated=not exclude_candidate, nproc=max(1, int(nproc)), verbose=False)
        out[c] = np.where(field, np.nan_to_num(s), 0.0)
    return out


def _context_channels(norm, context):
    if not context:
        return None
    kw = dict(context) if isinstance(context, dict) else {}
    return cube_context(norm, **kw)


def reduce(model, adi, normalizer, sampler, K=20, context=True, reference=None, gain=None, alpha=0.1, imlib="vip-fft",
           device=None, generator=None, batch_size=32, collapse="median", snr=True, nproc=1, **predict_kw):
    """The whole chain for one cube: normalise, context, predict, denormalise, residual, derotate, S/N.

    Parameters
    ----------
    model : MaskedModel
    adi : ADICube
        The cleaned raw cube.
    normalizer : Normalizer
        The fitted normaliser of the training file (``Normalizer.from_dict`` of its ``meta``).
    sampler : MaskSampler
        The mask geometry of the training.
    K : int
        Passes of :func:`predict_cube`.
    context : bool or dict
        Append the context channels of ``data.context.cube_context`` with the parameters the training used
        (a dict passes them, ``annulus_fwhm`` and ``min_rot_fwhm``); the channel count must match
        ``model.n_context``.
    reference : dict or int, optional
        Parameters of ``data.context.reference_frames`` for the models that need reference frames
        (``n``, ``mode``, ``sep_mas``, ``tags``, ``min_rot_fwhm``, ``annulus_fwhm``, the defaults of the
        loader otherwise); an int is ``n``.
    gain, alpha : see :func:`residual`
    imlib : str
        Derotation library.
    device, generator, batch_size : see :func:`predict_cube`
    collapse : str
        Collapse of the derotated residuals.
    snr : bool
        Compute the S/N map (the most expensive step at large sizes; a contrast curve does not need it).
    nproc : int
    **predict_kw
        Forwarded to :func:`predict_cube` (``min_coverage``, ``stride``, ``patch``, ``radius``).

    Returns
    -------
    dict
        ``pred`` (C, T, H, W) prediction in raw units, ``residual`` (C, T, H, W), ``final`` (C, H, W),
        ``snr`` (C, H, W) or None, ``coverage`` (H, W), ``gain`` (C, H, W), ``r_in_px``, ``r_out_px``.
    """
    norm = normalizer.transform(adi)
    x = norm.cube
    ctx = _context_channels(norm, context)
    if ctx is not None:
        x = np.concatenate([x, ctx], axis=0)
    if x.shape[0] != model.n_bands + model.n_context:
        raise ValueError(f"the cube gives {x.shape[0]} channels ({norm.n_bands} bands + "
                         f"{0 if ctx is None else ctx.shape[0]} context), the model expects {model.n_bands} + "
                         f"{model.n_context}; set context= as in the training")
    ref = valid = None
    if getattr(model, "needs_ref", False):
        cfg = dict(REFERENCE_DEFAULTS)
        if reference is not None:
            cfg.update({"n": int(reference)} if isinstance(reference, (int, np.integer)) else dict(reference))
        n_ref = getattr(model, "n_ref", cfg["n"])
        if n_ref != cfg["n"]:
            raise ValueError(f"the model takes {n_ref} reference slots, reference asks for {cfg['n']}")
        ref, _ = reference_frames(norm, n=cfg["n"], mode=cfg["mode"], sep_mas=cfg["sep_mas"], tags=cfg["tags"],
                                  min_rot_fwhm=cfg["min_rot_fwhm"], annulus_fwhm=cfg["annulus_fwhm"])
        valid = ref.reshape(ref.shape[0], ref.shape[1], -1).any(axis=-1)
    pred_norm, cov = predict_cube(model, x, sampler, K=K, batch_size=batch_size, ref=ref, valid=valid, device=device,
                                  generator=generator, **predict_kw)
    pred = normalizer.inverse(pred_norm)
    # a pixel no pass ever hid has no prediction: it is left out of the residual rather than kept raw
    pred = np.where(cov[None, None] > 0, pred, 0.0).astype(np.float32)
    res, beta = residual(adi, pred, gain=gain, alpha=alpha, r_in_px=sampler.r_in, r_out_px=sampler.r_out,
                         return_gain=True)
    res[:, :, cov == 0] = 0.0
    final = derotate_collapse(res, adi.angles, imlib=imlib, collapse=collapse, nproc=nproc)
    s = snr_map(final, adi.fwhm, sampler.r_in, sampler.r_out, nproc=nproc) if snr else None
    return {"pred": pred, "residual": res, "final": final, "snr": s, "coverage": cov, "gain": beta,
            "r_in_px": float(sampler.r_in), "r_out_px": float(sampler.r_out)}


# -- classical reductions ------------------------------------------------------------------------------------

def median_adi_final(adi, imlib="vip-fft", interpolation="lanczos4", collapse="median", nproc=1, r_in_px=None,
                     r_out_px=None):
    """Median ADI: every frame minus the temporal median of its band, derotated and collapsed, ``(C, H, W)``."""
    res = (adi.cube - np.median(adi.cube, axis=1, keepdims=True)).astype(np.float32)
    field = working_annulus(res.shape, r_in_px, r_out_px)
    res = np.where(field, res, 0.0).astype(np.float32)
    return derotate_collapse(res, adi.angles, imlib, interpolation, collapse, nproc)


def pca_annular_final(adi, ncomp=10, fwhm=None, r_in_px=None, delta_rot=(0.1, 1), asize=None, imlib="vip-fft",
                      interpolation="lanczos4", collapse="median", nproc=1):
    """Annular PCA (``vip_hci.psfsub.pca_annular``) per band, ``(C, H, W)``.

    ``delta_rot`` is the rotation exclusion in FWHM; a cube with too little rotation leaves no library
    frame for some annulus and VIP raises "Too few frames", in which case the next entry of
    ``DELTA_ROT_FALLBACK`` is tried, down to no exclusion (:func:`pca_annular_baseline_with_params` also
    returns the one used).
    """
    return pca_annular_baseline_with_params(adi, ncomp, fwhm, r_in_px, delta_rot, asize, imlib, interpolation,
                                            collapse, nproc)[0]


def pca_annular_baseline_with_params(adi, ncomp=10, fwhm=None, r_in_px=None, delta_rot=(0.1, 1), asize=None,
                                     imlib="vip-fft", interpolation="lanczos4", collapse="median", nproc=1):
    """As :func:`pca_annular_final`, returning ``(final (C, H, W), delta_rot used)``."""
    fwhm = float(adi.fwhm if fwhm is None else fwhm)
    r_in = int(round(1.5 * fwhm)) if r_in_px is None else int(round(r_in_px))
    asize = fwhm if asize is None else float(asize)
    chain = [delta_rot] + [d for d in DELTA_ROT_FALLBACK if d != delta_rot]
    err = None
    for dr in chain:
        try:
            out = [pca_annular(adi.cube[c], adi.angles, ncomp=int(ncomp), fwhm=fwhm, asize=asize, radius_int=r_in,
                               delta_rot=dr, imlib=imlib, interpolation=interpolation, collapse=collapse,
                               nproc=max(1, int(nproc)), verbose=False, full_output=False)
                   for c in range(adi.n_bands)]
            return np.stack(out).astype(np.float32), dr
        except RuntimeError as e:
            if "Too few frames" not in str(e):
                raise
            err = e
    raise RuntimeError(f"annular PCA failed with every rotation exclusion of {chain}: {err}")


def pca_full_final(adi, ncomp=10, imlib="vip-fft", interpolation="lanczos4", collapse="median", nproc=1,
                   mask_center_px=None):
    """Full-frame PCA (``vip_hci.psfsub.pca``) per band, ``(C, H, W)``."""
    out = [pca(adi.cube[c], adi.angles, ncomp=int(ncomp), imlib=imlib, interpolation=interpolation, collapse=collapse,
               nproc=max(1, int(nproc)), verbose=False, mask_center_px=mask_center_px)
           for c in range(adi.n_bands)]
    return np.stack(out).astype(np.float32)


def baseline_reduce(adi, algo="median", r_in_px=None, r_out_px=None, imlib="vip-fft", snr=True, nproc=1, **kw):
    """The products of :func:`reduce` for a classical reduction, with ``pred=None``.

    Parameters
    ----------
    adi : ADICube
    algo : {"median", "pca_annular", "pca"}
    r_in_px, r_out_px : float, optional
        Working annulus of the final image and of the S/N map (1.5 FWHM to the inscribed circle by default).
    imlib : str
    snr : bool
    nproc : int
    **kw
        Parameters of the algorithm (``ncomp``, ``delta_rot``, ``asize``, ``fwhm``, ``collapse``).

    Returns
    -------
    dict with ``pred`` None, ``residual`` (median ADI only, None otherwise), ``final``, ``snr``, ``coverage``
    None, ``r_in_px``, ``r_out_px``, ``algo`` and ``params``.
    """
    r_in = 1.5 * adi.fwhm if r_in_px is None else float(r_in_px)
    r_out = adi.size / 2.0 - 1.0 if r_out_px is None else float(r_out_px)
    params = dict(kw)
    res = None
    if algo == "median":
        res = (adi.cube - np.median(adi.cube, axis=1, keepdims=True)).astype(np.float32)
        res = np.where(working_annulus(res.shape, r_in, r_out), res, 0.0).astype(np.float32)
        final = derotate_collapse(res, adi.angles, imlib=imlib, collapse=kw.get("collapse", "median"), nproc=nproc)
    elif algo == "pca_annular":
        final, used = pca_annular_baseline_with_params(adi, r_in_px=r_in, imlib=imlib, nproc=nproc, **kw)
        params["delta_rot"] = used
    elif algo == "pca":
        final = pca_full_final(adi, imlib=imlib, nproc=nproc, **kw)
    else:
        raise ValueError(f"algo must be median, pca_annular or pca, got {algo!r}")
    field = working_annulus(final.shape, r_in, r_out)
    final = np.where(field, np.nan_to_num(final), 0.0).astype(np.float32)
    s = snr_map(final, adi.fwhm, r_in, r_out, nproc=nproc) if snr else None
    return {"pred": None, "residual": res, "final": final, "snr": s, "coverage": None, "r_in_px": r_in,
            "r_out_px": r_out, "algo": algo, "params": params}
