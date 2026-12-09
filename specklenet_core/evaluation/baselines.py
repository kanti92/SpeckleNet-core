#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    The classical reductions a model is compared with, each returning the final derotated image per band
    with the same derotation as the models so that a contrast curve or a paired comparison measures the
    algorithm and not the interpolation. Median ADI (the frame minus the temporal median) is the floor,
    annular PCA with a rotation exclusion is the reference of the papers, full-frame PCA is here for
    completeness. The algorithms themselves live in inference.reduce, which may not import this stage;
    this module gives them the names and the signatures of the evaluation.
"""

from ..inference.reduce import median_adi_final, pca_annular_baseline_with_params, pca_full_final


def median_adi(adi, imlib="vip-fft", collapse="median", nproc=1, r_in_px=None, r_out_px=None):
    """Median ADI final image ``(C, H, W)``: every frame minus the temporal median of its band, derotated
    and collapsed; zero outside ``[r_in_px, r_out_px)`` when given."""
    return median_adi_final(adi, imlib=imlib, collapse=collapse, nproc=nproc, r_in_px=r_in_px, r_out_px=r_out_px)


def pca_annular_baseline(adi, ncomp=10, fwhm=None, r_in_px=None, delta_rot=(0.1, 1), asize=None, imlib="vip-fft",
                         nproc=1, collapse="median", return_params=False):
    """Annular PCA final image ``(C, H, W)`` with ``vip_hci.psfsub.pca_annular``.

    Parameters
    ----------
    adi : ADICube
    ncomp : int
        Principal components per annulus.
    fwhm : float, optional
        PSF width in pixels (``adi.fwhm`` by default).
    r_in_px : float, optional
        Inner radius of the first annulus (1.5 FWHM by default).
    delta_rot : float or (float, float)
        Rotation exclusion in FWHM (VIP's default grows from 0.1 at the inner annulus to 1 at the outer
        one). When it leaves too few frames the chain ``(0.1, 1) -> 0.1 -> 0`` is followed.
    asize : float, optional
        Annulus width in pixels (one FWHM by default).
    imlib, nproc, collapse : str, int, str
    return_params : bool
        Also return the ``delta_rot`` actually used.
    """
    final, used = pca_annular_baseline_with_params(adi, ncomp=ncomp, fwhm=fwhm, r_in_px=r_in_px, delta_rot=delta_rot,
                                                   asize=asize, imlib=imlib, collapse=collapse, nproc=nproc)
    return (final, {"delta_rot": used}) if return_params else final


def pca_full_baseline(adi, ncomp=10, imlib="vip-fft", nproc=1, collapse="median", mask_center_px=None):
    """Full-frame PCA final image ``(C, H, W)`` with ``vip_hci.psfsub.pca``."""
    return pca_full_final(adi, ncomp=ncomp, imlib=imlib, collapse=collapse, nproc=nproc, mask_center_px=mask_center_px)


def median_adi_baseline(adi, **kw):
    """Alias of :func:`median_adi`, the name of the architecture document."""
    return median_adi(adi, **kw)
