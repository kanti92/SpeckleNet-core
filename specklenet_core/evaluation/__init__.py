#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Injections, contrast curves and baselines: how a reduction is measured. The companion is injected with
    VIP frame by frame, the throughput and the noise are read with 1-FWHM apertures, the threshold is the
    Student t of Mawet et al. (2014), and the classical reductions return final images of the same shape as
    the models so that one curve function serves them all.
"""

from .baselines import median_adi, median_adi_baseline, pca_annular_baseline, pca_full_baseline
from .contrast import (
    FPF_5SIGMA,
    azimuths,
    contrast_curve,
    n_ring_apertures,
    paired_dmag,
    ring_apertures,
    ring_noise,
    student_threshold,
)
from .inject import aperture_flux, companion_position, inject

__all__ = ["inject", "companion_position", "aperture_flux", "contrast_curve", "paired_dmag", "azimuths",
           "ring_apertures", "ring_noise", "n_ring_apertures", "student_threshold", "FPF_5SIGMA", "median_adi",
           "median_adi_baseline", "pca_annular_baseline", "pca_full_baseline"]
