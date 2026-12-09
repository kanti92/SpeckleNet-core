#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Loss of the denoising variational autoencoder, reconstruction plus a weighted KL term.
"""



def vae_loss(recon, target, mu, logvar, beta=1.0, reduction="mean"):
    """Mean-squared reconstruction error plus beta times the KL divergence to a unit Gaussian, per sample."""
    rec = ((recon - target) ** 2).flatten(1).sum(dim=1)
    kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(dim=1)
    per_sample = rec + beta * kl
    if reduction == "mean":
        return per_sample.mean(), rec.mean(), kl.mean()
    return per_sample, rec, kl


def kl_warmup(step, total, beta_max=1.0, warm_frac=0.3):
    """Linear ramp of beta over the first `warm_frac` of the steps."""
    warm = max(1, int(warm_frac * total))
    return float(beta_max) * min(1.0, step / warm)



