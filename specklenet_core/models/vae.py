#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    A convolutional variational autoencoder on patches, trained as a denoiser (a noisy patch in, the
    clean one out) rather than by masking. Two strided convolutions to a latent Gaussian, two transposed
    convolutions back. The last layer is linear, since the patches are normalised about zero and a
    rectified output could not represent negative values.
"""

import torch
import torch.nn.functional as F
from torch import nn


class VAE(nn.Module):
    """``forward(x) -> (recon, mu, logvar)`` for patches ``x`` of ``(B, n_bands, size, size)``.

    Parameters
    ----------
    n_bands, size : int
        Channels and side of the patches (``size`` a multiple of 4).
    latent_dim, base_channels, hidden : int
        Latent size, channels of the first convolution (doubled in the second) and width of the dense layer.
    """

    patch_based = True
    fills_all_frames = False
    needs_ref = False

    def __init__(self, n_bands=1, size=32, latent_dim=32, base_channels=32, hidden=256):
        super().__init__()
        self.n_bands, self.size, self.latent_dim = int(n_bands), int(size), int(latent_dim)
        if self.size % 4:
            raise ValueError(f"size must be a multiple of 4, got {size}")
        c1, c2, s = int(base_channels), 2 * int(base_channels), self.size // 4
        self.c2, self.s = c2, s
        self.conv1 = nn.Conv2d(self.n_bands, c1, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.fc = nn.Linear(c2 * s * s, hidden)
        self.fc_mu = nn.Linear(hidden, self.latent_dim)
        self.fc_logvar = nn.Linear(hidden, self.latent_dim)
        self.dfc1 = nn.Linear(self.latent_dim, hidden)
        self.dfc2 = nn.Linear(hidden, c2 * s * s)
        self.deconv1 = nn.ConvTranspose2d(c2, c1, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.deconv2 = nn.ConvTranspose2d(c1, self.n_bands, kernel_size=3, stride=2, padding=1, output_padding=1)

    def encode(self, x):
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h)).flatten(1)
        h = F.relu(self.fc(h))
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        h = F.relu(self.dfc1(z))
        h = F.relu(self.dfc2(h)).reshape(z.shape[0], self.c2, self.s, self.s)
        h = F.relu(self.deconv1(h))
        return self.deconv2(h)  # linear: the patches are signed

    def reparameterize(self, mu, logvar, generator=None):
        """A sample of the latent during training (``generator`` on the device of ``mu``), the mean at inference."""
        if not self.training:
            return mu
        eps = torch.randn(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)
        return mu + eps * torch.exp(0.5 * logvar)

    def forward(self, x, generator=None):
        if x.shape[-2:] != (self.size, self.size) or x.shape[1] != self.n_bands:
            raise ValueError(f"expected (B, {self.n_bands}, {self.size}, {self.size}), got {tuple(x.shape)}")
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar, generator)), mu, logvar

    def predict_batch(self, x):
        """Reconstruction from the latent mean, without gradients, the training flag restored."""
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                return self.forward(x)[0]
        finally:
            self.train(was_training)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())
