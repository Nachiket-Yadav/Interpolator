"""Network architecture and a self-contained inference wrapper.

This module is the single source of truth for the architecture. Both
training and inference import from here. PyTorch's ``load_state_dict``
matches weights by *parameter name*, so two independently written class
definitions (e.g. an ``nn.Sequential`` in one notebook and ``fc1..fc4``
attributes in another) produce incompatible checkpoints even when the
layer shapes are identical. Defining the model once removes that
failure mode entirely.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class SpectralFluxPredictor(nn.Module):
    """MLP emulator mapping stellar parameters to a normalized spectrum.

    Inputs are assumed to be *standardized* (zero mean, unit variance per
    parameter). Outputs are in *standardized flux* space (per-pixel zero
    mean, unit variance over the training set). Use :class:`SpectrumEmulator`
    for physical-units-in / flux-out prediction.

    Notes on the design choices:

    * ``Tanh`` hidden activations: the parameter -> flux map is smooth,
      and saturating activations produce smooth interpolants. (GELU/SiLU
      work equally well; ReLU gives piecewise-linear outputs.)
    * No dropout by default: this is a deterministic interpolation task
      trained on noiseless synthetic spectra. Dropout injects gradient
      noise and imposes a loss floor without any overfitting to prevent.
    """

    def __init__(self, n_params: int = 5, n_pixels: int = 976,
                 hidden: tuple = (128, 256, 512), dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = []
        d = n_params
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, n_pixels))  # linear output for regression
        self.net = nn.Sequential(*layers)
        self.arch = {"n_params": n_params, "n_pixels": n_pixels,
                     "hidden": list(hidden), "dropout": dropout}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpectrumEmulator:
    """Physical-units-in, flux-out wrapper around a trained checkpoint.

    All input/output scaling lives *inside* this class. Feeding raw
    physical parameters (Teff ~ 6000) into a Tanh network trained on
    standardized inputs saturates 100% of the first-layer units and
    returns the same spectrum for every star; wrapping the scaling here
    makes that bug impossible to write at the call site.

    The checkpoint is self-contained: it stores the architecture spec,
    the weights, both scalers, and the wavelength grid, so inference
    needs no side files (no ``label_scaler.pkl``).
    """

    def __init__(self, model: SpectralFluxPredictor,
                 x_mean, x_std, y_mean, y_std, wavelength=None):
        self.model = model.eval()
        as_t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32) # Function to convert numpy arrays to torch tensors
        self.x_mean, self.x_std = as_t(x_mean), as_t(x_std)
        self.y_mean, self.y_std = as_t(y_mean), as_t(y_std)
        self.wavelength = None if wavelength is None else np.asarray(wavelength)

    # ------------------------------------------------------------------ #
    @classmethod
    def from_checkpoint(cls, path: str) -> "SpectrumEmulator":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = SpectralFluxPredictor(**ckpt["arch"])
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, ckpt["x_mean"], ckpt["x_std"],
                   ckpt["y_mean"], ckpt["y_std"], ckpt.get("wavelength"))

    def save(self, path: str) -> None:
        torch.save({
            "arch": self.model.arch,
            "state_dict": self.model.state_dict(),
            "x_mean": self.x_mean.numpy(), "x_std": self.x_std.numpy(),
            "y_mean": self.y_mean.numpy(), "y_std": self.y_std.numpy(),
            "wavelength": self.wavelength,
        }, path)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def predict(self, params_physical) -> np.ndarray:
        """Predict normalized flux for parameters in physical units.

        Parameters
        ----------
        params_physical : array-like, shape (5,) or (N, 5)
            [Teff, logg, [Fe/H], [C/Fe], [alpha/Fe]] in physical units.
        """
        p = torch.as_tensor(np.atleast_2d(params_physical), dtype=torch.float32)
        p_std = (p - self.x_mean) / self.x_std
        flux = self.model(p_std) * self.y_std + self.y_mean # Model takes in standardized parameters, outputs standardized flux, which is then converted back to physical flux units
        return flux.numpy().squeeze()

    def forward_std(self, p_std: torch.Tensor) -> torch.Tensor:
        """Differentiable forward pass in *standardized* parameter space.

        Returns flux in physical (normalized-flux) units while keeping the
        graph intact — this is the entry point for gradient-based parameter
        inference (e.g. LBFGS fitting of observed spectra).
        """
        return self.model(p_std) * self.y_std + self.y_mean

    def to_std(self, params_physical) -> torch.Tensor:
        """Convert physical parameters to standardized space for inference."""
        p = torch.as_tensor(np.atleast_1d(params_physical), dtype=torch.float32, device=self.x_mean.device)
        return (p - self.x_mean) / self.x_std

    def to_physical(self, p_std: torch.Tensor) -> np.ndarray:
        """Convert standardized parameters back to physical units."""
        return (p_std.detach() * self.x_std + self.x_mean).cpu().numpy()
    
    def to(self, device):
        self.model.to(device)
        self.y_std = self.y_std.to(device)
        self.y_mean = self.y_mean.to(device)
        self.x_std = self.x_std.to(device)
        self.x_mean = self.x_mean.to(device)
        return self
