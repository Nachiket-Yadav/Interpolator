"""Loading and preparing the processed synthetic grid for training."""
from __future__ import annotations

import numpy as np
from astropy.table import Table

# HETVIPS observed grid: 3470-5540 Angstroms, 1036 pixels, 60 A cut per side.
WAV_FULL = np.linspace(3470, 5540, 1036)
_CUT = 60
WAV_CUT = WAV_FULL[(WAV_FULL >= WAV_FULL[0] + _CUT) & (WAV_FULL <= WAV_FULL[-1] - _CUT)]


def load_grid(path: str):
    """Read the processed grid produced by the spectra-processing notebook.

    Returns
    -------
    X : (N, 5) float32 — [Teff, logg, [Fe/H], [C/Fe], [alpha/Fe]]
    Y : (N, P) float32 — BMC-normalized flux on the cut wavelength grid
    wav : (P,) float64 — wavelength grid
    """
    t = Table.read(path)
    X = np.array(t["synth_params"], dtype=np.float32)
    Y = np.array(t["norm_flux_cut"], dtype=np.float32)
    if "cut_wavs" in t.colnames:            # stored per-row in the FITS file
        wav = np.array(t["cut_wavs"][0], dtype=np.float64)
    else:
        wav = WAV_CUT
    if Y.shape[1] != wav.size:
        raise ValueError(f"flux has {Y.shape[1]} pixels but wavelength grid "
                         f"has {wav.size} — check the cut settings")
    return X, Y, wav


def split_and_scale(X: np.ndarray, Y: np.ndarray,
                    val_frac: float = 0.2, seed: int = 42):
    """Seeded random split, then standardization fit on the TRAIN split only.

    Fitting scalers on the full dataset before splitting leaks validation
    statistics into training. The effect is small for a 10k random grid,
    but fitting on train-only is free and removes the question.

    Outputs are standardized *per wavelength pixel*: each pixel becomes a
    zero-mean, unit-variance regression target. Without this, ~continuum
    pixels (variance ~1e-4) contribute almost nothing to an MSE computed
    in raw flux units, and the network spends its budget on the mean
    spectrum. With it, the MSE is directly interpretable as "fraction of
    per-pixel variance left unexplained" (1.0 = predicting the mean).
    The std is floored so near-constant pixels don't explode the targets.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    X, Y = X[order], Y[order]

    n_val = int(val_frac * len(X))
    X_tr, X_va = X[:-n_val], X[-n_val:]
    Y_tr, Y_va = Y[:-n_val], Y[-n_val:]

    x_mean, x_std = X_tr.mean(0), X_tr.std(0)
    y_mean = Y_tr.mean(0)
    y_std = np.maximum(Y_tr.std(0), 1e-3)

    scale_x = lambda a: (a - x_mean) / x_std # For standardization of input features
    scale_y = lambda a: (a - y_mean) / y_std # For standardization of output targets
    return (scale_x(X_tr), scale_y(Y_tr), Y_tr,
            scale_x(X_va), scale_y(Y_va), Y_va,
            {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}) # Using training means to scale validation data, and returning the means/stds for later inverse scaling.
