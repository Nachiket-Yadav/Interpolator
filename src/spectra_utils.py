"""
Preprocessing utilities for the synthetic stellar spectra grid.

These functions turn raw synthetic spectra onto the observed HETVIPS
wavelength grid and apply the same Boosted Median Continuum (BMC)
normalization used on the real HETVIPS data, so the interpolator trains on
inputs that look identical to what it will see at inference time.

Extracted from notebooks/01_synth_spec_processing.ipynb so the same code can be
reused by the training and inference notebooks without copy-paste.
"""

import os
import re
import warnings
from glob import glob

import numpy as np
from astropy.table import Table
from astropy.utils.exceptions import AstropyWarning
from scipy import stats
from scipy.interpolate import CubicSpline, interp1d
from tqdm import tqdm

__all__ = [
    "load_synthetic_spectra",
    "extract_params",
    "interpolate_spectra",
    "BMCcntflux",
    "load_hetvips_catalog",
]


def load_synthetic_spectra(grid_path):
    """
    Load synthetic spectra from a folder of ``.conv`` text files.

    Legacy loader for raw ``.conv`` files; the main pipeline reads
    ``conv_synthetic_specs.fits`` instead. Kept for regenerating that file.

    Files must have:
       1) wavelengths as the first column
       2) normalized flux as the second column
       3) unnormalized flux as the third column

    Args:
        grid_path (str): location of the synthetic spectra grid.

    Returns:
        s_wav (np.ndarray): wavelengths.
        s_norm_flux (np.ndarray): normalized flux (file column 2).
        s_flux (np.ndarray): unnormalized flux (file column 3).
        s_params (np.ndarray): parameters parsed from each filename,
            with entries ``[teff, logg, fe_h]``.
    """
    synth_spec_filenames = glob(os.path.join(grid_path, "*.conv"))

    s_flux = []
    s_wav = []
    s_norm_flux = []
    s_params = []

    for file in tqdm(synth_spec_filenames):
        current_spec = np.loadtxt(file)
        s_wav.append(current_spec[:, 0])
        s_norm_flux.append(current_spec[:, 1])
        s_flux.append(current_spec[:, 2])

        unprocessed_params = re.split(r"[\\/]", file)[-1].split("_")
        teff = np.float64(unprocessed_params[0][1:])
        logg = np.float64(unprocessed_params[1][1:])
        fe_h = np.float64(unprocessed_params[2][1:-10])
        s_params.append(np.array([teff, logg, fe_h]))

    print("Finished loading synthetic spectra")

    return (
        np.array(s_wav),
        np.array(s_norm_flux),
        np.array(s_flux),
        np.array(s_params),
    )


def extract_params(filenames):
    """
    Parse stellar parameters out of the grid filenames.

    Args:
        filenames (array-like): filenames encoding
            ``Teff_logg_[Fe/H]_[C/Fe]_[alpha/Fe]``.

    Returns:
        s_params (np.ndarray): shape ``(N, 5)`` array of parsed parameters.
    """
    filenames = np.atleast_1d(filenames)
    s_params = np.zeros((len(filenames), 5))

    for i, filename in enumerate(filenames):
        unprocessed_params = re.split(r"[\\/]", str(filename))[-1].split("_")
        unprocessed_params[4] = unprocessed_params[4][:-9]
        s_params[i] = np.array(unprocessed_params, dtype=np.float64)

    return s_params


def interpolate_spectra(
    wavs, flux, interpolating_wavs, interpolation_kind="cubic", cut_wavs=0
):
    """
    Interpolate spectra onto a shared wavelength grid.

    Args:
        wavs (np.ndarray): wavelengths of the spectra. Single array or array of
            arrays.
        flux (np.ndarray): flux of the spectra (normalized or unnormalized).
            Single array or array of arrays.
        interpolating_wavs (np.ndarray): target wavelength grid.
        interpolation_kind (str): ``'cubic'`` (scipy ``CubicSpline``) by
            default. Any ``interp1d`` kind is also accepted (``'linear'``,
            ``'nearest'``, ``'slinear'``, ``'quadratic'``, ``'previous'``, ...).
        cut_wavs (float): Angstroms to trim from each end of the grid. ``0``
            keeps the full grid. For HETVIPS, 1 pixel corresponds to ~2 A.

    Returns:
        interp_flux (np.ndarray): flux interpolated onto ``interpolating_wavs``.
        interp_cut_flux (np.ndarray): same, with ``cut_wavs`` Angstroms trimmed
            from each end. Only returned when ``cut_wavs`` is non-zero.
    """
    interp_flux = []
    interp_cut_flux = []

    if cut_wavs:
        wav_msk = np.where(
            (interpolating_wavs >= interpolating_wavs[0] + cut_wavs)
            & (interpolating_wavs <= interpolating_wavs[-1] - cut_wavs)
        )

    for (wav, flx) in tqdm(zip(wavs, flux)):
        if interpolation_kind == "cubic":
            f = CubicSpline(wav, flx)
        else:
            f = interp1d(wav, flx, kind=interpolation_kind)

        flux_new = f(interpolating_wavs)
        interp_flux.append(np.array(flux_new))

        if cut_wavs:
            interp_cut_flux.append(np.array(flux_new[wav_msk]))

    print("Finished interpolating spectra")

    if cut_wavs:
        return np.array(interp_flux), np.array(interp_cut_flux)
    return np.array(interp_flux)


def BMCcntflux(wavs, fluxes, width=50, ptile=98):
    """
    Boosted Median Continuum (BMC) normalization.

    Slides a box of a given width across each spectrum and takes the ``ptile``
    percentile of the flux inside the box as the local continuum, then divides
    the spectrum by that continuum.

    Args:
        wavs (np.ndarray): wavelengths of the spectra.
        fluxes (np.ndarray): flux of the spectra.
        width (float): width in Angstroms of the sliding box.
        ptile (float): percentile of the in-box flux taken as the continuum.

    Returns:
        norm_spec (np.ndarray): BMC-normalized spectra.
        continuumflux (np.ndarray): the fitted BMC continuum.
    """
    wavs = np.atleast_2d(wavs)
    fluxes = np.atleast_2d(fluxes)

    continuumflux = np.zeros_like(fluxes)  # stores the continuum
    norm_spec = np.zeros_like(fluxes)      # stores the normalized spectra

    for j, (wav, flux) in tqdm(enumerate(zip(wavs, fluxes))):
        cntmflx = np.zeros_like(flux)

        for i in np.arange(len(flux)):
            wav_mask = np.where(
                (wav >= wav[i] - (width / 2.0)) & (wav <= wav[i] + (width / 2.0))
            )[0]
            cntmpt = stats.scoreatpercentile(flux[wav_mask], ptile)  # continuum point
            cntmflx[i] = cntmpt

        norm_spec[j] = flux / cntmflx
        continuumflux[j] = cntmflx

    return norm_spec, continuumflux


def load_hetvips_catalog(path, quality_cuts=True):
    """
    Load the HETVIPS x LAMOST x Gaia cross-matched catalog for parameter inference.

    Each row is one observed HETVIPS spectrum paired with the LAMOST-pipeline
    labels for the same star, which stand in as "ground truth" when checking
    how well a synthetic-trained emulator recovers stellar parameters from
    real spectra (see ``notebooks/param_inf.ipynb``).

    Args:
        path (str or Path): FITS file produced by the HETVIPS x LAMOST x Gaia
            cross-match (e.g. ``processed_hetvipsxlamostxgaia.fits``).
        quality_cuts (bool): if True (default), flag rows as good only when
            LAMOST's own per-label quality flags are all set, the spectral
            match is unambiguous and single-star, and the flux/error arrays
            are finite and physical (err > 0 everywhere). If False, every
            row is flagged good and no LAMOST quality columns are required.

    Returns:
        obj_id (np.ndarray): object identifiers, shape ``(N,)``.
        params (np.ndarray): shape ``(N, 5)`` LAMOST labels
            ``[Teff, logg, [Fe/H], [C/Fe], [alpha/Fe]]``, used as ground
            truth for the recovered parameters.
        flux (np.ndarray): shape ``(N, P)`` RV-corrected, continuum-normalized
            observed flux on the HETVIPS wavelength grid.
        err (np.ndarray): shape ``(N, P)`` per-pixel flux uncertainty.
        good (np.ndarray): boolean mask, shape ``(N,)``, selecting rows that
            pass the quality cuts. All ``True`` when ``quality_cuts=False``.
    """
    with warnings.catch_warnings():
        # FITS header units like ''electron'.s**-1' and 'dex' aren't part of
        # the FITS standard; astropy warns on every read but the columns we
        # use are still parsed correctly, so silence the noise.
        warnings.simplefilter("ignore", AstropyWarning)
        t = Table.read(path)

    obj_id = np.array(t["ObjID"])
    params = np.stack(
        [np.array(t[c], dtype=np.float32)
         for c in ("TEFF", "LOGG", "FEH", "C_FE", "ALPHA_FE")],
        axis=1,
    )
    flux = np.array(t["ispec_corrected_spec"], dtype=np.float32)
    err = np.array(t["ispec_corrected_spec_err"], dtype=np.float32)

    if quality_cuts:
        good = (
            (np.array(t["TEFF_FLAG"]) == 1)
            & (np.array(t["LOGG_FLAG"]) == 1)
            & (np.array(t["FEH_FLAG"]) == 1)
            & (np.array(t["C_FE_FLAG"]) == 1)
            & (np.array(t["UQFLAG"]) == 1)                    # single, unambiguous spectral match
            & (np.array(t["QFLAG_CHI2"]) == b"good")           # LAMOST fit itself converged cleanly
            & (np.array(t["FLAG_SINGLESTAR"]) == b"YES")       # exclude flagged binaries
            & np.isfinite(params).all(axis=1)
            & np.isfinite(flux).all(axis=1)
            & np.isfinite(err).all(axis=1)
            & (err > 0).all(axis=1)
        )
    else:
        good = np.ones(len(t), dtype=bool)

    return obj_id, params, flux, err, good
