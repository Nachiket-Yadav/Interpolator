# Stellar Spectra Interpolator

A neural-network emulator for stellar spectra, plus a gradient-based pipeline that
uses it to recover stellar parameters from observed spectra.

The emulator maps five stellar labels — **Teff, log g, [Fe/H], [C/Fe], [α/Fe]** — to
a 976-pixel continuum-normalized spectrum on the HETVIPS wavelength grid
(3530–5480 Å), trained on a grid of 10,000 synthetic spectra. Because the network is
differentiable, it can be run "backwards": starting from an observed spectrum, gradient
descent on the input labels recovers the parameters that best reproduce it. This turns a
high dimensional radiative-transfer calculation into a ~1 ms forward pass, and makes
fitting real, noisy spectra fast enough to run on an entire survey at once.

| label (input) | range |
|---|---|
| Teff | 4000 – 7500 K |
| log g | 0.01 – 5.0 |
| [Fe/H] | −3.0 – 1.0 |
| [C/Fe] | −0.75 – 1.25 |
| [α/Fe] | −0.3 – 0.8 |

## Architecture

```python
from src.model import SpectrumEmulator
em = SpectrumEmulator.from_checkpoint("spectra_interpolator.pt")
flux = em.predict([5777, 4.44, 0.0, 0.0, 0.0])   # physical units in, normalized flux out
```

**`SpectralFluxPredictor`** (`src/model.py`) is a plain MLP: `5 → 128 → 256 → 512 →
976` with `Tanh` hidden activations and a linear output layer (666k parameters). 
**`Tanh`** is used because the label → flux map is smooth, and saturating activations
produce smooth interpolants. Parameter inference differentiates *through* the 
network (`∂flux/∂labels`), and a piecewise-linear (ReLU) network gives a piecewise-constant, 
uninformative gradient in places.


**`SpectrumEmulator`** is the wrapper around a trained checkpoint used for parameter inference.
It takes in raw physical labels (Teff ≈ 6000) into the network which is trained on standardized inputs, 
and returns nearly the same spectrum for every star. The saved checkpoint is fully
self-contained (architecture spec, weights, both scalers, and the wavelength grid),
so `from_checkpoint` is the only thing anything downstream ever needs to call.

## Pipeline

| notebook | does |
|---|---|
| [`01_synth_spec_processing.ipynb`](notebooks/01_synth_spec_processing.ipynb) | Resamples the high-resolution synthetic grid onto the observed HETVIPS wavelength grid (cubic spline), trims 60 Å from each edge to match the cuts applied to real HETVIPS data, and continuum-normalizes with the same Boosted-Median-Continuum (BMC) algorithm used on observations — so training data looks exactly like what the model is later fit against. Writes `processed_synth_grid.fits`. |
| [`02_train_interpolator.ipynb`](notebooks/02_train_interpolator.ipynb) | Trains `SpectralFluxPredictor` and writes the self-contained checkpoint `spectra_interpolator.pt`. |
| [`03_param_inf.ipynb`](notebooks/03_param_inf.ipynb) | Recovers stellar labels from real HETVIPS spectra by minimizing χ² = mean(((pred − obs)/σ_obs)²) through the frozen, differentiable emulator, then checks the recovered labels against LAMOST-pipeline values for the same stars. |

## Results

### Emulator accuracy (10,000-spectrum synthetic grid, 8,000 train / 2,000 validation)

| metric (% of continuum) | value |
|---|---|
| RMS error | 0.405% |
| median \|error\| | 0.124% |
| 95th percentile | 0.771% |
| worst pixel | 14.6% |

![training curves](figures/training_curves.png)

Training and validation loss track each other closely throughout — the earlier
version of this network (dropout + a too-small learning rate) instead plateaued with
train loss stuck at half of validation loss; see *Notes* below.

![per-pixel error](figures/pixel_error.png)

Error is highest in the cores of the deepest absorption lines and near the crowded
Ca H&K region below 4000 Å, and lowest in the continuum — exactly where a
per-pixel-standardized MSE loss should put its remaining error budget.

![validation predictions](figures/val_predictions.png)

Three held-out grid spectra spanning cool/metal-poor to hot/metal-poor: emulator
output (dashed) is visually indistinguishable from the synthetic truth (solid), with
the residual (offset by +0.2 for visibility) essentially flat.

### Parameter inference on real HETVIPS spectra

Of 2,981 cross-matched HETVIPS × LAMOST × Gaia spectra, 2,022 (68%) pass quality cuts
(clean LAMOST fit flags, single-star, finite flux/errors) and are fit against the
emulator. Fitting each star independently with LBFGS — the approach used for the
single-star sanity check in the notebook — takes ~8 seconds per star on a GPU, because
the network is tiny enough that Python-loop and kernel-launch overhead dominate the
actual compute. The batch fit instead optimizes a single `(N, 5)` label tensor with
Adam: since the MLP applies its weights to every row independently and Adam's moment
estimates are elementwise, this is mathematically identical to N independent per-star
fits, just issued as one batched GPU op — **2,022 stars fit in ~3.6 s** (1.8 ms/star)
instead of ~4.5 hours.

![predicted vs real](figures/hetvips_pred_vs_real.png)

| parameter | RMS | median \|error\| | bias |
|---|---|---|---|
| Teff | 417 K | 384 K | −384 K |
| log g | 0.76 dex | 0.66 dex | +0.70 dex |
| [Fe/H] | 2.21 dex | 2.23 dex | −2.19 dex |
| [C/Fe] | 0.53 dex | 0.51 dex | −0.49 dex |
| [α/Fe] | 0.21 dex | 0.13 dex | +0.12 dex |

![RMS per parameter](figures/hetvips_rms_per_param.png)

**Teff recovers alright** (RMS 417 K against a 3,500 K label range, around the
1:1 line). **log g, [Fe/H], and [C/Fe] do not** — a large fraction of fits are pinned
against the fit bounds (e.g. log g saturating at 5.0), and the bias is large relative
to the label range. This is likely because each prediction currently uses only one
set initial guess. This inital guess can be improved by matching each observed spectrum
to a synthetic spectrum from the training grid and using its labels. Log g and the abundance ratios
depend on subtler line-depth ratios. That domain gap, not the emulator's own accuracy (0.4% RMS
on synthetic spectra), is likely the current bottleneck for the abundance-sensitive labels.

## Repository structure

```
├── src/
│   ├── model.py          # SpectralFluxPredictor (the network) + SpectrumEmulator (safe I/O wrapper)
│   ├── data.py           # grid loading, seeded split, input/output standardization
│   └── spectra_utils.py  # synthetic-grid preprocessing + HETVIPS catalog loading
├── notebooks/
│   ├── 01_synth_spec_processing.ipynb
│   ├── 02_train_interpolator.ipynb
│   └── 03_param_inf.ipynb
├── figures/               # written by notebooks 02 and 03
└── spectra_interpolator.pt   # trained checkpoint (weights + scalers + wavelength grid)
```

Synthetic-grid and observed-catalog FITS files, and intermediate `.npy` arrays, are
git-ignored — they're large, and each is regenerated by the notebook that produced it
(see the pipeline table above). The trained checkpoint `spectra_interpolator.pt`
(~3 MB) is committed so `SpectrumEmulator.predict` and parameter inference work
without retraining.

## Setup

```bash
pip install -r requirements.txt
```

## Notes

An earlier version of this emulator plateaued at ~2.2% validation RMS flux error —
an order of magnitude worse than the 0.4% a smooth synthetic grid should allow. I
found five compounding issues: an Adam learning rate 100× too small,
dropout imposing a noise floor on a noiseless deterministic task, a χ²-style loss
that blew up wherever the true flux approached zero, evaluation code that fed raw
physical labels into a network trained on standardized inputs (saturating every
`Tanh` unit), and training/inference notebooks that each defined their own
architecture class, so trained weights couldn't even load into the inference model.
All five are structurally fixed in the current code: standardization lives inside
`SpectrumEmulator` so it can't be skipped at a call site, and `src/model.py` is the
single architecture definition both training and inference import.
