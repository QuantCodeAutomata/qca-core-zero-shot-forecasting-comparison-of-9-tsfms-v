# Realized-Volatility Forecasting Research Repository

## Project Structure
```
src/
  evaluation/          # Forecast evaluation framework
    __init__.py
    metrics.py         # MSE, QLIKE, pointwise losses, winsorization
    dm_test.py         # Diebold-Mariano test + pairwise win rates
    mcs.py             # Hansen-Lunde-Nason Model Confidence Set (bootstrap)
    mz_test.py         # Mincer-Zarnowitz regression + recursive recalibration
    gr_test.py         # Giacomini-Rossi fluctuation test
    pipeline.py        # Rolling-window forecast generation (all 17 models)
  models/              # Econometric and TSFM forecast models
    har.py             # HAR model
    tsfm_stubs.py      # TSFM stub models (AR(1)-based placeholders)
  utils/
    helpers.py
data/                  # Raw and processed data
exp/                   # Experiment configs / scripts
results/               # Output artifacts
tests/                 # Test suite
```

## Key Design Decisions
- **Benchmark**: Log-HAR is the primary benchmark for QLIKE ratios.
- **Loss functions**: QLIKE (variance scale, Patton 2011) is the primary metric; MSE on sigma scale is secondary.
- **Rolling window**: 1000-day estimation window for all econometric models.
- **TSFM stubs**: `src/models/tsfm_stubs.py` contains AR(1)-based stubs for 9 TSFMs; replace with real inference when GPU/packages are available.
- **MCS**: Custom moving-block bootstrap MCS (B=10000, block_size=22, alpha=0.10); no standard library equivalent exists.
- **GR test**: Custom Giacomini-Rossi (2010) fluctuation test; critical value 2.80 at 5% (from GR Table 1).
- **DM test**: HAC lag = h-1 (Bartlett), two-sided t-test with T-1 df.
- **MZ recalibration**: Strictly expanding-window (no look-ahead); falls back to raw forecast if < min_warmup valid observations.

## Model Registry
### Econometric (8)
`HAR`, `HAR-J`, `HAR-RS`, `HARQ`, `Log-HAR`, `ARFIMA`, `ARMA`, `MEM`

### TSFM Stubs (9)
`Chronos-Bolt-S`, `Chronos-Bolt-B`, `Moirai-2.0-S`, `Moirai-MoE-S`, `Lag-Llama`, `TimesFM-2.5`, `Toto`, `Sundial`, `TTM`

Context limits: `Moirai-MoE-S` and `TTM` are capped at 512; all others at 1000.

## Dependencies
Core: `numpy`, `scipy`, `statsmodels`, `pandas`

## Import Pattern
```python
from src.evaluation.metrics import compute_qlike, compute_mse
from src.evaluation.dm_test import diebold_mariano_test, compute_dm_win_rates
from src.evaluation.mcs import ModelConfidenceSet
from src.evaluation.mz_test import mincer_zarnowitz_regression, recursive_mz_recalibrate
from src.evaluation.gr_test import giacomini_rossi_test
from src.models.tsfm_stubs import ALL_TSFM_CLASSES, ALL_TSFM_NAMES
from src.evaluation.pipeline import run_rolling_forecasts, aggregate_results
```

## Notes
- `pipeline.py` defers econometric model imports inside `run_rolling_forecasts` to avoid import errors when those model files are not yet present.
- `src/__init__.py` and `src/models/__init__.py` are required for the package import structure to work.
- Augmented HAR models (HAR-J, HAR-RS, HARQ) skip the first 22 forecast origins (require 22-day regressors).

## Experiment File Conventions (exp_1 – exp_6)
- `RESULTS_DIR = Path(__file__).parent.parent / 'results'` in every exp file.
- `matplotlib.use('Agg')` is set **before** `import matplotlib.pyplot as plt` in every exp file.
- Every exp file exposes a `save_results(...)` function that writes at least one CSV and one PNG into `RESULTS_DIR`.
- Every exp file exposes a `run_experiment_N(...)` function as the main entry point.
- All 6 files import without errors; verified via `python -m importlib` round-trip.

## Known Bug Fixed
**`src/evaluation/mz_test.py` — `mincer_zarnowitz_regression`**

When `sigma_hat` is an exact linear function of `sigma` (e.g., perfect forecast or a perfectly scaled forecast), OLS residuals are identically zero, making the HAC covariance matrix ≈ 0. Its inverse is then numerically enormous, causing the Wald statistic to blow up even though `params - [0,1]` may be near machine epsilon.

**Fix (lines 30–40):** After fitting, if `result.mse_resid < 1e-20`, skip the Wald computation and directly compare `params` to the null hypothesis `[alpha=0, beta=1]` using a relative scale tolerance of `1e-8`. If H0 holds (e.g. perfect unbiased forecast), return `wald_stat=0, p_value=1, reject_5pct=False`; if params differ from H0 (e.g., `sigma_hat = 3 * sigma` → `beta ≈ 1/3`), return `wald_stat=inf, p_value=0, reject_5pct=True`.

This threshold (`1e-20`) is safely below any realistic forecast-error variance for sigma values in [0.005, 0.05], so it does not affect normal usage.
