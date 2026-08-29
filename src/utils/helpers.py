"""Shared utility functions for HAR-family feature construction and forecast post-processing."""

import numpy as np
from typing import Tuple


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing rolling mean of *x* with given *window*.

    Entries at indices ``0 … window-2`` are set to ``nan`` (insufficient
    history).  Uses a pure-NumPy loop so behaviour is transparent and
    avoids any pandas dependency inside model code.

    Parameters
    ----------
    x:
        1-D numeric array.
    window:
        Number of observations in the rolling window (inclusive).

    Returns
    -------
    np.ndarray
        Array of the same length as *x*.
    """
    out = np.full(len(x), np.nan)
    for i in range(window - 1, len(x)):
        out[i] = x[i - window + 1:i + 1].mean()
    return out


def prepare_har_features(
    sigma: np.ndarray,
    rv: np.ndarray,
    bpv: np.ndarray,
    rspos: np.ndarray,
    rsneg: np.ndarray,
    rq: np.ndarray,
) -> Tuple[np.ndarray, ...]:
    """Compute HAR-family lagged predictors aligned to the same index.

    All outputs share the same length as the inputs.  The first 21 positions
    of multi-period rolling features will be ``nan`` (22-day window requires
    22 observations).

    Parameters
    ----------
    sigma:
        Realized volatility (square root of RV) series.
    rv:
        Realized variance series.
    bpv:
        Bipower variation series.
    rspos:
        Positive realized semivariance.
    rsneg:
        Negative realized semivariance.
    rq:
        Realized quarticity.

    Returns
    -------
    tuple of np.ndarray
        ``(sigma1, sigma5, sigma22,
           rv1, rv5, rv22,
           J,
           rspos1, rspos5, rspos22,
           rsneg1, rsneg5, rsneg22,
           rq1)``
        where trailing numbers denote the averaging window in days.
    """
    sigma5  = rolling_mean(sigma, 5)
    sigma22 = rolling_mean(sigma, 22)

    rv5  = rolling_mean(rv, 5)
    rv22 = rolling_mean(rv, 22)

    J = np.maximum(rv - bpv, 0.0)   # jump component: max(RV - BPV, 0)

    rspos5  = rolling_mean(rspos, 5)
    rspos22 = rolling_mean(rspos, 22)
    rsneg5  = rolling_mean(rsneg, 5)
    rsneg22 = rolling_mean(rsneg, 22)

    return (
        sigma, sigma5, sigma22,
        rv, rv5, rv22,
        J,
        rspos, rspos5, rspos22,
        rsneg, rsneg5, rsneg22,
        rq,
    )


def log_normal_bias_correction(
    log_forecasts: np.ndarray,
    residuals: np.ndarray,
) -> np.ndarray:
    """Retransform log-scale forecasts with log-normal bias correction.

    When ``log y ~ N(mu, s^2)``, the optimal point forecast in levels is
    ``exp(mu + s^2/2)`` (Jensen's inequality correction).

    Parameters
    ----------
    log_forecasts:
        Forecasts in log space.
    residuals:
        In-sample log-scale residuals used to estimate ``s^2``.

    Returns
    -------
    np.ndarray
        Level-scale forecasts: ``exp(log_forecasts + s^2/2)``.
    """
    s2 = np.nanvar(residuals)
    return np.exp(log_forecasts + s2 / 2.0)


def clip_forecasts(sigma_hat: np.ndarray, lb: float, ub: float) -> np.ndarray:
    """Winsorize forecasts to the asset-specific support ``[lb, ub]``.

    Prevents economically implausible forecasts by clamping to the
    historically observed volatility range.

    Parameters
    ----------
    sigma_hat:
        Raw volatility (or variance) forecasts.
    lb:
        Lower bound (typically ``sqrt(min RV)`` over the full sample).
    ub:
        Upper bound (typically ``sqrt(max RV)`` over the full sample).

    Returns
    -------
    np.ndarray
        Clipped forecasts.
    """
    return np.clip(sigma_hat, lb, ub)
