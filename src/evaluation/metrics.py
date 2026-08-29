import numpy as np
from typing import Dict, Optional


def compute_mse(sigma_hat: np.ndarray, sigma: np.ndarray) -> float:
    """MSE on volatility scale: mean((sigma_hat - sigma)^2)"""
    valid = ~(np.isnan(sigma_hat) | np.isnan(sigma))
    if valid.sum() == 0:
        return np.nan
    return float(np.mean((sigma_hat[valid] - sigma[valid])**2))


def compute_qlike(rv_hat: np.ndarray, rv: np.ndarray) -> float:
    """
    QLIKE loss on variance scale.
    L = RV / RV_hat - log(RV / RV_hat) - 1
    Reference: Patton (2011), Eq (3).
    """
    valid = ~(np.isnan(rv_hat) | np.isnan(rv)) & (rv_hat > 0) & (rv > 0)
    if valid.sum() == 0:
        return np.nan
    ratio = rv[valid] / rv_hat[valid]
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def compute_qlike_pointwise(rv_hat: np.ndarray, rv: np.ndarray) -> np.ndarray:
    """Pointwise QLIKE losses for DM test."""
    out = np.full(len(rv_hat), np.nan)
    valid = (rv_hat > 0) & (rv > 0) & ~np.isnan(rv_hat) & ~np.isnan(rv)
    ratio = rv[valid] / rv_hat[valid]
    out[valid] = ratio - np.log(ratio) - 1.0
    return out


def winsorize_forecast(sigma_hat: float, lb: float, ub: float) -> float:
    """Clip sigma forecast to [lb, ub] support bounds."""
    return float(np.clip(sigma_hat, lb, ub))


def winsorize_array(sigma_hat: np.ndarray, lb: float, ub: float) -> np.ndarray:
    """Clip sigma forecast array to [lb, ub] support bounds."""
    return np.clip(sigma_hat, lb, ub)


def compute_qlike_ratio(qlike_model: float, qlike_benchmark: float) -> float:
    """QLIKE ratio relative to benchmark (e.g. Log-HAR)."""
    if np.isnan(qlike_benchmark) or qlike_benchmark == 0:
        return np.nan
    return qlike_model / qlike_benchmark
