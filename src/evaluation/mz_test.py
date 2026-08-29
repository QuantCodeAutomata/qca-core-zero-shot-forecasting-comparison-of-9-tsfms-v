import numpy as np
import statsmodels.api as sm
from typing import Tuple, Dict


def mincer_zarnowitz_regression(
    sigma_hat: np.ndarray,
    sigma: np.ndarray,
    h: int = 1
) -> Dict[str, float]:
    """
    Mincer-Zarnowitz regression: sigma_t = alpha + beta * sigma_hat_t + epsilon.
    Tests H0: alpha=0, beta=1 with Newey-West HAC (lag=h-1).
    Returns: alpha, beta, R2, wald_stat, p_value, reject_5pct.
    Reference: Mincer & Zarnowitz (1969).
    """
    from scipy import stats
    valid = ~(np.isnan(sigma_hat) | np.isnan(sigma)) & (sigma_hat > 0) & (sigma > 0)
    y = sigma[valid]
    x = sigma_hat[valid]
    T = len(y)
    if T < 5:
        return {'alpha': np.nan, 'beta': np.nan, 'R2': np.nan,
                'wald_stat': np.nan, 'p_value': np.nan, 'reject_5pct': False}
    X = sm.add_constant(x)
    lag = max(0, h - 1)
    try:
        model = sm.OLS(y, X)
        result = model.fit(cov_type='HAC', cov_kwds={'maxlags': lag, 'use_correction': True})
        # Perfect linear fit: residuals ≈ 0 → HAC cov ≈ 0 → cov⁻¹ is huge.
        # Wald stat is numerically unreliable; test H0 directly via the params.
        if result.mse_resid < 1e-20:
            alpha_h = float(result.params[0])
            beta_h = float(result.params[1])
            scale = float(np.std(y)) if np.std(y) > 0 else 1.0
            h0_holds = abs(alpha_h) / scale < 1e-8 and abs(beta_h - 1.0) < 1e-8
            return {'alpha': alpha_h, 'beta': beta_h, 'R2': float(result.rsquared),
                    'wald_stat': 0.0 if h0_holds else float('inf'),
                    'p_value': 1.0 if h0_holds else 0.0,
                    'reject_5pct': not h0_holds}
        alpha_hat = float(result.params[0])
        beta_hat = float(result.params[1])
        r2 = float(result.rsquared)
        # Wald test H0: alpha=0, beta=1
        R = np.array([[1, 0], [0, 1]])
        r = np.array([0.0, 1.0])
        diff = result.params - r
        cov = result.cov_params()
        wald_stat = float(diff @ np.linalg.solve(cov, diff))
        p_val = float(1 - stats.chi2.cdf(wald_stat, df=2))
        reject = p_val < 0.05
    except Exception:
        alpha_hat, beta_hat, r2, wald_stat, p_val, reject = np.nan, np.nan, np.nan, np.nan, np.nan, False
    return {
        'alpha': alpha_hat, 'beta': beta_hat, 'R2': r2,
        'wald_stat': wald_stat, 'p_value': p_val, 'reject_5pct': reject
    }


def recursive_mz_recalibrate(
    sigma_hat_series: np.ndarray,
    sigma_series: np.ndarray,
    min_warmup: int = 30
) -> np.ndarray:
    """
    Recursive expanding-window MZ recalibration.
    For each date t, fit OLS on {(sigma_hat_tau, sigma_tau) : tau < t}
    and apply: sigma_hat_t_MZ = alpha_hat + beta_hat * sigma_hat_t.
    Never uses contemporaneous or future realized values.
    Returns array of recalibrated forecasts (nan for t < min_warmup).
    """
    T = len(sigma_hat_series)
    recalib = np.full(T, np.nan)
    for t in range(min_warmup, T):
        y_prev = sigma_series[:t]
        x_prev = sigma_hat_series[:t]
        valid = ~(np.isnan(x_prev) | np.isnan(y_prev)) & (x_prev > 0) & (y_prev > 0)
        if valid.sum() < min_warmup:
            recalib[t] = sigma_hat_series[t]  # fallback: raw
            continue
        try:
            X_mat = sm.add_constant(x_prev[valid])
            ols = sm.OLS(y_prev[valid], X_mat).fit()
            alpha_t, beta_t = ols.params[0], ols.params[1]
            recalib[t] = alpha_t + beta_t * sigma_hat_series[t]
        except Exception:
            recalib[t] = sigma_hat_series[t]
    return recalib
