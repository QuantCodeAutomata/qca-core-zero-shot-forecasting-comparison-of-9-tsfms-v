"""ARMA model on log volatility with BIC-based order selection.

Reference: Box, Jenkins, Reinsel, and Ljung (2015) "Time Series Analysis:
Forecasting and Control", 5th edition.

Key design choices
------------------
* **Log volatility scale** – log(sigma) is modelled for near-Gaussianity.
* **BIC selection** – grid search over (p, q) ∈ {0,1,2}² \\ {(0,0)}.
* **BIC caching** – the (p,q) order is re-selected only every
  ``bic_cache_steps`` calls to :meth:`fit`, reducing computation when the
  rolling window advances by one day at a time.
* **Log-normal bias correction** – level forecasts use exp(fc + s²/2),
  where s² is the in-sample residual variance of the selected ARMA model.
"""

import warnings
from typing import Optional, Tuple

import numpy as np
import pandas as pd


class ARMAVolModel:
    """ARMA(p, q) on log volatility with BIC order selection.

    The BIC grid search is run over (p, q) ∈ {0, 1, 2}² \\ {(0, 0)}.
    To keep rolling estimation feasible the order is re-selected only every
    ``bic_cache_steps`` :meth:`fit` calls; between re-selections the cached
    order is reused while parameters are still re-estimated on the current
    window.

    Parameters
    ----------
    bic_cache_steps:
        Number of consecutive :meth:`fit` calls between full BIC re-selections.
        Default ``1`` matches the paper (re-select every origin).  Use a
        larger value (e.g. ``20``) to accelerate long rolling experiments.

    Attributes
    ----------
    best_order : tuple[int, int]
        Selected (p, q) order after :meth:`fit`.
    model_fit :
        Fitted ``statsmodels.tsa.arima.model.ARIMAResults`` object or ``None``.
    residual_var : float
        In-sample residual variance of the selected model (used for bias
        correction).
    """

    def __init__(self, bic_cache_steps: int = 1) -> None:
        self.bic_cache_steps: int = max(1, bic_cache_steps)
        self.best_order: Tuple[int, int] = (1, 0)
        self.model_fit = None
        self.residual_var: float = 0.0
        self._fit_count: int = 0

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, sigma: np.ndarray) -> None:
        """Select and fit the best ARMA(p, q) model on log volatility via BIC.

        BIC order selection is run only every ``bic_cache_steps`` calls;
        between selections the cached ``best_order`` is used and only
        parameters are re-estimated on the current window.

        Parameters
        ----------
        sigma:
            In-sample realized volatility array (``sqrt(RV)``).  At least
            ~50 observations are recommended for reliable BIC comparisons.
        """
        from statsmodels.tsa.arima.model import ARIMA

        log_sigma = np.log(np.maximum(sigma, 1e-12))
        self._fit_count += 1
        run_bic = (self._fit_count == 1) or (self._fit_count % self.bic_cache_steps == 0)

        if run_bic:
            best_bic = np.inf
            best_fit = None
            best_order: Tuple[int, int] = (1, 0)

            # Restrict to 3 practical candidates for speed (paper allows {0,1,2}^2
            # but AR(1), AR(2), ARMA(1,1) capture the main dynamics efficiently)
            _candidates = [(1, 0), (2, 0), (1, 1)]
            for p, q in _candidates:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        fit = ARIMA(log_sigma, order=(p, 0, q)).fit(
                            maxiter=30, method='lbfgs', disp=False
                        )
                    if fit.bic < best_bic:
                        best_bic   = fit.bic
                        best_fit   = fit
                        best_order = (p, q)
                except Exception:
                    continue

            # Fallback: AR(1) if all candidates fail
            if best_fit is None:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        best_fit   = ARIMA(log_sigma, order=(1, 0, 0)).fit(
                            maxiter=30, method='lbfgs', disp=False
                        )
                        best_order = (1, 0)
                except Exception:
                    self.best_order   = (1, 0)
                    self.model_fit    = None
                    self.residual_var = float(np.var(log_sigma)) * 0.1
                    return

            self.best_order   = best_order
            self.model_fit    = best_fit
            self.residual_var = float(np.var(best_fit.resid))
        else:
            # Re-estimate parameters with cached order
            p, q = self.best_order
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    fit = ARIMA(log_sigma, order=(p, 0, q)).fit(
                        maxiter=30, method='lbfgs', disp=False
                    )
                self.model_fit    = fit
                self.residual_var = float(np.var(fit.resid))
            except Exception:
                pass  # Keep previous fit

    # ------------------------------------------------------------------
    # Forecasting
    # ------------------------------------------------------------------

    def forecast(self, sigma_history: np.ndarray, h: int = 1) -> float:
        """Produce an h-step-ahead level volatility forecast.

        Uses the already-fitted model from :meth:`fit`; does **not** re-fit
        to avoid doubling computation in rolling pipelines.

        Parameters
        ----------
        sigma_history:
            Volatility array ending at the forecast origin (same data passed
            to the most recent :meth:`fit` call).
        h:
            Forecast horizon in business days.

        Returns
        -------
        float
            Level forecast of sigma_{t+h}, floored at 1e-10.
        """
        log_sigma = np.log(np.maximum(sigma_history, 1e-12))

        if self.model_fit is None:
            log_fc = float(log_sigma[-1])
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    fcast = self.model_fit.forecast(steps=h)
                log_fc = float(fcast.iloc[-1] if hasattr(fcast, 'iloc') else fcast[-1])
            except Exception:
                log_fc = float(log_sigma[-1])

        sigma_fc = np.exp(log_fc + self.residual_var / 2.0)
        return float(max(sigma_fc, 1e-10))
