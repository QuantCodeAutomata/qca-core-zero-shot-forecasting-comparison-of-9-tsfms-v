"""Log-HAR model on log volatility scale with log-normal bias correction.

Reference: Andersen, Bollerslev, Diebold, and Labys (2003) "Modeling and
Forecasting Realized Volatility", Econometrica.

Key design choices
------------------
* **Log volatility scale** – fits log(sigma) via a standard HAR recursion;
  the log transform produces near-Gaussian residuals and avoids
  non-negativity constraints on coefficients.
* **NNLS estimation** – applied on the log scale for consistency with the
  broader model suite (in practice log-HAR coefficients are non-negative for
  stationary volatility processes).
* **Log-normal bias correction** – retransforms as exp(fc + s²/2), where s²
  is the in-sample residual variance of the log-scale model.
* **Iterated recursive forecasting** – for h > 1 the log-scale recursion is
  applied h times; each intermediate forecast is appended to the history.
"""

import numpy as np
from scipy.optimize import nnls
from typing import Optional


class LogHARModel:
    """Log-HAR model on log volatility scale with iterated multi-step forecasting.

    Model
    -----
    log_sigma_hat_{t+1} = beta_0
                        + beta_1 * log_sigma_t
                        + beta_2 * mean(log_sigma_{t-4:t})
                        + beta_3 * mean(log_sigma_{t-21:t})

    Level forecasts are obtained via the log-normal bias-corrected
    retransformation: sigma_hat = exp(log_sigma_hat + s²/2).

    Attributes
    ----------
    beta : np.ndarray or None
        ``[beta_0, beta_1, beta_2, beta_3]`` after :meth:`fit`.
    residual_var : float
        In-sample variance of log-scale residuals; used in bias correction.
    """

    def __init__(self) -> None:
        self.beta: Optional[np.ndarray] = None
        self.residual_var: float = 0.0

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, sigma: np.ndarray) -> None:
        """Fit the Log-HAR model on in-sample volatility using NNLS.

        Parameters
        ----------
        sigma:
            1-D array of realized volatility values (``sqrt(RV)``) for the
            in-sample estimation window.  At least 23 observations required.
        """
        from src.utils.helpers import rolling_mean

        log_sigma = np.log(np.maximum(sigma, 1e-12))
        ls5  = rolling_mean(log_sigma, 5)
        ls22 = rolling_mean(log_sigma, 22)

        valid = ~(np.isnan(ls5) | np.isnan(ls22))
        idx   = np.where(valid)[0]

        if len(idx) < 4 or idx[-1] + 1 >= len(sigma):
            self.beta = np.array([0.0, 0.4, 0.3, 0.2])
            self.residual_var = 0.1
            return

        # Trim so every row has a next-day target
        if idx[-1] + 1 >= len(log_sigma):
            idx = idx[:-1]

        X = np.column_stack([
            np.ones(len(idx)),
            log_sigma[idx],
            ls5[idx],
            ls22[idx],
        ])
        y = log_sigma[idx + 1]
        self.beta, _ = nnls(X, y)

        fitted = X @ self.beta
        self.residual_var = float(np.var(y - fitted))

    # ------------------------------------------------------------------
    # Forecasting
    # ------------------------------------------------------------------

    def forecast(self, sigma_history: np.ndarray, h: int = 1) -> float:
        """Generate an h-step-ahead level forecast with log-normal bias correction.

        Parameters
        ----------
        sigma_history:
            Volatility array ending at the forecast origin.  At least 22
            observations are recommended for stable 22-day averages.
        h:
            Forecast horizon in business days.

        Returns
        -------
        float
            Level forecast of sigma_{t+h} = exp(log_fc + s²/2), floored at 1e-10.
        """
        if self.beta is None:
            raise RuntimeError('Model must be fitted before forecasting.')

        b0, b1, b2, b3 = self.beta
        log_sigma = np.log(np.maximum(sigma_history, 1e-12))
        path = list(log_sigma)

        for _ in range(h):
            arr = np.asarray(path)
            ls1  = arr[-1]
            ls5  = arr[-5:].mean()  if len(arr) >= 5  else arr.mean()
            ls22 = arr[-22:].mean() if len(arr) >= 22 else arr.mean()
            fc   = b0 + b1 * ls1 + b2 * ls5 + b3 * ls22
            path.append(fc)

        log_fc = path[-1]
        # Log-normal bias correction: E[sigma] = exp(mu + s^2/2)
        sigma_fc = np.exp(log_fc + self.residual_var / 2.0)
        return float(max(sigma_fc, 1e-10))
