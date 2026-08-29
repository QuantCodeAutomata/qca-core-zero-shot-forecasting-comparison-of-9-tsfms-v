"""HAR model on volatility scale with non-negativity constraints.

Reference: Corsi (2009) "A Simple Approximate Long-Memory Model of Realized
Volatility", Journal of Financial Econometrics.

Key design choices
------------------
* **Volatility scale** – fits sigma = sqrt(RV) rather than RV itself, which
  produces more Gaussian residuals and slightly better out-of-sample loss.
* **NNLS estimation** – enforces non-negativity on all coefficients including
  the intercept, ensuring forecasts are always positive.
* **Iterated recursive forecasting** – for h > 1 the model is applied
  repeatedly to its own output rather than estimating a separate direct-horizon
  regression.
"""

import numpy as np
from scipy.optimize import nnls
from typing import Optional


class HARModel:
    """HAR model on volatility scale with iterated multi-step forecasting.

    Model
    -----
    sigma_hat_{t+1} = beta_0
                    + beta_1 * sigma_t
                    + beta_2 * mean(sigma_{t-4:t})
                    + beta_3 * mean(sigma_{t-21:t})

    All betas are constrained to be non-negative via NNLS.

    Parameters are estimated once on the in-sample window and frozen;
    multi-step forecasts are produced by iterating the one-step recursion.

    Attributes
    ----------
    beta : np.ndarray or None
        Estimated coefficient vector ``[beta_0, beta_1, beta_2, beta_3]``
        after :meth:`fit` is called.
    """

    def __init__(self) -> None:
        self.beta: Optional[np.ndarray] = None  # [beta_0, beta_1, beta_2, beta_3]

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, sigma: np.ndarray) -> None:
        """Fit the HAR model on in-sample volatility using NNLS.

        Parameters
        ----------
        sigma:
            1-D array of realized volatility values (``sqrt(RV)``) for the
            in-sample estimation window.  At least 23 observations required
            for the 22-day rolling average.
        """
        from src.utils.helpers import rolling_mean

        sigma5  = rolling_mean(sigma, 5)
        sigma22 = rolling_mean(sigma, 22)

        valid = ~(np.isnan(sigma5) | np.isnan(sigma22))
        idx = np.where(valid)[0]

        # Guard: need at least 4 rows and a one-step-ahead target
        if len(idx) < 4 or idx[-1] + 1 >= len(sigma):
            self.beta = np.array([1e-6, 0.5, 0.3, 0.1])
            return

        # Drop the last valid index if no next-day target exists
        if idx[-1] + 1 >= len(sigma):
            idx = idx[:-1]

        X = np.column_stack([
            np.ones(len(idx)),
            sigma[idx],
            sigma5[idx],
            sigma22[idx],
        ])
        y = sigma[idx + 1]           # one-step-ahead target (h = 1)
        self.beta, _ = nnls(X, y)

    # ------------------------------------------------------------------
    # Forecasting
    # ------------------------------------------------------------------

    def forecast(self, sigma_history: np.ndarray, h: int = 1) -> float:
        """Generate an h-step-ahead forecast by iterating the one-step recursion.

        Parameters
        ----------
        sigma_history:
            Array ending at the forecast origin (time *t*).  At least 22
            observations are needed for a reliable 22-day average; shorter
            histories fall back to the available mean.
        h:
            Forecast horizon in business days.

        Returns
        -------
        float
            Point forecast of sigma_{t+h}, clipped to a minimum of 1e-10.
        """
        if self.beta is None:
            raise RuntimeError('Model must be fitted before forecasting.')

        b0, b1, b2, b3 = self.beta
        path = list(sigma_history.copy())

        for _ in range(h):
            arr = np.asarray(path)
            s1  = arr[-1]
            s5  = arr[-5:].mean()  if len(arr) >= 5  else arr.mean()
            s22 = arr[-22:].mean() if len(arr) >= 22 else arr.mean()
            fc  = b0 + b1 * s1 + b2 * s5 + b3 * s22
            path.append(max(fc, 1e-10))

        return float(path[-1])
