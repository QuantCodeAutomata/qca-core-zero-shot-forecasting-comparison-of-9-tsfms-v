"""HARQ model on variance scale with realized-quarticity interaction.

Reference: Bollerslev, Patton, and Quaedvlieg (2016) "Exploiting the Errors:
A Simple Approach for Improved Volatility Forecasting", Journal of Econometrics.

Key design choices
------------------
* **Variance scale** – fits RV directly.
* **Quarticity interaction** – the coefficient on the daily RV term is allowed
  to vary linearly with sqrt(RQ), capturing measurement-error heteroscedasticity.
* **Linearization** – the bilinear term ``beta_1Q * sqrt(RQ) * RV`` is treated
  as a separate predictor so that NNLS can still be applied.
* **Direct estimation** – separate regression per horizon h.
"""

import numpy as np
from scipy.optimize import nnls
from typing import Optional


class HARQModel:
    """HARQ model on variance scale with realized-quarticity interaction.

    Model
    -----
    RV_hat_{t+h} = beta_0
                 + (beta_1 + beta_1Q * sqrt(RQ_t)) * RV_t
                 + beta_2 * mean(RV_{t-4:t})
                 + beta_3 * mean(RV_{t-21:t})

    which is linearized as

    RV_hat_{t+h} = beta_0
                 + beta_1 * RV_t
                 + beta_1Q * (sqrt(RQ_t) * RV_t)
                 + beta_2 * mean(RV_{t-4:t})
                 + beta_3 * mean(RV_{t-21:t})

    Attributes
    ----------
    params : np.ndarray or None
        ``[beta_0, beta_1, beta_1Q, beta_2, beta_3]`` after :meth:`fit`.
    h : int
        Estimation horizon.
    """

    def __init__(self) -> None:
        self.params: Optional[np.ndarray] = None  # [b0, b1, b1Q, b2, b3]
        self.h: int = 1

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, rv: np.ndarray, rq: np.ndarray, h: int = 1) -> None:
        """Fit HARQ via linearized direct horizon-h regression using NNLS.

        Parameters
        ----------
        rv:
            In-sample realized variance array.
        rq:
            In-sample realized quarticity array (same length as *rv*).
        h:
            Forecast horizon; target is ``rv[t + h]``.
        """
        from src.utils.helpers import rolling_mean

        self.h = h
        rv5  = rolling_mean(rv, 5)
        rv22 = rolling_mean(rv, 22)

        sqrt_rq = np.sqrt(np.maximum(rq, 0.0))
        valid   = ~(np.isnan(rv5) | np.isnan(rv22) | np.isnan(sqrt_rq))
        idx     = np.where(valid)[0]
        idx     = idx[idx < len(rv) - h]

        if len(idx) < 5:
            self.params = np.array([1e-8, 0.3, 0.0, 0.3, 0.2])
            return

        y = rv[idx + h]
        X = np.column_stack([
            np.ones(len(idx)),
            rv[idx],
            sqrt_rq[idx] * rv[idx],   # linearized interaction term
            rv5[idx],
            rv22[idx],
        ])
        self.params, _ = nnls(X, y)

    # ------------------------------------------------------------------
    # Forecasting
    # ------------------------------------------------------------------

    def forecast(self, rv: np.ndarray, rq: np.ndarray, h: int = 1) -> float:
        """Produce a direct h-step-ahead variance forecast.

        Parameters
        ----------
        rv:
            Realized variance history ending at origin *t*.
        rq:
            Realized quarticity history ending at origin *t*.
        h:
            Horizon (informational; instance should be fitted at same horizon).

        Returns
        -------
        float
            Point forecast of RV_{t+h}, floored at 1e-10.
        """
        if self.params is None:
            raise RuntimeError('Model must be fitted before forecasting.')

        rv5  = rv[-5:].mean()  if len(rv) >= 5  else rv.mean()
        rv22 = rv[-22:].mean() if len(rv) >= 22 else rv.mean()
        sqrt_rq_t = np.sqrt(max(rq[-1], 0.0))

        b = self.params
        fc = (
            b[0]
            + b[1] * rv[-1]
            + b[2] * sqrt_rq_t * rv[-1]   # interaction
            + b[3] * rv5
            + b[4] * rv22
        )
        return float(max(fc, 1e-10))
