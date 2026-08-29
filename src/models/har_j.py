"""HAR-J model on variance scale with an explicit jump component.

Reference: Andersen, Bollerslev, and Diebold (2007) "Roughing It Up:
Including Jump Components in the Measurement, Modeling, and Forecasting of
Return Volatility", Review of Economics and Statistics.

Key design choices
------------------
* **Variance scale** – fits RV directly; jump component J = max(RV - BPV, 0).
* **Direct estimation** – a separate regression is estimated for each horizon h
  (target is RV_{t+h}), avoiding the compounding of iterated forecast errors.
* **NNLS** – non-negativity constraint on all five coefficients.
"""

import numpy as np
from scipy.optimize import nnls
from typing import Optional


class HARJModel:
    """HAR-J model on variance scale with horizon-specific direct estimation.

    Model
    -----
    RV_hat_{t+h} = beta_0
                 + beta_1 * RV_t
                 + beta_2 * mean(RV_{t-4:t})
                 + beta_3 * mean(RV_{t-21:t})
                 + beta_J * J_t

    where J_t = max(RV_t - BPV_t, 0) is the estimated jump component.

    Attributes
    ----------
    beta : np.ndarray or None
        ``[beta_0, beta_1, beta_2, beta_3, beta_J]`` after :meth:`fit`.
    h : int
        Horizon for which this instance was estimated.
    """

    def __init__(self) -> None:
        self.beta: Optional[np.ndarray] = None
        self.h: int = 1

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, rv: np.ndarray, bpv: np.ndarray, h: int = 1) -> None:
        """Fit HAR-J via direct horizon-h regression using NNLS.

        Parameters
        ----------
        rv:
            In-sample realized variance array.
        bpv:
            Corresponding bipower variation array (same length as *rv*).
        h:
            Forecast horizon; the regression target is ``rv[t + h]``.
        """
        from src.utils.helpers import rolling_mean

        self.h = h
        J    = np.maximum(rv - bpv, 0.0)
        rv5  = rolling_mean(rv, 5)
        rv22 = rolling_mean(rv, 22)

        valid = ~(np.isnan(rv5) | np.isnan(rv22))
        idx   = np.where(valid)[0]
        idx   = idx[idx < len(rv) - h]   # ensure target rv[t+h] exists

        if len(idx) < 5:
            self.beta = np.array([1e-8, 0.3, 0.3, 0.2, 0.1])
            return

        y = rv[idx + h]
        X = np.column_stack([
            np.ones(len(idx)),
            rv[idx],
            rv5[idx],
            rv22[idx],
            J[idx],
        ])
        self.beta, _ = nnls(X, y)

    # ------------------------------------------------------------------
    # Forecasting
    # ------------------------------------------------------------------

    def forecast(
        self,
        rv_history: np.ndarray,
        bpv_history: np.ndarray,
        h: int = 1,
    ) -> float:
        """Produce a direct h-step-ahead variance forecast.

        Parameters
        ----------
        rv_history:
            Realized variance array ending at forecast origin *t*.
        bpv_history:
            Bipower variation array ending at forecast origin *t*.
        h:
            Forecast horizon (informational only for direct models; the
            instance should have been fitted at the same horizon).

        Returns
        -------
        float
            Point forecast of RV_{t+h}, floored at 1e-10.
        """
        if self.beta is None:
            raise RuntimeError('Model must be fitted before forecasting.')

        rv  = rv_history
        J_t = max(rv[-1] - bpv_history[-1], 0.0)
        rv5  = rv[-5:].mean()  if len(rv) >= 5  else rv.mean()
        rv22 = rv[-22:].mean() if len(rv) >= 22 else rv.mean()

        b = self.beta
        fc = b[0] + b[1]*rv[-1] + b[2]*rv5 + b[3]*rv22 + b[4]*J_t
        return float(max(fc, 1e-10))
