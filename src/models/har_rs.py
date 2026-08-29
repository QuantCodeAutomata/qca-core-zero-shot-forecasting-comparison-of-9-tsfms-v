"""HAR-RS model on variance scale with signed realized semivariances.

Reference: Patton and Sheppard (2015) "Good Volatility, Bad Volatility:
Signed Jumps and the Persistence of Volatility", Review of Economics and
Statistics.

Key design choices
------------------
* **Variance scale** – fits RV directly.
* **Semivariance decomposition** – replaces the single RV predictor at each
  lag with RS+ and RS- separately, capturing leverage-effect asymmetry.
* **Direct estimation** – separate regression per horizon h.
* **NNLS** – seven non-negative coefficients (intercept + 6 semivariance lags).
"""

import numpy as np
from scipy.optimize import nnls
from typing import Optional


class HARRSModel:
    """HAR-RS model on variance scale using positive/negative semivariances.

    Model
    -----
    RV_hat_{t+h} = beta_0
                 + beta_1p * RS+_t     + beta_1n * RS-_t
                 + beta_2p * mean(RS+_{t-4:t}) + beta_2n * mean(RS-_{t-4:t})
                 + beta_3p * mean(RS+_{t-21:t}) + beta_3n * mean(RS-_{t-21:t})

    Attributes
    ----------
    beta : np.ndarray or None
        ``[b0, b1p, b1n, b2p, b2n, b3p, b3n]`` after :meth:`fit`.
    h : int
        Estimation horizon.
    """

    def __init__(self) -> None:
        self.beta: Optional[np.ndarray] = None
        self.h: int = 1

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(
        self,
        rv: np.ndarray,
        rspos: np.ndarray,
        rsneg: np.ndarray,
        h: int = 1,
    ) -> None:
        """Fit HAR-RS via direct horizon-h regression using NNLS.

        Parameters
        ----------
        rv:
            In-sample realized variance (regression target).
        rspos:
            Positive realized semivariance (RS+).  Must satisfy
            ``rspos + rsneg ≈ rv`` element-wise.
        rsneg:
            Negative realized semivariance (RS-).
        h:
            Forecast horizon; target is ``rv[t + h]``.
        """
        from src.utils.helpers import rolling_mean

        self.h = h
        rsp5  = rolling_mean(rspos, 5)
        rsn5  = rolling_mean(rsneg, 5)
        rsp22 = rolling_mean(rspos, 22)
        rsn22 = rolling_mean(rsneg, 22)

        valid = ~(np.isnan(rsp5) | np.isnan(rsn5) | np.isnan(rsp22) | np.isnan(rsn22))
        idx   = np.where(valid)[0]
        idx   = idx[idx < len(rv) - h]

        if len(idx) < 7:
            self.beta = np.ones(7) * 0.1
            return

        y = rv[idx + h]
        X = np.column_stack([
            np.ones(len(idx)),
            rspos[idx],  rsneg[idx],
            rsp5[idx],   rsn5[idx],
            rsp22[idx],  rsn22[idx],
        ])
        self.beta, _ = nnls(X, y)

    # ------------------------------------------------------------------
    # Forecasting
    # ------------------------------------------------------------------

    def forecast(
        self,
        rv: np.ndarray,
        rspos: np.ndarray,
        rsneg: np.ndarray,
        h: int = 1,
    ) -> float:
        """Produce a direct h-step-ahead variance forecast.

        Parameters
        ----------
        rv:
            Realized variance history ending at origin *t* (used only for
            the docstring; not directly used in computation — the semivariances
            carry all required information).
        rspos:
            Positive semivariance history ending at origin *t*.
        rsneg:
            Negative semivariance history ending at origin *t*.
        h:
            Horizon (informational; instance should be fitted at same horizon).

        Returns
        -------
        float
            Point forecast of RV_{t+h}, floored at 1e-10.
        """
        if self.beta is None:
            raise RuntimeError('Model must be fitted before forecasting.')

        rsp5  = rspos[-5:].mean()  if len(rspos) >= 5  else rspos.mean()
        rsn5  = rsneg[-5:].mean()  if len(rsneg) >= 5  else rsneg.mean()
        rsp22 = rspos[-22:].mean() if len(rspos) >= 22 else rspos.mean()
        rsn22 = rsneg[-22:].mean() if len(rsneg) >= 22 else rsneg.mean()

        b = self.beta
        fc = (
            b[0]
            + b[1] * rspos[-1] + b[2] * rsneg[-1]
            + b[3] * rsp5      + b[4] * rsn5
            + b[5] * rsp22     + b[6] * rsn22
        )
        return float(max(fc, 1e-10))
