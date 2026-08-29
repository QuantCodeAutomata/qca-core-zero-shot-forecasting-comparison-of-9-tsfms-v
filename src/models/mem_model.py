"""Multiplicative Error Model (MEM) on volatility scale.

Reference: Engle and Gallo (2006) "A Multiple Indicators Model for Volatility
Using Intra-Daily Data", Journal of Econometrics.

Key design choices
------------------
* **Volatility scale** – the model is specified for sigma = sqrt(RV) rather
  than RV, which gives Gamma-like innovation distributions closer to Exp(1).
* **Exponential QMLE** – the negative log-likelihood of an exponential
  distribution is used because it is consistent for any non-negative
  multiplicative error distribution (Gourieroux & Monfort 1995).
* **Non-negativity constraints** – omega > 0, alpha ≥ 0, beta ≥ 0,
  alpha + beta < 1 (stationarity).
* **Iterated recursive forecasting** – the conditional mean mu_{t+h} is
  propagated h steps forward; for h > 1, E[sigma_{t+j}] = mu_{t+j}
  since E[epsilon] = 1.
"""

import numpy as np
from scipy.optimize import minimize
from typing import Optional


class MEMModel:
    """Multiplicative Error Model on volatility scale.

    Model
    -----
    sigma_t = mu_t * epsilon_t,   epsilon_t ~ Exp(1)
    mu_t    = omega + alpha * sigma_{t-1} + beta * mu_{t-1}

    Estimated by exponential QMLE:
        L = Σ_t [ log(mu_t) + sigma_t / mu_t ]

    Attributes
    ----------
    omega, alpha, beta : float
        MEM parameters after :meth:`fit`.
    """

    def __init__(self) -> None:
        self.omega: float = 1e-5
        self.alpha: float = 0.10
        self.beta:  float = 0.85

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _filter_mu(self, sigma: np.ndarray) -> np.ndarray:
        """Run the MEM filter to produce the conditional mean sequence mu_t."""
        T  = len(sigma)
        mu = np.empty(T)
        mu[0] = max(float(sigma[0]), 1e-10)
        for t in range(1, T):
            mu[t] = self.omega + self.alpha * sigma[t - 1] + self.beta * mu[t - 1]
            if mu[t] <= 0:
                mu[t] = 1e-10
        return mu

    def _neg_log_likelihood(
        self, params: np.ndarray, sigma: np.ndarray
    ) -> float:
        """Exponential QMLE negative log-likelihood: Σ [log(mu_t) + sigma_t/mu_t]."""
        omega, alpha, beta = params
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1.0:
            return 1e10

        T  = len(sigma)
        mu = np.empty(T)
        mu[0] = max(float(sigma[0]), 1e-10)
        for t in range(1, T):
            mu[t] = omega + alpha * sigma[t - 1] + beta * mu[t - 1]
            if mu[t] <= 0:
                mu[t] = 1e-10

        nll = float(np.sum(np.log(mu + 1e-10) + sigma / (mu + 1e-10)))
        return nll

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, sigma: np.ndarray) -> None:
        """Estimate MEM parameters by exponential QMLE via L-BFGS-B.

        Parameters
        ----------
        sigma:
            In-sample realized volatility array (``sqrt(RV)``).
        """
        sigma = np.maximum(sigma, 1e-10)
        x0     = np.array([max(sigma.mean() * 0.05, 1e-6), 0.10, 0.85])
        bounds = [(1e-10, None), (1e-4, 0.999), (1e-4, 0.999)]

        result = minimize(
            self._neg_log_likelihood,
            x0,
            args=(sigma,),
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 200, 'ftol': 1e-8},
        )

        # Accept the optimised solution only if it improves on the starting values
        if result.success or result.fun < self._neg_log_likelihood(x0, sigma):
            self.omega, self.alpha, self.beta = result.x
        else:
            self.omega, self.alpha, self.beta = x0

    # ------------------------------------------------------------------
    # Forecasting
    # ------------------------------------------------------------------

    def forecast(self, sigma_history: np.ndarray, h: int = 1) -> float:
        """Produce an h-step-ahead conditional-mean volatility forecast.

        For h = 1, the one-step-ahead conditional mean is:
            mu_{t+1} = omega + alpha * sigma_t + beta * mu_t

        For h > 1, since E[sigma_{t+j}] = mu_{t+j} when E[epsilon] = 1:
            mu_{t+j} = omega + (alpha + beta) * mu_{t+j-1}   for j ≥ 2

        Parameters
        ----------
        sigma_history:
            Volatility array ending at the forecast origin *t*.
        h:
            Forecast horizon in business days.

        Returns
        -------
        float
            Point forecast of E[sigma_{t+h}], floored at 1e-10.
        """
        sigma = np.maximum(sigma_history, 1e-10)

        # Re-filter to obtain current mu_t
        mu = self._filter_mu(sigma)[-1]
        mu = max(mu, 1e-10)

        ab = self.alpha + self.beta

        # One step ahead (uses the last observed sigma)
        fc_mu = self.omega + self.alpha * float(sigma[-1]) + self.beta * mu

        # Subsequent steps (expected value substitution)
        for _ in range(1, h):
            fc_mu = self.omega + ab * fc_mu

        return float(max(fc_mu, 1e-10))
