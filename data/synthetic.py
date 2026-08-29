"""Synthetic VOLARE-style realized-volatility data generator.

Produces realistic daily realized-measure panels via a HAR-Gamma model.
Used as a drop-in replacement when actual high-frequency data is unavailable.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple

from data.assets import (
    ALL_ASSETS, ASSET_START, ASSET_END,
    get_asset_type,
)


# ---------------------------------------------------------------------------
# Per-asset simulation
# ---------------------------------------------------------------------------

def simulate_realized_measures(ticker: str, seed: int = 42) -> pd.DataFrame:
    """Simulate daily realized measures following HAR-Gamma dynamics.

    The variance process follows a HAR recursion with Gamma-distributed
    innovations (shape = 2).  Five measures are returned:

    * **RV**   – realized variance (sum of squared 5-min returns)
    * **BPV**  – bipower variation (RV minus estimated jump component)
    * **RSpos** – positive realized semivariance
    * **RSneg** – negative realized semivariance  (RSpos + RSneg = RV)
    * **RQ**   – realized quarticity

    Parameters
    ----------
    ticker:
        Asset symbol; must appear in ``ALL_ASSETS`` or else defaults are used.
    seed:
        Base random seed.  Each ticker receives a deterministic offset so that
        cross-asset draws are independent yet reproducible.

    Returns
    -------
    pd.DataFrame
        Business-day index from the asset-class start date to ``ASSET_END``,
        with columns ``[RV, BPV, RSpos, RSneg, RQ]``.
    """
    rng = np.random.default_rng(seed + hash(ticker) % 10_000)
    asset_type = get_asset_type(ticker)
    start = ASSET_START.get(asset_type, '2015-01-02')
    dates = pd.bdate_range(start=start, end=ASSET_END)
    T = len(dates)

    # ------------------------------------------------------------------
    # HAR parameters vary by asset class
    # ------------------------------------------------------------------
    if asset_type == 'equity':
        omega, beta1, beta5, beta22 = 0.00002, 0.35, 0.35, 0.20
        base_vol = 0.015
    elif asset_type == 'fx':
        omega, beta1, beta5, beta22 = 0.000005, 0.30, 0.40, 0.20
        base_vol = 0.005
    else:  # futures
        omega, beta1, beta5, beta22 = 0.00003, 0.25, 0.40, 0.25
        base_vol = 0.012

    # Ticker-specific level heterogeneity (scale base_vol by U[0.7, 1.4])
    idx = ALL_ASSETS.index(ticker) if ticker in ALL_ASSETS else 0
    rng2 = np.random.default_rng(idx * 31_337)
    heterogeneity = rng2.uniform(0.7, 1.4)
    base_vol *= heterogeneity

    # ------------------------------------------------------------------
    # Simulate RV via HAR model with Gamma innovations
    # ------------------------------------------------------------------
    RV = np.zeros(T)
    mu = base_vol ** 2
    RV[:22] = mu * rng.gamma(2, 0.5, size=22)

    for t in range(22, T):
        rv1  = RV[t - 1]
        rv5  = RV[t - 5:t].mean()
        rv22 = RV[t - 22:t].mean()
        mu_t = omega + beta1 * rv1 + beta5 * rv5 + beta22 * rv22
        mu_t = max(mu_t, 1e-10)
        # Gamma with shape=2 and scale=mu_t/2 has mean mu_t, variance mu_t^2/2
        RV[t] = rng.gamma(2.0, mu_t / 2.0)

    # ------------------------------------------------------------------
    # BPV: realized variance minus stochastic jump component
    # ------------------------------------------------------------------
    jump_prob = 0.05 * heterogeneity
    jumps = rng.binomial(1, jump_prob, size=T)
    jump_size = rng.exponential(3 * mu, size=T) * jumps
    BPV = np.maximum(RV - jump_size * rng.uniform(0.5, 1.5, T), RV * 0.05)

    # ------------------------------------------------------------------
    # Semivariances: RS+ + RS- = RV by construction
    # Equity: negative-skewed fraction (leverage effect)
    # ------------------------------------------------------------------
    if asset_type == 'equity':
        pos_frac = rng.beta(3, 5, size=T)   # skewed towards negative semivar
    else:
        pos_frac = rng.beta(4, 4, size=T)   # roughly symmetric

    RSpos = RV * pos_frac
    RSneg = RV * (1.0 - pos_frac)

    # ------------------------------------------------------------------
    # Realized quarticity: RQ ~ chi^2-scaled, consistent with n=78 bars/day
    # ------------------------------------------------------------------
    n_intervals = 78   # 390 trading minutes / 5-minute bars
    RQ = RV ** 2 * rng.gamma(3, 1.0 / 3.0, size=T) * (n_intervals / 3.0)

    df = pd.DataFrame(
        {'RV': RV, 'BPV': BPV, 'RSpos': RSpos, 'RSneg': RSneg, 'RQ': RQ},
        index=dates,
    )
    df.index.name = 'date'
    return df


# ---------------------------------------------------------------------------
# Bulk loaders
# ---------------------------------------------------------------------------

def load_all_synthetic(seed: int = 42) -> Dict[str, pd.DataFrame]:
    """Return a dict of simulated realized-measure DataFrames for all 50 assets.

    Parameters
    ----------
    seed:
        Base random seed passed to :func:`simulate_realized_measures`.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys are ticker symbols; values are DataFrames with columns
        ``[RV, BPV, RSpos, RSneg, RQ]``.
    """
    return {ticker: simulate_realized_measures(ticker, seed=seed)
            for ticker in ALL_ASSETS}


def compute_support_bounds(
    panels: Dict[str, pd.DataFrame],
) -> Dict[str, Tuple[float, float]]:
    """Compute full-sample volatility support bounds per asset.

    The bounds are derived from the square root of the extremes of RV so
    that forecasts can be winsorized to the historically observed range:

    * ``LB_a = sqrt(min_t RV_{a,t})``
    * ``UB_a = sqrt(max_t RV_{a,t})``

    Parameters
    ----------
    panels:
        Output of :func:`load_all_synthetic` or equivalent loader.

    Returns
    -------
    dict[str, tuple[float, float]]
        Maps each ticker to ``(lower_bound, upper_bound)`` in volatility units.
    """
    bounds: Dict[str, Tuple[float, float]] = {}
    for ticker, df in panels.items():
        rv = df['RV'].dropna()
        bounds[ticker] = (float(np.sqrt(rv.min())), float(np.sqrt(rv.max())))
    return bounds
