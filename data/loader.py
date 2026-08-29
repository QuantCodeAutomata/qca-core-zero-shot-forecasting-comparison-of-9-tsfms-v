"""Realized-measure panel loader.

Attempts to fetch 5-minute bar data from the Massive API and compute
standard realized measures.  Falls back transparently to synthetic data
when the API key is absent or any network / parsing error occurs.
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, Optional


# ---------------------------------------------------------------------------
# Massive API integration
# ---------------------------------------------------------------------------

def load_from_massive(ticker: str, start: str, end: str) -> Optional[pd.DataFrame]:
    """Fetch 5-minute bars from the Massive API and compute realized measures.

    Reads ``MASSIVE_API_KEY`` (or ``MASSIVE_TOKEN``) from the environment.
    Returns ``None`` when the key is absent, no data is returned, or any
    exception is raised, so callers can fall back to synthetic data cleanly.

    Realized measures computed
    --------------------------
    * **RV**    – sum of squared 5-min log-returns per business day
    * **BPV**   – (π/2) · Σ |r_t| · |r_{t-1}| (bipower variation, Barndorff-Nielsen & Shephard 2004)
    * **RSpos** – sum of squared positive 5-min log-returns
    * **RSneg** – sum of squared negative 5-min log-returns
    * **RQ**    – (n/3) · Σ r_t^4  (realized quarticity scaling)

    Parameters
    ----------
    ticker:
        Asset symbol accepted by the Massive API.
    start, end:
        ISO date strings (``'YYYY-MM-DD'``).

    Returns
    -------
    pd.DataFrame or None
        Business-day index with columns ``[RV, BPV, RSpos, RSneg, RQ]``,
        or ``None`` on failure.
    """
    api_key = os.getenv('MASSIVE_API_KEY') or os.getenv('MASSIVE_TOKEN')
    if not api_key:
        return None

    try:
        from massive import RESTClient  # type: ignore[import]

        client = RESTClient(api_key=api_key)
        aggs = list(client.list_aggs(
            ticker=ticker, multiplier=5, timespan='minute',
            from_=start, to=end, limit=50_000, adjusted=True,
        ))
        if not aggs:
            return None

        df5 = pd.DataFrame([{
            'timestamp': pd.Timestamp(a.timestamp, unit='ms', tz='UTC'),
            'open': a.open, 'high': a.high, 'low': a.low,
            'close': a.close, 'volume': a.volume,
        } for a in aggs])
        df5 = df5.sort_values('timestamp').set_index('timestamp')

        df5['log_ret']    = np.log(df5['close'] / df5['close'].shift(1))
        df5['log_ret_sq'] = df5['log_ret'] ** 2

        # Realized variance: Σ r_t^2 per day
        daily = df5['log_ret_sq'].resample('B').sum().rename('RV')

        # Bipower variation: (π/2) · Σ |r_t| · |r_{t-1}|
        df5['bpv_term'] = (np.pi / 2) * df5['log_ret'].abs() * df5['log_ret'].shift(1).abs()
        bpv = df5['bpv_term'].resample('B').sum().rename('BPV')

        # Signed semivariances
        rsp = (df5.loc[df5['log_ret'] > 0, 'log_ret_sq']
                  .resample('B').sum().rename('RSpos'))
        rsn = (df5.loc[df5['log_ret'] < 0, 'log_ret_sq']
                  .resample('B').sum().rename('RSneg'))

        # Realized quarticity: (n/3) · Σ r_t^4
        n_bars = df5['log_ret_sq'].resample('B').count()
        rq = ((n_bars / 3.0) * df5['log_ret'] ** 4).resample('B').sum().rename('RQ')

        result = pd.concat([daily, bpv, rsp, rsn, rq], axis=1).dropna(subset=['RV'])
        result[['RSpos', 'RSneg']] = result[['RSpos', 'RSneg']].fillna(0.0)
        result['BPV'] = result['BPV'].clip(upper=result['RV'])
        return result

    except Exception as exc:
        print(f'Massive API error for {ticker}: {exc}')
        return None


# ---------------------------------------------------------------------------
# High-level panel loader
# ---------------------------------------------------------------------------

def load_panel(
    tickers: list,
    use_synthetic: bool = True,
    synthetic_seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """Load a realized-measure panel for the requested tickers.

    Resolution order
    ----------------
    1. **Massive API** (when ``use_synthetic=False`` and key is set).
    2. **Synthetic data** via :func:`data.synthetic.simulate_realized_measures`
       as fallback (or primary source when ``use_synthetic=True``).

    Parameters
    ----------
    tickers:
        List of asset symbols to load.
    use_synthetic:
        When ``True``, skip the Massive API entirely and generate synthetic
        data for every ticker.  When ``False``, attempt the API first.
    synthetic_seed:
        Base random seed forwarded to the synthetic generator.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys are ticker symbols; values are DataFrames with columns
        ``[RV, BPV, RSpos, RSneg, RQ]`` on a business-day index.
    """
    from data.assets import ASSET_START, ASSET_END, get_asset_type
    from data.synthetic import simulate_realized_measures

    panels: Dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        asset_type = get_asset_type(ticker)
        start = ASSET_START.get(asset_type, '2015-01-02')
        df: Optional[pd.DataFrame] = None

        if not use_synthetic:
            df = load_from_massive(ticker, start, ASSET_END)

        if df is None:
            df = simulate_realized_measures(ticker, seed=synthetic_seed)

        panels[ticker] = df

    return panels
