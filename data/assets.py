"""Asset universe definitions for the realized-volatility forecasting study.

Covers 40 US equities, 5 FX pairs, and 5 commodity/index futures (50 assets total).
Start dates differ by asset class to reflect data availability.
"""

EQUITIES = [
    'AAPL', 'ADBE', 'AMD', 'AMGN', 'AMZN', 'AXP', 'BA', 'CAT', 'CRM', 'CSCO',
    'CVX', 'DIS', 'GE', 'GOOGL', 'GS', 'HD', 'HON', 'IBM', 'JNJ', 'JPM',
    'KO', 'MCD', 'META', 'MMM', 'MRK', 'MSFT', 'NFLX', 'NKE', 'NVDA', 'ORCL',
    'PG', 'PM', 'SHW', 'TRV', 'TSLA', 'UNH', 'V', 'VZ', 'WMT', 'XOM',
]

FX_PAIRS = ['AUDUSD', 'EURUSD', 'GBPUSD', 'USDCAD', 'USDJPY']

FUTURES = ['Corn', 'CrudeOil', 'EminiSP500', 'Gold', 'NaturalGas']

ALL_ASSETS = EQUITIES + FX_PAIRS + FUTURES

# Earliest available date for each asset class
ASSET_START = {
    'equity': '2015-01-02',
    'fx': '2009-09-25',
    'futures': '2009-09-28',
}

ASSET_END = '2026-01-30'


def get_asset_type(ticker: str) -> str:
    """Return the asset class string for *ticker*: 'equity', 'fx', or 'futures'."""
    if ticker in EQUITIES:
        return 'equity'
    if ticker in FX_PAIRS:
        return 'fx'
    return 'futures'
