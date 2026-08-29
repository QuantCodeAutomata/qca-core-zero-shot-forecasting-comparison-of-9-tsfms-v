import numpy as np
from typing import Tuple


def giacomini_rossi_test(
    loss_i: np.ndarray,
    loss_j: np.ndarray,
    h: int = 1
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Giacomini-Rossi (2010) fluctuation test for time-varying forecast performance.
    Computes rolling DM-type statistic with window m = floor(0.3 * T).
    Critical value for sup|S_t| at 5% level: 2.80 (from GR 2010, Table 1).
    Returns: (rolling_stat, t_axis, sup_stat, critical_value=2.80).
    Custom implementation -- Context7 found no library equivalent.
    Reference: Giacomini & Rossi (2010), Rev. Econ. Stud.
    """
    from src.evaluation.dm_test import newey_west_var
    valid = ~(np.isnan(loss_i) | np.isnan(loss_j))
    d = loss_i[valid] - loss_j[valid]
    T = len(d)
    m = max(10, int(0.3 * T))
    lag = max(0, h - 1)
    rolling_stat = np.full(T, np.nan)
    for t in range(m, T + 1):
        window = d[t - m:t]
        hac_var = newey_west_var(window, lag)
        se = np.sqrt(hac_var / m)
        rolling_stat[t - 1] = window.mean() / max(se, 1e-15)
    sup_stat = float(np.nanmax(np.abs(rolling_stat)))
    critical_value = 2.80  # 5% critical value from GR (2010) Table 1
    return rolling_stat, np.arange(T), sup_stat, critical_value
