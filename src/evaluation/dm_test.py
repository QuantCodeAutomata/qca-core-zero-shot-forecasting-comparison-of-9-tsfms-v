import numpy as np
from typing import Tuple


def newey_west_var(d: np.ndarray, lag: int) -> float:
    """
    Newey-West HAC variance estimator for mean(d).
    Bartlett kernel with lag truncation `lag`.
    Reference: Newey & West (1987).
    """
    T = len(d)
    d_demeaned = d - d.mean()
    gamma0 = np.dot(d_demeaned, d_demeaned) / T
    hac_var = gamma0
    for j in range(1, lag + 1):
        weight = 1.0 - j / (lag + 1)  # Bartlett weight
        gamma_j = np.dot(d_demeaned[j:], d_demeaned[:-j]) / T
        hac_var += 2 * weight * gamma_j
    return max(hac_var, 1e-15)


def diebold_mariano_test(
    loss_i: np.ndarray,
    loss_j: np.ndarray,
    h: int = 1
) -> Tuple[float, float, int]:
    """
    Diebold-Mariano test for equal predictive accuracy.
    H0: E[d_t] = 0 where d_t = L_i,t - L_j,t.
    HAC lag = h - 1 (Bartlett, for overlap adjustment).
    Returns: (dm_statistic, p_value, winner)
      winner: -1 if i wins, +1 if j wins, 0 if no rejection.
    Reference: Diebold & Mariano (1995).
    """
    from scipy import stats
    valid = ~(np.isnan(loss_i) | np.isnan(loss_j))
    d = loss_i[valid] - loss_j[valid]
    T = len(d)
    if T < 5:
        return np.nan, np.nan, 0
    lag = max(0, h - 1)
    hac_var = newey_west_var(d, lag)
    dm_stat = d.mean() / np.sqrt(hac_var / T)
    # Two-sided t-test with T-1 degrees of freedom
    p_val = 2 * (1 - stats.t.cdf(abs(dm_stat), df=T - 1))
    if p_val < 0.05:
        winner = -1 if dm_stat < 0 else 1  # -1: i significantly better
    else:
        winner = 0
    return float(dm_stat), float(p_val), winner


def compute_dm_win_rates(
    losses: dict,  # {model_name: np.ndarray of pointwise losses}
    h: int = 1
) -> dict:
    """
    Compute pairwise DM win rates for all model pairs.
    Returns dict: {model: fraction of opponents significantly beaten}.
    """
    models = list(losses.keys())
    n = len(models)
    wins = {m: 0 for m in models}
    total = {m: 0 for m in models}
    for i, mi in enumerate(models):
        for j, mj in enumerate(models):
            if i == j:
                continue
            _, pval, winner = diebold_mariano_test(losses[mi], losses[mj], h=h)
            total[mi] += 1
            if winner == -1:  # mi beats mj
                wins[mi] += 1
    return {m: wins[m] / max(total[m], 1) for m in models}
