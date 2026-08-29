import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from src.evaluation.metrics import (
    compute_mse, compute_qlike, compute_qlike_pointwise,
    winsorize_array, compute_qlike_ratio
)


ECONOMETRIC_MODELS = ['HAR', 'HAR-J', 'HAR-RS', 'HARQ', 'Log-HAR', 'ARFIMA', 'ARMA', 'MEM']
TSFM_MODELS = ['Chronos-Bolt-S', 'Chronos-Bolt-B', 'Moirai-2.0-S', 'Moirai-MoE-S',
               'Lag-Llama', 'TimesFM-2.5', 'Toto', 'Sundial', 'TTM']
ALL_MODELS = ECONOMETRIC_MODELS + TSFM_MODELS


def run_rolling_forecasts(
    df: pd.DataFrame,
    ticker: str,
    horizon: int,
    window: int = 1000,
    lb: float = 0.0,
    ub: float = np.inf,
    verbose: bool = False,
    step: int = 1,
    bic_cache_steps: int = 1,
) -> pd.DataFrame:
    """
    Run rolling estimation window for all 17 models.

    Parameters
    ----------
    df:
        Panel with columns RV, BPV, RSpos, RSneg, RQ indexed by date.
    ticker:
        Asset identifier (used in log messages only).
    horizon:
        Forecast horizon h ∈ {1, 5, 22}.
    window:
        Rolling estimation window in trading days (default 1 000).
    lb, ub:
        Full-sample support bounds for winsorisation.
    verbose:
        Print progress every 100 origins.
    step:
        Stride between consecutive forecast origins.  ``step=1`` (default)
        evaluates every origin; ``step=5`` evaluates every 5th origin,
        cutting run-time proportionally.  Tests typically use step=5.
    bic_cache_steps:
        How often to re-run BIC order selection in ARMA/ARFIMA.
        ``1`` = every origin (paper default); larger values amortise the
        BIC grid search across multiple rolling steps.

    Returns DataFrame with columns: origin_date, target_date, model,
    sigma_hat, rv_hat, sigma_realized, rv_realized, mse_contrib,
    qlike_contrib, clipped.
    """
    from src.models.har import HARModel
    from src.models.har_j import HARJModel
    from src.models.har_rs import HARRSModel
    from src.models.harq import HARQModel
    from src.models.log_har import LogHARModel
    from src.models.arfima_model import ARFIMAVolModel
    from src.models.arma_model import ARMAVolModel
    from src.models.mem_model import MEMModel
    from src.models.tsfm_stubs import (
        ChronosBoltSmall, ChronosBoltBase, Moirai20Small, MoiraiMoESmall,
        LagLlama, TimesFM25, Toto, Sundial, TTM
    )

    # Extract arrays
    rv = df['RV'].values
    bpv = df['BPV'].values
    rspos = df['RSpos'].values
    rsneg = df['RSneg'].values
    rq = df['RQ'].values
    sigma = np.sqrt(np.maximum(rv, 0))
    dates = df.index
    T = len(df)
    h = horizon

    # Augmented HAR models require 22-day regressors: they start 22 days later
    AUGMENTED_MODELS = {'HAR-J', 'HAR-RS', 'HARQ'}

    results = []
    model_instances = {
        'HAR': HARModel(),
        'HAR-J': HARJModel(),
        'HAR-RS': HARRSModel(),
        'HARQ': HARQModel(),
        'Log-HAR': LogHARModel(),
        'ARFIMA': ARFIMAVolModel(bic_cache_steps=bic_cache_steps),
        'ARMA': ARMAVolModel(bic_cache_steps=bic_cache_steps),
        'MEM': MEMModel(),
        'Chronos-Bolt-S': ChronosBoltSmall(),
        'Chronos-Bolt-B': ChronosBoltBase(),
        'Moirai-2.0-S': Moirai20Small(),
        'Moirai-MoE-S': MoiraiMoESmall(),
        'Lag-Llama': LagLlama(),
        'TimesFM-2.5': TimesFM25(),
        'Toto': Toto(),
        'Sundial': Sundial(),
        'TTM': TTM()
    }

    for t in range(window, T - h, step):
        target_idx = t + h
        if target_idx >= T:
            break
        # In-sample window: [t-window, t)
        win_start = t - window
        win_slice = slice(win_start, t)

        sigma_win = sigma[win_slice]
        rv_win = rv[win_slice]
        bpv_win = bpv[win_slice]
        rspos_win = rspos[win_slice]
        rsneg_win = rsneg[win_slice]
        rq_win = rq[win_slice]

        sigma_realized = sigma[target_idx]
        rv_realized = rv[target_idx]

        if np.isnan(rv_realized) or rv_realized <= 0:
            continue

        for model_name in ALL_MODELS:
            # Augmented models start 22 days later
            if model_name in AUGMENTED_MODELS and t < window + 22:
                continue

            try:
                inst = model_instances[model_name]
                if model_name == 'HAR':
                    inst.fit(sigma_win)
                    sigma_fc = inst.forecast(sigma_win, h=h)
                elif model_name == 'HAR-J':
                    inst.fit(rv_win, bpv_win, h=h)
                    rv_fc = inst.forecast(rv_win, bpv_win, h=h)
                    sigma_fc = np.sqrt(max(rv_fc, 0))
                elif model_name == 'HAR-RS':
                    inst.fit(rv_win, rspos_win, rsneg_win, h=h)
                    rv_fc = inst.forecast(rv_win, rspos_win, rsneg_win, h=h)
                    sigma_fc = np.sqrt(max(rv_fc, 0))
                elif model_name == 'HARQ':
                    inst.fit(rv_win, rq_win, h=h)
                    rv_fc = inst.forecast(rv_win, rq_win, h=h)
                    sigma_fc = np.sqrt(max(rv_fc, 0))
                elif model_name == 'Log-HAR':
                    inst.fit(sigma_win)
                    sigma_fc = inst.forecast(sigma_win, h=h)
                elif model_name == 'ARFIMA':
                    inst.fit(sigma_win)
                    sigma_fc = inst.forecast(sigma_win, h=h)
                elif model_name == 'ARMA':
                    inst.fit(sigma_win)
                    sigma_fc = inst.forecast(sigma_win, h=h)
                elif model_name == 'MEM':
                    inst.fit(sigma_win)
                    sigma_fc = inst.forecast(sigma_win, h=h)
                else:
                    # TSFM models
                    sigma_fc = inst.forecast(sigma_win, h=h)
            except Exception as e:
                if verbose:
                    print(f'  Error {model_name} t={t}: {e}')
                continue

            # Support-based winsorization
            sigma_clipped = float(np.clip(sigma_fc, lb, ub))
            clipped = abs(sigma_clipped - sigma_fc) > 1e-12
            rv_hat = sigma_clipped**2

            mse_c = (sigma_clipped - sigma_realized)**2
            qlike_c = compute_qlike_pointwise(
                np.array([rv_hat]), np.array([rv_realized])
            )[0]

            results.append({
                'origin_date': dates[t],
                'target_date': dates[target_idx],
                'model': model_name,
                'sigma_hat': sigma_clipped,
                'rv_hat': rv_hat,
                'sigma_realized': sigma_realized,
                'rv_realized': rv_realized,
                'mse_contrib': mse_c,
                'qlike_contrib': qlike_c,
                'clipped': clipped
            })

        if verbose and t % 100 == 0:
            print(f'  {ticker} h={h}: origin {dates[t].date()} ({t-window+1}/{T-window-h+1})')

    return pd.DataFrame(results)


def aggregate_results(
    forecast_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Aggregate per-date forecast results to per-model summary statistics.
    Returns summary with mean MSE, mean QLIKE, QLIKE ratio to Log-HAR.
    """
    if forecast_df.empty:
        return pd.DataFrame()
    # Align to common dates per model pair
    pivot_qlike = forecast_df.pivot_table(
        index='target_date', columns='model', values='qlike_contrib', aggfunc='mean'
    )
    pivot_mse = forecast_df.pivot_table(
        index='target_date', columns='model', values='mse_contrib', aggfunc='mean'
    )
    mean_qlike = pivot_qlike.mean()
    mean_mse = pivot_mse.mean()
    benchmark = mean_qlike.get('Log-HAR', np.nan)
    qlike_ratio = mean_qlike / benchmark if not np.isnan(benchmark) else mean_qlike * np.nan
    summary = pd.DataFrame({'mean_MSE': mean_mse, 'mean_QLIKE': mean_qlike, 'QLIKE_ratio': qlike_ratio})
    return summary
