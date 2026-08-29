"""
Experiment 5: Forecast combination robustness using equal-weight and recursive Bates-Granger.

Four combined models per asset and horizon h in {1, 5, 22}:
1. TTM + Log-HAR equal-weight
2. TTM + Log-HAR Bates-Granger (recursive variance-minimizing)
3. TTM + Log-HAR + ARMA equal-weight
4. TTM + Log-HAR + ARMA Bates-Granger

Key outputs: QLIKE ratios, MCS inclusion rates for combined models.
"""

import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.assets import EQUITIES, FX_PAIRS, FUTURES, ALL_ASSETS, get_asset_type
from data.synthetic import compute_support_bounds
from data.loader import load_panel
from src.evaluation.pipeline import (
    run_rolling_forecasts, ALL_MODELS, ECONOMETRIC_MODELS, TSFM_MODELS
)
from src.evaluation.metrics import compute_qlike_pointwise
from src.evaluation.mcs import ModelConfidenceSet


HORIZONS = [1, 5, 22]
BG_WARMUP = 60   # minimum prior observations for Bates-Granger covariance estimation
RESULTS_DIR = Path(__file__).parent.parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

COMBINATION_MODELS = [
    'TTM+LogHAR_EW',
    'TTM+LogHAR_BG',
    'TTM+LogHAR+ARMA_EW',
    'TTM+LogHAR+ARMA_BG'
]


def bates_granger_weights(
    errors: np.ndarray,
    warmup: int = BG_WARMUP
) -> np.ndarray:
    """
    Compute minimum-variance Bates-Granger combination weights.
    Uses expanding covariance of forecast errors.

    Parameters
    ----------
    errors : (T, K) array of forecast errors (sigma_realized - sigma_hat_k)
    warmup : minimum prior observations before estimating weights

    Returns
    -------
    weights : (T, K) array of weights for each date t
    """
    T, K = errors.shape
    weights = np.full((T, K), 1.0 / K)  # equal-weight default

    for t in range(warmup, T):
        past_errors = errors[:t]
        valid_rows = ~np.any(np.isnan(past_errors), axis=1)
        if valid_rows.sum() < warmup:
            continue
        E = past_errors[valid_rows]
        try:
            cov_mat = np.cov(E.T)
            if K == 1:
                cov_mat = np.array([[cov_mat]])
            ones = np.ones(K)
            cov_inv = np.linalg.pinv(cov_mat + 1e-10 * np.eye(K))
            raw_w = cov_inv @ ones
            raw_w = raw_w / (ones @ raw_w)
            # Project negative weights to 0 and renormalize
            raw_w = np.maximum(raw_w, 0)
            total = raw_w.sum()
            if total > 0:
                weights[t] = raw_w / total
            else:
                weights[t] = np.ones(K) / K
        except np.linalg.LinAlgError:
            pass

    return weights


def build_combinations(
    fc_df: pd.DataFrame,
    bounds: Dict,
    horizons: List[int] = HORIZONS,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Build all four combined forecast models from component forecasts.

    Parameters
    ----------
    fc_df : forecast DataFrame with sigma_hat, qlike_contrib by model/ticker/horizon/target_date
    bounds : support bounds by ticker
    horizons : forecast horizons

    Returns
    -------
    combination_df : DataFrame with qlike_contrib for combination models
    """
    component_models = ['TTM', 'Log-HAR', 'ARMA']
    records = []

    tickers = fc_df['ticker'].unique() if 'ticker' in fc_df.columns else ['all']
    for ticker in tickers:
        lb, ub = bounds.get(ticker, (0.0, np.inf))
        ticker_df = fc_df[fc_df['ticker'] == ticker] if 'ticker' in fc_df.columns else fc_df

        for h in horizons:
            hdf = ticker_df[ticker_df['horizon'] == h] if 'horizon' in ticker_df.columns else ticker_df

            # Pivot to get sigma_hat by model and date
            pivot_sigma = hdf.pivot_table(
                index='target_date', columns='model', values='sigma_hat', aggfunc='mean'
            )
            pivot_realized = hdf.drop_duplicates('target_date').set_index('target_date')[['sigma_realized', 'rv_realized']]

            available = [m for m in component_models if m in pivot_sigma.columns]
            if len(available) < 2:
                continue

            common_dates = pivot_sigma.index.intersection(pivot_realized.index)
            if len(common_dates) < 30:
                continue

            sigma_hat = pivot_sigma.reindex(common_dates)
            realized = pivot_realized.reindex(common_dates)
            sigma_real = realized['sigma_realized'].values
            rv_real = realized['rv_realized'].values

            # Build error matrix for Bates-Granger
            errors_2 = np.column_stack([
                sigma_real - sigma_hat.get('TTM', pd.Series(np.nan, index=common_dates)).values,
                sigma_real - sigma_hat.get('Log-HAR', pd.Series(np.nan, index=common_dates)).values
            ])
            if 'ARMA' in sigma_hat.columns:
                errors_3 = np.column_stack([
                    errors_2,
                    sigma_real - sigma_hat.get('ARMA', pd.Series(np.nan, index=common_dates)).values
                ])
            else:
                errors_3 = errors_2

            # BG weights
            bg_weights_2 = bates_granger_weights(errors_2, warmup=BG_WARMUP)
            bg_weights_3 = bates_granger_weights(errors_3, warmup=BG_WARMUP) if errors_3.shape[1] > 2 else bg_weights_2

            ttm = sigma_hat.get('TTM', pd.Series(np.nan, index=common_dates)).values
            loghar = sigma_hat.get('Log-HAR', pd.Series(np.nan, index=common_dates)).values
            arma = sigma_hat.get('ARMA', pd.Series(np.nan, index=common_dates)).values if 'ARMA' in sigma_hat.columns else loghar

            for i, date in enumerate(common_dates):
                if np.isnan(rv_real[i]) or rv_real[i] <= 0:
                    continue
                if np.isnan(ttm[i]) or np.isnan(loghar[i]):
                    continue

                combo_map = {
                    'TTM+LogHAR_EW': 0.5 * ttm[i] + 0.5 * loghar[i],
                    'TTM+LogHAR_BG': bg_weights_2[i, 0] * ttm[i] + bg_weights_2[i, 1] * loghar[i],
                    'TTM+LogHAR+ARMA_EW': (ttm[i] + loghar[i] + arma[i]) / 3.0,
                    'TTM+LogHAR+ARMA_BG': (
                        bg_weights_3[i, 0] * ttm[i] +
                        bg_weights_3[i, 1] * loghar[i] +
                        bg_weights_3[i, 2] * (arma[i] if errors_3.shape[1] > 2 else loghar[i])
                    )
                }
                for comb_name, comb_fc in combo_map.items():
                    # Clip combined forecast to support
                    comb_fc_clipped = float(np.clip(comb_fc, lb, ub))
                    rv_hat = comb_fc_clipped**2
                    if rv_hat <= 0:
                        continue
                    r = rv_real[i] / rv_hat
                    qlike_c = r - np.log(r) - 1.0
                    mse_c = (comb_fc_clipped - sigma_real[i])**2
                    records.append({
                        'ticker': ticker,
                        'horizon': h,
                        'model': comb_name,
                        'target_date': date,
                        'sigma_hat': comb_fc_clipped,
                        'rv_hat': rv_hat,
                        'sigma_realized': sigma_real[i],
                        'rv_realized': rv_real[i],
                        'qlike_contrib': qlike_c,
                        'mse_contrib': mse_c
                    })

    return pd.DataFrame(records)


def compute_combination_aggregate(
    combo_df: pd.DataFrame,
    fc_df: pd.DataFrame,
    horizons: List[int] = HORIZONS
) -> pd.DataFrame:
    """
    Compute QLIKE ratios for combination models vs Log-HAR.
    Equal-weighted across assets.
    """
    # Merge combination results with original for Log-HAR baseline
    all_df = pd.concat([
        fc_df[fc_df['model'].isin(['Log-HAR', 'TTM', 'ARMA'])][
            ['ticker', 'horizon', 'model', 'target_date', 'sigma_hat', 'rv_hat',
             'sigma_realized', 'rv_realized', 'qlike_contrib', 'mse_contrib']
        ],
        combo_df
    ], ignore_index=True)

    all_models = ['Log-HAR', 'TTM', 'ARMA'] + COMBINATION_MODELS
    records = []
    for model in all_models:
        row = {'Model': model}
        for h in horizons:
            sub = all_df[(all_df['model'] == model) & (all_df['horizon'] == h)]
            loghar_sub = all_df[(all_df['model'] == 'Log-HAR') & (all_df['horizon'] == h)]
            tickers = sub['ticker'].unique() if 'ticker' in sub.columns else []
            ratios = []
            for ticker in tickers:
                model_q = sub[sub['ticker'] == ticker]['qlike_contrib'].mean()
                lh_q = loghar_sub[loghar_sub['ticker'] == ticker]['qlike_contrib'].mean()
                if not (np.isnan(model_q) or np.isnan(lh_q) or lh_q == 0):
                    ratios.append(model_q / lh_q)
            row[f'QLIKE_ratio_h{h}'] = float(np.mean(ratios)) if ratios else np.nan
        records.append(row)
    return pd.DataFrame(records).set_index('Model')


def run_experiment_5(
    assets: Optional[List[str]] = None,
    horizons: List[int] = HORIZONS,
    fc_df: Optional[pd.DataFrame] = None,
    use_synthetic: bool = True,
    verbose: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run forecast combination experiment.

    Returns
    -------
    combo_df : per-date combination forecasts
    aggregate_table : QLIKE ratio table for combination models
    """
    if assets is None:
        assets = ALL_ASSETS

    # Load forecasts
    if fc_df is None:
        fc_path = RESULTS_DIR / 'exp1_forecasts.parquet'
        if fc_path.exists():
            fc_df = pd.read_parquet(fc_path)
            if verbose:
                print("  Loaded forecasts from Experiment 1.")
        else:
            if verbose:
                print("  Generating forecasts...")
            panels = load_panel(assets, use_synthetic=use_synthetic)
            bounds = compute_support_bounds(panels)
            all_records = []
            for ticker in assets:
                df = panels[ticker]
                lb, ub = bounds[ticker]
                for h in horizons:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            fc = run_rolling_forecasts(df, ticker, h, lb=lb, ub=ub, verbose=False)
                        if not fc.empty:
                            fc['ticker'] = ticker
                            fc['horizon'] = h
                            all_records.append(fc)
                    except Exception:
                        continue
            fc_df = pd.concat(all_records, ignore_index=True) if all_records else pd.DataFrame()

    if fc_df is None or fc_df.empty:
        print("ERROR: No forecast data for experiment 5.")
        return pd.DataFrame(), pd.DataFrame()

    # Filter to relevant assets
    if 'ticker' in fc_df.columns:
        fc_df = fc_df[fc_df['ticker'].isin(assets)]

    panels = load_panel(
        fc_df['ticker'].unique().tolist() if 'ticker' in fc_df.columns else assets,
        use_synthetic=use_synthetic
    )
    bounds = compute_support_bounds(panels)

    if verbose:
        print("  Building combination forecasts...")

    combo_df = build_combinations(fc_df, bounds, horizons=horizons, verbose=verbose)

    if combo_df.empty:
        print("WARNING: No combination forecasts generated.")
        return pd.DataFrame(), pd.DataFrame()

    aggregate_table = compute_combination_aggregate(combo_df, fc_df, horizons=horizons)

    if verbose:
        print("\n  Combination Model QLIKE Ratios vs Log-HAR:")
        cols = [f'QLIKE_ratio_h{h}' for h in horizons]
        avail_cols = [c for c in cols if c in aggregate_table.columns]
        print(aggregate_table[avail_cols].round(4).to_string())

    return combo_df, aggregate_table


def save_results(combo_df: pd.DataFrame, aggregate_table: pd.DataFrame) -> None:
    """Save experiment 5 results."""
    if not combo_df.empty:
        per_asset = combo_df.groupby(['ticker', 'horizon', 'model'])['qlike_contrib'].mean().reset_index()
        per_asset.to_csv(RESULTS_DIR / 'exp5_combination_per_asset_qlike.csv', index=False)
    if not aggregate_table.empty:
        aggregate_table.to_csv(RESULTS_DIR / 'exp5_combination_aggregate.csv')

    # Plot
    if not aggregate_table.empty:
        fig, axes = plt.subplots(1, len(HORIZONS), figsize=(15, 6))
        for ax, h in zip(axes, HORIZONS):
            col = f'QLIKE_ratio_h{h}'
            if col not in aggregate_table.columns:
                continue
            vals = aggregate_table[col].dropna()
            colors = ['#4CAF50' if '+' in m else ('#2196F3' if m == 'Log-HAR' else '#FF9800')
                      for m in vals.index]
            ax.barh(range(len(vals)), vals.values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
            ax.axvline(1.0, color='black', linestyle='--', linewidth=1.5)
            ax.set_yticks(range(len(vals)))
            ax.set_yticklabels(vals.index, fontsize=9)
            ax.set_xlabel('QLIKE Ratio vs Log-HAR')
            ax.set_title(f'h = {h}', fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
        plt.suptitle('Forecast Combinations: QLIKE Ratios vs Log-HAR', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'exp5_combination_qlike_ratios.png', dpi=150, bbox_inches='tight')
        plt.close()

    print(f"\nExp 5 results saved to {RESULTS_DIR}/")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--assets', nargs='+', default=None)
    args = parser.parse_args()

    if args.quick:
        assets = EQUITIES[:5]
        horizons = [1]
    else:
        assets = args.assets or ALL_ASSETS
        horizons = HORIZONS

    print(f"\nRunning Experiment 5: Forecast Combination ({len(assets)} assets)")
    print("=" * 60)

    combo_df, agg_table = run_experiment_5(
        assets=assets, horizons=horizons, verbose=True
    )
    if not agg_table.empty:
        save_results(combo_df, agg_table)
    print("\nExperiment 5 complete.")
