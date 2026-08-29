"""
Experiment 3: Calibration-versus-information robustness using recursive MZ recalibration.

Applies the same recursive affine MZ recalibration to ALL models and reevaluates
QLIKE, decomposing raw performance gains into calibration vs. information components.

Key outputs:
- Post-MZ-corrected QLIKE ratios vs pre-recalibration ratios
- Table 11-style comparison of raw vs recalibrated performance
- Evidence for/against TTM retaining informational advantage at monthly horizon
"""

import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.assets import EQUITIES, FX_PAIRS, FUTURES, ALL_ASSETS, get_asset_type
from data.synthetic import compute_support_bounds
from data.loader import load_panel
from src.evaluation.pipeline import (
    run_rolling_forecasts, ALL_MODELS, ECONOMETRIC_MODELS, TSFM_MODELS
)
from src.evaluation.mz_test import recursive_mz_recalibrate
from src.evaluation.metrics import (
    compute_qlike_pointwise, winsorize_array, compute_qlike
)


HORIZONS = [1, 5, 22]
RESULTS_DIR = Path(__file__).parent.parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)
MZ_WARMUP = 30  # minimum prior observations for MZ regression


def apply_mz_recalibration_to_forecasts(
    fc_df: pd.DataFrame,
    bounds: Dict[str, Tuple[float, float]],
    min_warmup: int = MZ_WARMUP
) -> pd.DataFrame:
    """
    Apply recursive expanding-window MZ recalibration to all model forecasts.
    Strictly uses only prior target-date observations for each forecast.

    Parameters
    ----------
    fc_df : forecast DataFrame with columns: ticker, horizon, model, target_date,
            sigma_hat, rv_hat, sigma_realized, rv_realized
    bounds : dict of {ticker: (lb, ub)} support bounds
    min_warmup : minimum prior forecasts before applying MZ correction

    Returns
    -------
    DataFrame with recalibrated forecasts and QLIKE contributions.
    """
    recalib_records = []

    for (ticker, h, model), group in fc_df.groupby(['ticker', 'horizon', 'model']):
        group = group.sort_values('target_date').reset_index(drop=True)
        sigma_hat_arr = group['sigma_hat'].values
        sigma_arr = group['sigma_realized'].values
        rv_arr = group['rv_realized'].values
        dates = group['target_date'].values

        lb, ub = bounds.get(ticker, (0.0, np.inf))

        # Recursive MZ recalibration
        recalib_sigma = recursive_mz_recalibrate(sigma_hat_arr, sigma_arr, min_warmup=min_warmup)

        for t in range(len(group)):
            if np.isnan(recalib_sigma[t]):
                continue
            # Clip recalibrated forecast to support
            sigma_recalib_clipped = float(np.clip(recalib_sigma[t], lb, ub))
            rv_recalib = sigma_recalib_clipped**2
            rv_realized = rv_arr[t]
            if np.isnan(rv_realized) or rv_realized <= 0 or rv_recalib <= 0:
                continue

            # QLIKE on recalibrated forecast
            ratio = rv_realized / rv_recalib
            qlike_recalib = float(ratio - np.log(ratio) - 1.0)

            recalib_records.append({
                'ticker': ticker,
                'horizon': h,
                'model': model,
                'target_date': dates[t],
                'sigma_hat_raw': sigma_hat_arr[t],
                'sigma_hat_recalib': sigma_recalib_clipped,
                'rv_hat_recalib': rv_recalib,
                'sigma_realized': sigma_arr[t],
                'rv_realized': rv_realized,
                'qlike_recalib': qlike_recalib
            })

    return pd.DataFrame(recalib_records)


def compute_recalib_aggregate_table(
    recalib_df: pd.DataFrame,
    raw_summaries: Optional[Dict] = None,
    horizons: List[int] = HORIZONS
) -> pd.DataFrame:
    """
    Build Table 11-style aggregate of raw vs recalibrated QLIKE.
    Equal-weighted across assets, QLIKE ratio relative to Log-HAR.
    """
    records = []
    for model in ALL_MODELS:
        row = {'Model': model}
        for h in horizons:
            # Post-recalibration per-asset QLIKE
            sub = recalib_df[(recalib_df['model'] == model) & (recalib_df['horizon'] == h)]
            if sub.empty:
                row[f'QLIKE_recalib_h{h}'] = np.nan
                row[f'QLIKE_ratio_recalib_h{h}'] = np.nan
                continue
            per_asset = sub.groupby('ticker')['qlike_recalib'].mean()
            # Log-HAR recalib QLIKE per asset
            loghar_sub = recalib_df[
                (recalib_df['model'] == 'Log-HAR') & (recalib_df['horizon'] == h)
            ].groupby('ticker')['qlike_recalib'].mean()
            ratios = []
            for ticker in per_asset.index:
                if ticker in loghar_sub.index and loghar_sub[ticker] > 0:
                    ratios.append(per_asset[ticker] / loghar_sub[ticker])
            row[f'QLIKE_recalib_h{h}'] = float(per_asset.mean())
            row[f'QLIKE_ratio_recalib_h{h}'] = float(np.mean(ratios)) if ratios else np.nan
        records.append(row)
    return pd.DataFrame(records).set_index('Model')


def run_experiment_3(
    assets: Optional[List[str]] = None,
    horizons: List[int] = HORIZONS,
    fc_df: Optional[pd.DataFrame] = None,
    use_synthetic: bool = True,
    verbose: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run MZ recalibration experiment.

    Returns
    -------
    recalib_df : per-forecast recalibrated QLIKE DataFrame
    comparison_table : raw vs post-MZ QLIKE ratio table
    """
    if assets is None:
        assets = ALL_ASSETS

    # Load forecasts from exp_1 if available
    if fc_df is None:
        fc_path = RESULTS_DIR / 'exp1_forecasts.parquet'
        if fc_path.exists():
            fc_df = pd.read_parquet(fc_path)
            if verbose:
                print("  Loaded forecasts from Experiment 1.")

    if fc_df is None:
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
        panels_for_bounds = panels
    else:
        panels_for_bounds = load_panel(
            fc_df['ticker'].unique().tolist() if 'ticker' in fc_df.columns else assets,
            use_synthetic=use_synthetic
        )

    bounds = compute_support_bounds(panels_for_bounds)

    if fc_df is None or fc_df.empty:
        print("ERROR: No forecast data for experiment 3.")
        return pd.DataFrame(), pd.DataFrame()

    # Filter assets
    if 'ticker' in fc_df.columns:
        fc_df = fc_df[fc_df['ticker'].isin(assets)]

    if verbose:
        print(f"  Applying recursive MZ recalibration to {fc_df['model'].nunique()} models...")

    recalib_df = apply_mz_recalibration_to_forecasts(fc_df, bounds, min_warmup=MZ_WARMUP)

    if recalib_df.empty:
        print("WARNING: No recalibrated forecasts generated.")
        return pd.DataFrame(), pd.DataFrame()

    # Build comparison table
    comparison_table = compute_recalib_aggregate_table(recalib_df, horizons=horizons)

    # Also get raw table from exp_1 if available
    raw_path = RESULTS_DIR / 'exp1_aggregate_qlike_ratios.csv'
    raw_table = None
    if raw_path.exists():
        raw_table = pd.read_csv(raw_path, index_col=0)

    if verbose:
        print("\n  MZ Recalibration Results (Post-MZ QLIKE Ratio vs Log-HAR):")
        cols = [f'QLIKE_ratio_recalib_h{h}' for h in horizons]
        available_cols = [c for c in cols if c in comparison_table.columns]
        print(comparison_table[available_cols].round(4).to_string())

        if raw_table is not None:
            print("\n  Comparison: Raw vs Post-MZ QLIKE Ratios (h=1):")
            raw_col = 'QLIKE_ratio_h1' if 'QLIKE_ratio_h1' in raw_table.columns else None
            recalib_col = 'QLIKE_ratio_recalib_h1'
            if raw_col and recalib_col in comparison_table.columns:
                comp = pd.DataFrame({
                    'Raw': raw_table[raw_col],
                    'Post-MZ': comparison_table[recalib_col],
                }).round(4)
                comp['Change'] = (comp['Post-MZ'] - comp['Raw']).round(4)
                print(comp.to_string())

    return recalib_df, comparison_table


def plot_raw_vs_recalib(
    comparison_table: pd.DataFrame,
    raw_table: Optional[pd.DataFrame] = None,
    horizons: List[int] = HORIZONS,
    save_path: Optional[Path] = None
) -> None:
    """Plot raw vs post-MZ QLIKE ratios side by side."""
    fig, axes = plt.subplots(1, len(horizons), figsize=(5 * len(horizons), 6))
    if len(horizons) == 1:
        axes = [axes]

    colors_raw = '#2196F3'
    colors_recalib = '#FF9800'

    for ax, h in zip(axes, horizons):
        recalib_col = f'QLIKE_ratio_recalib_h{h}'
        if recalib_col not in comparison_table.columns:
            continue
        models = comparison_table.index.tolist()
        x = np.arange(len(models))
        recalib_vals = comparison_table[recalib_col].values

        if raw_table is not None:
            raw_col = f'QLIKE_ratio_h{h}'
            if raw_col in raw_table.columns:
                raw_vals = raw_table.reindex(models)[raw_col].values
                ax.barh(x - 0.2, raw_vals, height=0.35, color=colors_raw, alpha=0.7, label='Raw')
                ax.barh(x + 0.2, recalib_vals, height=0.35, color=colors_recalib, alpha=0.7, label='Post-MZ')
            else:
                ax.barh(x, recalib_vals, color=colors_recalib, alpha=0.7, label='Post-MZ')
        else:
            ax.barh(x, recalib_vals, color=colors_recalib, alpha=0.7, label='Post-MZ')

        ax.axvline(1.0, color='black', linestyle='--', linewidth=1.5)
        ax.set_yticks(x)
        ax.set_yticklabels(models, fontsize=8)
        ax.set_xlabel('QLIKE Ratio vs Log-HAR', fontsize=10)
        ax.set_title(f'h = {h}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(axis='x', alpha=0.3)

    fig.suptitle('Raw vs Post-MZ Recalibrated QLIKE Ratios', fontsize=13, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


def save_results(recalib_df: pd.DataFrame, comparison_table: pd.DataFrame) -> None:
    """Save experiment 3 results."""
    if not recalib_df.empty:
        per_asset = recalib_df.groupby(['ticker', 'horizon', 'model'])['qlike_recalib'].mean().reset_index()
        per_asset.to_csv(RESULTS_DIR / 'exp3_per_asset_recalib_qlike.csv', index=False)
    if not comparison_table.empty:
        comparison_table.to_csv(RESULTS_DIR / 'exp3_recalib_aggregate_table.csv')

    raw_path = RESULTS_DIR / 'exp1_aggregate_qlike_ratios.csv'
    raw_table = pd.read_csv(raw_path, index_col=0) if raw_path.exists() else None
    plot_raw_vs_recalib(comparison_table, raw_table,
                        save_path=RESULTS_DIR / 'exp3_raw_vs_recalib.png')
    print(f"\nExp 3 results saved to {RESULTS_DIR}/")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--assets', nargs='+', default=None)
    args = parser.parse_args()

    if args.quick:
        assets = EQUITIES[:5]
        horizons = [1]
    elif args.assets:
        assets = args.assets
        horizons = HORIZONS
    else:
        assets = ALL_ASSETS
        horizons = HORIZONS

    print(f"\nRunning Experiment 3: MZ Recalibration ({len(assets)} assets)")
    print("=" * 60)

    recalib_df, comparison_table = run_experiment_3(
        assets=assets,
        horizons=horizons,
        use_synthetic=True,
        verbose=True
    )
    if not comparison_table.empty:
        save_results(recalib_df, comparison_table)
    print("\nExperiment 3 complete.")
