"""
Experiment 1: Core zero-shot forecasting comparison of 9 TSFMs vs 8 econometric models.

Reproduces the paper's main experiment comparing zero-shot pretrained TSFMs
with classical econometric benchmarks for daily realized-volatility forecasting
across 50 assets and horizons h in {1, 5, 22}.

Key outputs:
- Per-asset, per-model, per-horizon mean MSE and QLIKE
- Equal-weighted average QLIKE ratio relative to Log-HAR
- Summary tables mirroring paper's Tables 5-6
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.assets import (
    EQUITIES, FX_PAIRS, FUTURES, ALL_ASSETS, get_asset_type, ASSET_START
)
from data.synthetic import load_all_synthetic, compute_support_bounds
from data.loader import load_panel
from src.evaluation.pipeline import (
    run_rolling_forecasts, aggregate_results, ALL_MODELS, ECONOMETRIC_MODELS, TSFM_MODELS
)


HORIZONS = [1, 5, 22]
WINDOW = 1000
RESULTS_DIR = Path(__file__).parent.parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


def run_experiment_1(
    assets: Optional[List[str]] = None,
    horizons: List[int] = HORIZONS,
    window: int = WINDOW,
    use_synthetic: bool = True,
    verbose: bool = True,
    save_forecasts: bool = True,
    step: int = 1,
    bic_cache_steps: int = 1,
    n_obs: Optional[int] = None,
) -> Tuple[Dict, pd.DataFrame]:
    """
    Run the core forecasting comparison experiment.

    Parameters
    ----------
    assets : list of tickers, default all 50
    horizons : list of forecast horizons
    window : rolling estimation window size
    use_synthetic : use synthetic data (True) or Massive API (False)
    verbose : print progress
    save_forecasts : save per-date forecasts to parquet

    Returns
    -------
    asset_summaries : dict keyed by (ticker, horizon) -> summary DataFrame
    aggregate_table : cross-asset aggregate QLIKE ratio table
    """
    if assets is None:
        assets = ALL_ASSETS

    if verbose:
        print(f"Exp 1: Loading data for {len(assets)} assets...")

    # Load realized-measure panels
    panels = load_panel(assets, use_synthetic=use_synthetic)
    bounds = compute_support_bounds(panels)

    if verbose:
        print(f"  Data loaded. Computing support bounds...")

    # Optional truncation for fast CI/test runs
    if n_obs is not None:
        panels = {t: df.iloc[:n_obs] for t, df in panels.items()}
        bounds = compute_support_bounds(panels)

    asset_summaries: Dict = {}
    all_forecast_records = []

    for ticker in assets:
        df = panels[ticker]
        lb, ub = bounds[ticker]
        asset_type = get_asset_type(ticker)
        if verbose:
            print(f"\n  Processing {ticker} ({asset_type}, {len(df)} days)...")

        for h in horizons:
            if verbose:
                print(f"    Horizon h={h}...")
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    fc_df = run_rolling_forecasts(
                        df=df,
                        ticker=ticker,
                        horizon=h,
                        window=window,
                        lb=lb,
                        ub=ub,
                        verbose=False,
                        step=step,
                        bic_cache_steps=bic_cache_steps,
                    )
                if fc_df.empty:
                    if verbose:
                        print(f"    No forecasts generated for {ticker} h={h}")
                    continue

                fc_df['ticker'] = ticker
                fc_df['horizon'] = h
                all_forecast_records.append(fc_df)

                summary = aggregate_results(fc_df)
                asset_summaries[(ticker, h)] = summary

                if verbose:
                    n_dates = fc_df['target_date'].nunique()
                    loghar_qlike = summary.loc['Log-HAR', 'mean_QLIKE'] if 'Log-HAR' in summary.index else np.nan
                    ttm_ratio = summary.loc['TTM', 'QLIKE_ratio'] if 'TTM' in summary.index else np.nan
                    print(f"    {n_dates} eval dates | Log-HAR QLIKE={loghar_qlike:.4f} | TTM ratio={ttm_ratio:.3f}")

            except Exception as e:
                if verbose:
                    print(f"    ERROR {ticker} h={h}: {e}")
                import traceback
                traceback.print_exc()
                continue

    if not asset_summaries:
        print("WARNING: No results generated. Check data and model setup.")
        return {}, pd.DataFrame()

    # Save all forecasts
    if save_forecasts and all_forecast_records:
        all_fc = pd.concat(all_forecast_records, ignore_index=True)
        fc_path = RESULTS_DIR / 'exp1_forecasts.parquet'
        all_fc.to_parquet(fc_path)
        if verbose:
            print(f"\n  Forecasts saved to {fc_path}")

    # Build aggregate table: equal-weighted average QLIKE ratios across assets
    aggregate_table = build_aggregate_table(asset_summaries, horizons, ALL_MODELS)

    return asset_summaries, aggregate_table


def build_aggregate_table(
    asset_summaries: Dict,
    horizons: List[int],
    models: List[str]
) -> pd.DataFrame:
    """
    Build Table 6-style aggregate QLIKE ratio table.
    Equal-weighted average of per-asset QLIKE ratios relative to Log-HAR.
    """
    records = []
    for model in models:
        row = {'Model': model}
        for h in horizons:
            ratios = []
            mses = []
            for key, summary in asset_summaries.items():
                _, key_h = key
                if key_h != h:
                    continue
                if model in summary.index and 'QLIKE_ratio' in summary.columns:
                    ratio = summary.loc[model, 'QLIKE_ratio']
                    if not np.isnan(ratio):
                        ratios.append(ratio)
                if model in summary.index and 'mean_MSE' in summary.columns:
                    mse = summary.loc[model, 'mean_MSE']
                    if not np.isnan(mse):
                        mses.append(mse)
            row[f'QLIKE_ratio_h{h}'] = float(np.mean(ratios)) if ratios else np.nan
            row[f'QLIKE_ratio_h{h}_median'] = float(np.median(ratios)) if ratios else np.nan
            row[f'mean_MSE_h{h}'] = float(np.mean(mses)) if mses else np.nan
            row[f'n_assets_h{h}'] = len(ratios)
        records.append(row)
    return pd.DataFrame(records).set_index('Model')


def print_aggregate_table(table: pd.DataFrame) -> None:
    """Print formatted QLIKE ratio table."""
    print("\n" + "=" * 80)
    print("TABLE 6-STYLE: Average QLIKE Ratio Relative to Log-HAR")
    print("(Equal-weighted across assets; ratio < 1 = outperforms Log-HAR)")
    print("=" * 80)
    cols = [f'QLIKE_ratio_h{h}' for h in HORIZONS]
    display_cols = [c for c in cols if c in table.columns]
    print(table[display_cols].round(4).to_string())
    print("=" * 80)

    # Identify TSFMs below 1 at all horizons (only for horizons actually in the table)
    present_horizons = [h for h in HORIZONS if f'QLIKE_ratio_h{h}' in table.columns]
    below_one_all = []
    for model in table.index:
        if model in TSFM_MODELS:
            vals = [table.loc[model, f'QLIKE_ratio_h{h}'] for h in present_horizons]
            if all(v < 1.0 and not np.isnan(v) for v in vals):
                below_one_all.append(model)
    if below_one_all:
        print(f"\nTSFMs with avg QLIKE ratio < 1 at ALL horizons: {below_one_all}")
    else:
        print("\nNo TSFM has avg QLIKE ratio < 1 at ALL horizons (TTM should be closest)")


def plot_qlike_ratios(
    table: pd.DataFrame,
    horizons: List[int] = HORIZONS,
    save_path: Optional[Path] = None
) -> None:
    """Plot QLIKE ratios by model and horizon."""
    fig, axes = plt.subplots(1, len(horizons), figsize=(5 * len(horizons), 6), sharey=False)
    if len(horizons) == 1:
        axes = [axes]

    colors = {
        **{m: '#2196F3' for m in ECONOMETRIC_MODELS},
        **{m: '#F44336' for m in TSFM_MODELS},
        'Log-HAR': '#4CAF50',
        'TTM': '#FF9800'
    }

    for ax, h in zip(axes, horizons):
        col = f'QLIKE_ratio_h{h}'
        if col not in table.columns:
            continue
        vals = table[col].dropna().sort_values()
        bar_colors = [colors.get(m, '#999999') for m in vals.index]
        bars = ax.barh(range(len(vals)), vals.values, color=bar_colors, alpha=0.8, edgecolor='black', linewidth=0.5)
        ax.axvline(x=1.0, color='black', linestyle='--', linewidth=1.5, label='Log-HAR baseline')
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(vals.index, fontsize=8)
        ax.set_xlabel('QLIKE Ratio vs Log-HAR', fontsize=10)
        ax.set_title(f'h = {h}', fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2196F3', label='Econometric'),
        Patch(facecolor='#F44336', label='TSFM'),
        Patch(facecolor='#4CAF50', label='Log-HAR'),
        Patch(facecolor='#FF9800', label='TTM'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('QLIKE Ratios Relative to Log-HAR (Equal-Weighted Avg across Assets)', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def save_results(table: pd.DataFrame, asset_summaries: Dict) -> None:
    """Save experiment 1 results."""
    # Save aggregate table
    table.to_csv(RESULTS_DIR / 'exp1_aggregate_qlike_ratios.csv')

    # Save per-asset summaries
    all_asset_summaries = []
    for (ticker, h), summary in asset_summaries.items():
        s = summary.copy()
        s['ticker'] = ticker
        s['horizon'] = h
        s.index.name = 'model'
        all_asset_summaries.append(s.reset_index())
    if all_asset_summaries:
        pd.concat(all_asset_summaries).to_csv(RESULTS_DIR / 'exp1_per_asset_summaries.csv', index=False)

    # Plot
    plot_qlike_ratios(table, save_path=RESULTS_DIR / 'exp1_qlike_ratios.png')

    print(f"\nExp 1 results saved to {RESULTS_DIR}/")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', nargs='+', default=None,
                        help='Asset tickers to use (default: all 50)')
    parser.add_argument('--quick', action='store_true',
                        help='Run on small subset for quick testing')
    parser.add_argument('--synthetic', action='store_true', default=True,
                        help='Use synthetic data')
    args = parser.parse_args()

    if args.quick:
        # Quick test: 5 equities + 1 FX, h=1 only
        assets = EQUITIES[:5] + FX_PAIRS[:1]
        horizons = [1]
    elif args.assets:
        assets = args.assets
        horizons = HORIZONS
    else:
        assets = ALL_ASSETS
        horizons = HORIZONS

    print(f"\nRunning Experiment 1: {len(assets)} assets, horizons={horizons}")
    print("=" * 60)

    summaries, agg_table = run_experiment_1(
        assets=assets,
        horizons=horizons,
        use_synthetic=args.synthetic,
        verbose=True
    )

    print_aggregate_table(agg_table)
    save_results(agg_table, summaries)
    print("\nExperiment 1 complete.")
