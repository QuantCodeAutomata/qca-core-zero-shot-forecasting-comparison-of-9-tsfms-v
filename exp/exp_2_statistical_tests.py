"""
Experiment 2: Formal statistical inference for forecast comparison.

Implements:
- Diebold-Mariano pairwise tests (QLIKE, HAC lag=h-1)
- Model Confidence Set (MCS) at alpha=10%, T_max, block bootstrap B=10000, block=22
- Mincer-Zarnowitz affine efficiency tests (Wald, HAC lag=h-1)
- Giacomini-Rossi fluctuation tests (m=floor(0.3T), CV=2.80)

Requires out-of-sample forecasts from Experiment 1.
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
from data.synthetic import load_all_synthetic, compute_support_bounds
from data.loader import load_panel
from src.evaluation.pipeline import (
    run_rolling_forecasts, aggregate_results, ALL_MODELS, ECONOMETRIC_MODELS, TSFM_MODELS
)
from src.evaluation.dm_test import diebold_mariano_test, compute_dm_win_rates
from src.evaluation.mcs import ModelConfidenceSet
from src.evaluation.mz_test import mincer_zarnowitz_regression
from src.evaluation.gr_test import giacomini_rossi_test
from src.evaluation.metrics import compute_qlike_pointwise


HORIZONS = [1, 5, 22]
RESULTS_DIR = Path(__file__).parent.parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


def load_forecasts_from_exp1() -> Optional[pd.DataFrame]:
    """Load saved forecasts from Experiment 1 if available."""
    fc_path = RESULTS_DIR / 'exp1_forecasts.parquet'
    if fc_path.exists():
        return pd.read_parquet(fc_path)
    return None


def run_dm_analysis(
    fc_df: pd.DataFrame,
    h: int,
    ticker: str
) -> pd.DataFrame:
    """
    Run pairwise DM tests for all model pairs on a single asset-horizon.
    Returns DataFrame with columns: model_i, model_j, dm_stat, p_value, winner.
    """
    pivot = fc_df[fc_df['horizon'] == h].pivot_table(
        index='target_date', columns='model', values='qlike_contrib', aggfunc='mean'
    )
    models_avail = [m for m in ALL_MODELS if m in pivot.columns]
    records = []
    for i, mi in enumerate(models_avail):
        for j, mj in enumerate(models_avail):
            if i >= j:
                continue
            li = pivot[mi].values
            lj = pivot[mj].values
            valid = ~(np.isnan(li) | np.isnan(lj))
            if valid.sum() < 10:
                continue
            dm_stat, p_val, winner = diebold_mariano_test(li[valid], lj[valid], h=h)
            records.append({
                'ticker': ticker, 'horizon': h,
                'model_i': mi, 'model_j': mj,
                'dm_stat': dm_stat, 'p_value': p_val, 'winner': winner
            })
    return pd.DataFrame(records)


def run_mcs_analysis(
    fc_df: pd.DataFrame,
    h: int,
    ticker: str,
    B: int = 1000,  # reduced for speed; paper uses 10000
    block_size: int = 22,
    alpha: float = 0.10
) -> Dict[str, bool]:
    """
    Run MCS on all models for a single asset-horizon.
    Returns dict: {model: survived_in_MCS}.
    """
    pivot = fc_df[fc_df['horizon'] == h].pivot_table(
        index='target_date', columns='model', values='qlike_contrib', aggfunc='mean'
    )
    models_avail = [m for m in ALL_MODELS if m in pivot.columns]
    if len(models_avail) < 2:
        return {m: True for m in models_avail}

    loss_matrix = pivot[models_avail].dropna().values
    if loss_matrix.shape[0] < 30:
        return {m: True for m in models_avail}

    mcs = ModelConfidenceSet(alpha=alpha, B=B, block_size=block_size, seed=42)
    surviving = set(mcs.fit(loss_matrix, models_avail))
    return {m: (m in surviving) for m in models_avail}


def run_mz_analysis(
    fc_df: pd.DataFrame,
    h: int,
    ticker: str
) -> pd.DataFrame:
    """
    Run Mincer-Zarnowitz regression for each model on a single asset-horizon.
    Returns DataFrame with MZ diagnostics per model.
    """
    pivot_sigma = fc_df[fc_df['horizon'] == h].pivot_table(
        index='target_date', columns='model', values='sigma_hat', aggfunc='mean'
    )
    realized_sigma = fc_df[fc_df['horizon'] == h].drop_duplicates('target_date').set_index('target_date')['sigma_realized']

    records = []
    for model in ALL_MODELS:
        if model not in pivot_sigma.columns:
            continue
        sigma_hat = pivot_sigma[model].reindex(realized_sigma.index).values
        sigma = realized_sigma.values
        mz = mincer_zarnowitz_regression(sigma_hat, sigma, h=h)
        mz['model'] = model
        mz['ticker'] = ticker
        mz['horizon'] = h
        records.append(mz)
    return pd.DataFrame(records)


def run_gr_analysis(
    fc_df: pd.DataFrame,
    h: int,
    ticker: str,
    tsfm_model: str = 'TTM',
    benchmark: str = 'Log-HAR'
) -> Dict:
    """
    Run Giacomini-Rossi test comparing TSFM vs benchmark on single asset-horizon.
    """
    pivot = fc_df[fc_df['horizon'] == h].pivot_table(
        index='target_date', columns='model', values='qlike_contrib', aggfunc='mean'
    )
    if tsfm_model not in pivot.columns or benchmark not in pivot.columns:
        return {}
    li = pivot[tsfm_model].values
    lj = pivot[benchmark].values
    valid = ~(np.isnan(li) | np.isnan(lj))
    if valid.sum() < 30:
        return {}
    rolling_stat, t_axis, sup_stat, cv = giacomini_rossi_test(li[valid], lj[valid], h=h)
    return {
        'ticker': ticker, 'horizon': h,
        'tsfm_model': tsfm_model, 'benchmark': benchmark,
        'rolling_stat': rolling_stat,
        't_axis': t_axis,
        'sup_stat': sup_stat,
        'critical_value': cv,
        'reject': sup_stat > cv
    }


def run_experiment_2(
    assets: Optional[List[str]] = None,
    horizons: List[int] = HORIZONS,
    fc_df: Optional[pd.DataFrame] = None,
    use_synthetic: bool = True,
    verbose: bool = True,
    mcs_B: int = 1000
) -> Dict:
    """
    Run statistical inference experiment.

    Parameters
    ----------
    assets : list of tickers
    horizons : forecast horizons
    fc_df : pre-computed forecast DataFrame from exp_1 (or None to regenerate)
    use_synthetic : use synthetic data
    verbose : print progress
    mcs_B : bootstrap replications for MCS (paper uses 10000; reduce for speed)

    Returns
    -------
    Dictionary with keys: dm_results, mcs_results, mz_results, gr_results
    """
    if assets is None:
        assets = ALL_ASSETS

    # Load or regenerate forecasts
    if fc_df is None:
        fc_df = load_forecasts_from_exp1()

    if fc_df is None:
        if verbose:
            print("  No saved forecasts found. Generating forecasts...")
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
        print("ERROR: No forecast data available for experiment 2.")
        return {}

    # Filter to available assets in fc_df
    if 'ticker' in fc_df.columns:
        available_tickers = fc_df['ticker'].unique().tolist()
    else:
        available_tickers = assets

    dm_results = []
    mcs_results = []
    mz_results = []
    gr_results = []

    for ticker in available_tickers:
        if ticker not in assets:
            continue
        ticker_df = fc_df[fc_df['ticker'] == ticker] if 'ticker' in fc_df.columns else fc_df
        if verbose:
            print(f"  Testing {ticker}...")

        for h in horizons:
            # DM tests
            try:
                dm = run_dm_analysis(ticker_df, h, ticker)
                dm_results.append(dm)
            except Exception as e:
                if verbose:
                    print(f"    DM error h={h}: {e}")

            # MCS
            try:
                mcs_inclusion = run_mcs_analysis(ticker_df, h, ticker, B=mcs_B)
                for model, survived in mcs_inclusion.items():
                    mcs_results.append({
                        'ticker': ticker, 'horizon': h,
                        'model': model, 'in_mcs': survived
                    })
            except Exception as e:
                if verbose:
                    print(f"    MCS error h={h}: {e}")

            # MZ tests
            try:
                mz = run_mz_analysis(ticker_df, h, ticker)
                mz_results.append(mz)
            except Exception as e:
                if verbose:
                    print(f"    MZ error h={h}: {e}")

            # GR tests (TTM vs Log-HAR for each TSFM)
            for tsfm in ['TTM', 'Chronos-Bolt-S', 'TimesFM-2.5']:
                try:
                    gr = run_gr_analysis(ticker_df, h, ticker, tsfm_model=tsfm, benchmark='Log-HAR')
                    if gr:
                        gr_results.append(gr)
                except Exception:
                    pass

    # Aggregate results
    results = {}

    if dm_results:
        dm_df = pd.concat(dm_results, ignore_index=True)
        results['dm_results'] = dm_df
        # Compute DM win rates per model per horizon
        win_rates = compute_win_rate_table(dm_df)
        results['dm_win_rates'] = win_rates

    if mcs_results:
        mcs_df = pd.DataFrame(mcs_results)
        results['mcs_results'] = mcs_df
        # Compute inclusion rates (% assets where model is in MCS)
        mcs_inclusion_rates = compute_mcs_inclusion_rates(mcs_df)
        results['mcs_inclusion_rates'] = mcs_inclusion_rates

    if mz_results:
        mz_df = pd.concat(mz_results, ignore_index=True)
        results['mz_results'] = mz_df
        mz_summary = compute_mz_summary(mz_df)
        results['mz_summary'] = mz_summary

    if gr_results:
        results['gr_results'] = gr_results

    return results


def compute_win_rate_table(dm_df: pd.DataFrame) -> pd.DataFrame:
    """Compute DM win rates: fraction of opponents significantly beaten per model/horizon."""
    records = []
    for h in dm_df['horizon'].unique():
        hdf = dm_df[dm_df['horizon'] == h]
        all_models = list(set(hdf['model_i'].unique()) | set(hdf['model_j'].unique()))
        for model in all_models:
            # Count wins: model_i beats model_j (winner==-1) or model_j beaten by model_i (winner==1 from j's view)
            wins_as_i = hdf[(hdf['model_i'] == model) & (hdf['winner'] == -1)].shape[0]
            wins_as_j = hdf[(hdf['model_j'] == model) & (hdf['winner'] == 1)].shape[0]
            total_as_i = hdf[hdf['model_i'] == model].shape[0]
            total_as_j = hdf[hdf['model_j'] == model].shape[0]
            total = total_as_i + total_as_j
            wins = wins_as_i + wins_as_j
            records.append({
                'model': model, 'horizon': h,
                'wins': wins, 'total': total,
                'win_rate': wins / max(total, 1)
            })
    return pd.DataFrame(records)


def compute_mcs_inclusion_rates(mcs_df: pd.DataFrame) -> pd.DataFrame:
    """Compute MCS inclusion rate per model and horizon."""
    return mcs_df.groupby(['model', 'horizon'])['in_mcs'].mean().unstack('horizon').round(3)


def compute_mz_summary(mz_df: pd.DataFrame) -> pd.DataFrame:
    """Compute cross-asset MZ summary statistics per model and horizon."""
    summary = mz_df.groupby(['model', 'horizon']).agg(
        mean_alpha=('alpha', 'mean'),
        mean_beta=('beta', 'mean'),
        mean_R2=('R2', 'mean'),
        rejection_rate=('reject_5pct', 'mean')
    ).round(4)
    return summary


def plot_gr_statistics(
    gr_results: List[Dict],
    save_path: Optional[Path] = None
) -> None:
    """Plot Giacomini-Rossi rolling statistics for TTM vs Log-HAR."""
    ttm_results = [r for r in gr_results if r.get('tsfm_model') == 'TTM']
    if not ttm_results:
        return

    n_plots = min(4, len(ttm_results))
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    for ax, result in zip(axes, ttm_results[:n_plots]):
        stat = result['rolling_stat']
        ticker = result.get('ticker', '')
        h = result.get('horizon', 1)
        cv = result['critical_value']
        ax.plot(stat, color='blue', alpha=0.7, linewidth=0.8, label='GR statistic')
        ax.axhline(cv, color='red', linestyle='--', linewidth=1.5, label=f'CV={cv}')
        ax.axhline(-cv, color='red', linestyle='--', linewidth=1.5)
        ax.axhline(0, color='black', linewidth=0.5)
        ax.set_title(f'{ticker} h={h}: TTM vs Log-HAR', fontsize=9)
        ax.set_xlabel('Time index', fontsize=8)
        ax.set_ylabel('GR Statistic', fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    fig.suptitle('Giacomini-Rossi Fluctuation Test: TTM vs Log-HAR', fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_mcs_heatmap(
    mcs_df: pd.DataFrame,
    save_path: Optional[Path] = None
) -> None:
    """Plot MCS inclusion rates as heatmap."""
    pivot = mcs_df.groupby(['model', 'horizon'])['in_mcs'].mean().unstack('horizon')
    fig, ax = plt.subplots(figsize=(8, 10))
    sns.heatmap(
        pivot.round(2), annot=True, fmt='.2f', cmap='RdYlGn',
        vmin=0, vmax=1, ax=ax, cbar_kws={'label': 'MCS Inclusion Rate'}
    )
    ax.set_title('Model Confidence Set Inclusion Rates by Asset\n(alpha=10%, T_max, block bootstrap)',
                 fontweight='bold')
    ax.set_xlabel('Forecast Horizon')
    ax.set_ylabel('Model')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


def save_results(results: Dict) -> None:
    """Save experiment 2 results."""
    if 'dm_results' in results:
        results['dm_results'].to_csv(RESULTS_DIR / 'exp2_dm_tests.csv', index=False)
    if 'dm_win_rates' in results:
        results['dm_win_rates'].to_csv(RESULTS_DIR / 'exp2_dm_win_rates.csv', index=False)
    if 'mcs_results' in results:
        results['mcs_results'].to_csv(RESULTS_DIR / 'exp2_mcs_raw.csv', index=False)
    if 'mcs_inclusion_rates' in results:
        results['mcs_inclusion_rates'].to_csv(RESULTS_DIR / 'exp2_mcs_inclusion_rates.csv')
    if 'mz_results' in results:
        results['mz_results'].to_csv(RESULTS_DIR / 'exp2_mz_tests.csv', index=False)
    if 'mz_summary' in results:
        results['mz_summary'].to_csv(RESULTS_DIR / 'exp2_mz_summary.csv')

    # Plots
    if 'gr_results' in results:
        plot_gr_statistics(results['gr_results'],
                           save_path=RESULTS_DIR / 'exp2_gr_statistics.png')
    if 'mcs_results' in results:
        plot_mcs_heatmap(results['mcs_results'],
                         save_path=RESULTS_DIR / 'exp2_mcs_heatmap.png')

    print(f"\nExp 2 results saved to {RESULTS_DIR}/")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', nargs='+', default=None)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--mcs-B', type=int, default=500)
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

    print(f"\nRunning Experiment 2: Statistical Inference ({len(assets)} assets)")
    print("=" * 60)

    results = run_experiment_2(
        assets=assets,
        horizons=horizons,
        use_synthetic=True,
        verbose=True,
        mcs_B=args.mcs_B
    )

    if results:
        # Print summaries
        if 'mcs_inclusion_rates' in results:
            print("\nMCS Inclusion Rates:")
            print(results['mcs_inclusion_rates'].round(3).to_string())
        if 'dm_win_rates' in results:
            print("\nDM Win Rates (fraction of opponents beaten):")
            print(results['dm_win_rates'].pivot_table(
                index='model', columns='horizon', values='win_rate'
            ).round(3).to_string())
        if 'mz_summary' in results:
            print("\nMincer-Zarnowitz Summary:")
            print(results['mz_summary'].to_string())
        save_results(results)

    print("\nExperiment 2 complete.")
