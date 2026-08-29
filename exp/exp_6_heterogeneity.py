"""
Experiment 6: Architecture heterogeneity and persistence-driver analysis.

Analyzes:
1. Distribution of QLIKE ratios across assets within/between model families
2. Cross-asset rank distributions
3. Persistence (rho_1 of log sigma) as driver of QLIKE ratio heterogeneity
4. Boxplots, heatmaps, scatterplots
"""

import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.assets import EQUITIES, FX_PAIRS, FUTURES, ALL_ASSETS, get_asset_type
from data.synthetic import compute_support_bounds
from data.loader import load_panel
from src.evaluation.pipeline import (
    run_rolling_forecasts, ALL_MODELS, ECONOMETRIC_MODELS, TSFM_MODELS
)


HORIZONS = [1, 5, 22]
RESULTS_DIR = Path(__file__).parent.parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


def compute_persistence(sigma: np.ndarray, use_log: bool = True) -> float:
    """
    Compute first-order autocorrelation (rho_1) of realized volatility.
    Uses log(sigma) by default, as log-RV shows stronger and more stable persistence.

    Parameters
    ----------
    sigma : realized volatility time series
    use_log : if True, compute rho_1 of log(sigma); else of sigma

    Returns
    -------
    rho_1 : first-order autocorrelation
    """
    x = np.log(np.maximum(sigma, 1e-12)) if use_log else sigma
    x = x[~np.isnan(x)]
    if len(x) < 10:
        return np.nan
    x_demeaned = x - x.mean()
    gamma_0 = np.dot(x_demeaned, x_demeaned) / len(x)
    gamma_1 = np.dot(x_demeaned[1:], x_demeaned[:-1]) / len(x)
    return float(gamma_1 / max(gamma_0, 1e-15))


def compute_asset_qlike_ratios(
    fc_df: pd.DataFrame,
    horizons: List[int] = HORIZONS
) -> pd.DataFrame:
    """
    Compute per-asset QLIKE ratios relative to Log-HAR for each model and horizon.
    Returns wide DataFrame: index=ticker, columns=MultiIndex(model, horizon).
    """
    records = []
    tickers = fc_df['ticker'].unique() if 'ticker' in fc_df.columns else []
    for ticker in tickers:
        tdf = fc_df[fc_df['ticker'] == ticker] if 'ticker' in fc_df.columns else fc_df
        row = {'ticker': ticker}
        for h in horizons:
            hdf = tdf[tdf['horizon'] == h] if 'horizon' in tdf.columns else tdf
            loghar_q = hdf[hdf['model'] == 'Log-HAR']['qlike_contrib'].mean()
            if np.isnan(loghar_q) or loghar_q == 0:
                continue
            for model in ALL_MODELS:
                model_q = hdf[hdf['model'] == model]['qlike_contrib'].mean()
                ratio = model_q / loghar_q if not np.isnan(model_q) else np.nan
                row[f'{model}_ratio_h{h}'] = ratio
        records.append(row)
    return pd.DataFrame(records).set_index('ticker')


def compute_heterogeneity_stats(
    ratio_df: pd.DataFrame,
    horizons: List[int] = HORIZONS
) -> pd.DataFrame:
    """
    Compute within-class vs across-class dispersion of QLIKE ratios.
    Metrics: mean, std, IQR for TSFM class vs all models.
    """
    records = []
    for h in horizons:
        tsfm_cols = [f'{m}_ratio_h{h}' for m in TSFM_MODELS if f'{m}_ratio_h{h}' in ratio_df.columns]
        econ_cols = [f'{m}_ratio_h{h}' for m in ECONOMETRIC_MODELS if f'{m}_ratio_h{h}' in ratio_df.columns]
        all_cols = tsfm_cols + econ_cols

        if tsfm_cols:
            tsfm_vals = ratio_df[tsfm_cols].values.flatten()
            tsfm_vals = tsfm_vals[~np.isnan(tsfm_vals)]
            records.append({
                'horizon': h, 'group': 'TSFM',
                'mean': np.mean(tsfm_vals), 'std': np.std(tsfm_vals),
                'iqr': float(np.percentile(tsfm_vals, 75) - np.percentile(tsfm_vals, 25)),
                'min': np.min(tsfm_vals), 'max': np.max(tsfm_vals),
                'n': len(tsfm_vals)
            })
        if econ_cols:
            econ_vals = ratio_df[econ_cols].values.flatten()
            econ_vals = econ_vals[~np.isnan(econ_vals)]
            records.append({
                'horizon': h, 'group': 'Econometric',
                'mean': np.mean(econ_vals), 'std': np.std(econ_vals),
                'iqr': float(np.percentile(econ_vals, 75) - np.percentile(econ_vals, 25)),
                'min': np.min(econ_vals), 'max': np.max(econ_vals),
                'n': len(econ_vals)
            })
        if all_cols:
            all_vals = ratio_df[all_cols].values.flatten()
            all_vals = all_vals[~np.isnan(all_vals)]
            records.append({
                'horizon': h, 'group': 'All',
                'mean': np.mean(all_vals), 'std': np.std(all_vals),
                'iqr': float(np.percentile(all_vals, 75) - np.percentile(all_vals, 25)),
                'min': np.min(all_vals), 'max': np.max(all_vals),
                'n': len(all_vals)
            })
    return pd.DataFrame(records)


def run_persistence_analysis(
    panels: Dict,
    ratio_df: pd.DataFrame,
    horizons: List[int] = HORIZONS,
    models_of_interest: Optional[List[str]] = None,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Cross-sectional regression of QLIKE ratio on first-order persistence rho_1.

    Returns DataFrame with Pearson correlation and regression coefficients
    for each model and horizon.
    """
    if models_of_interest is None:
        models_of_interest = ['TTM', 'Chronos-Bolt-S', 'TimesFM-2.5', 'Log-HAR', 'HAR']

    # Compute persistence for each asset
    persistence = {}
    for ticker, df in panels.items():
        sigma = np.sqrt(np.maximum(df['RV'].values, 0))
        persistence[ticker] = compute_persistence(sigma, use_log=True)

    persistence_series = pd.Series(persistence, name='rho_1')
    common_tickers = persistence_series.index.intersection(ratio_df.index)
    rho = persistence_series[common_tickers]

    records = []
    for model in models_of_interest:
        for h in horizons:
            col = f'{model}_ratio_h{h}'
            if col not in ratio_df.columns:
                continue
            y = ratio_df.loc[common_tickers, col].dropna()
            x = rho[y.index]
            valid = ~(np.isnan(x) | np.isnan(y))
            if valid.sum() < 5:
                continue
            xi, yi = x[valid].values, y[valid].values
            pearson_r, pearson_p = stats.pearsonr(xi, yi)
            slope, intercept, r_val, p_val, se = stats.linregress(xi, yi)
            records.append({
                'model': model, 'horizon': h,
                'pearson_r': pearson_r, 'pearson_p': pearson_p,
                'slope': slope, 'intercept': intercept,
                'r_squared': r_val**2, 'n': valid.sum()
            })
    return pd.DataFrame(records)


def run_experiment_6(
    assets: Optional[List[str]] = None,
    horizons: List[int] = HORIZONS,
    fc_df: Optional[pd.DataFrame] = None,
    use_synthetic: bool = True,
    verbose: bool = True
) -> Dict:
    """
    Run architecture heterogeneity and persistence-driver analysis.

    Returns
    -------
    Dictionary with: ratio_df, heterogeneity_stats, persistence_analysis, persistence_map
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
        print("ERROR: No forecast data for experiment 6.")
        return {}

    if 'ticker' in fc_df.columns:
        fc_df = fc_df[fc_df['ticker'].isin(assets)]

    panels = load_panel(
        fc_df['ticker'].unique().tolist() if 'ticker' in fc_df.columns else assets,
        use_synthetic=use_synthetic
    )

    if verbose:
        print("  Computing per-asset QLIKE ratios...")

    ratio_df = compute_asset_qlike_ratios(fc_df, horizons=horizons)

    if verbose:
        print("  Computing heterogeneity statistics...")

    hetero_stats = compute_heterogeneity_stats(ratio_df, horizons=horizons)

    if verbose:
        print("\n  Heterogeneity Stats (TSFM vs Econometric QLIKE ratio dispersion):")
        print(hetero_stats.round(4).to_string())

    if verbose:
        print("\n  Running persistence analysis...")

    persistence_analysis = run_persistence_analysis(
        panels, ratio_df, horizons=horizons, verbose=verbose
    )

    if verbose and not persistence_analysis.empty:
        print("\n  Persistence -> QLIKE Ratio Correlations:")
        print(persistence_analysis[['model', 'horizon', 'pearson_r', 'pearson_p', 'r_squared']].round(4).to_string())

    # Compute persistence map for all assets
    persistence_map = {}
    for ticker, df in panels.items():
        sigma = np.sqrt(np.maximum(df['RV'].values, 0))
        persistence_map[ticker] = compute_persistence(sigma)

    return {
        'ratio_df': ratio_df,
        'heterogeneity_stats': hetero_stats,
        'persistence_analysis': persistence_analysis,
        'persistence_map': persistence_map
    }


def plot_heterogeneity_boxplots(
    ratio_df: pd.DataFrame,
    horizons: List[int] = HORIZONS,
    save_path: Optional[Path] = None
) -> None:
    """Boxplot of QLIKE ratios per model across assets."""
    n_h = len(horizons)
    fig, axes = plt.subplots(1, n_h, figsize=(6 * n_h, 7), sharey=False)
    if n_h == 1:
        axes = [axes]

    for ax, h in zip(axes, horizons):
        data_for_plot = []
        model_labels = []
        for model in TSFM_MODELS + ECONOMETRIC_MODELS:
            col = f'{model}_ratio_h{h}'
            if col in ratio_df.columns:
                vals = ratio_df[col].dropna().values
                if len(vals) > 0:
                    data_for_plot.append(vals)
                    model_labels.append(model)

        if not data_for_plot:
            continue

        bp = ax.boxplot(data_for_plot, tick_labels=model_labels, vert=True,
                        patch_artist=True, notch=False)
        n_tsfm = sum(1 for m in model_labels if m in TSFM_MODELS)
        for i, patch in enumerate(bp['boxes']):
            if i < n_tsfm:
                patch.set_facecolor('#FF9800')
                patch.set_alpha(0.7)
            else:
                patch.set_facecolor('#2196F3')
                patch.set_alpha(0.7)
        ax.axhline(1.0, color='black', linestyle='--', linewidth=1.5)
        ax.set_xticklabels(model_labels, rotation=45, ha='right', fontsize=7)
        ax.set_ylabel('QLIKE Ratio vs Log-HAR')
        ax.set_title(f'h = {h}', fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#FF9800', label='TSFM'),
        Patch(facecolor='#2196F3', label='Econometric'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('QLIKE Ratio Distribution across Assets by Model', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


def plot_persistence_scatter(
    persistence_map: Dict[str, float],
    ratio_df: pd.DataFrame,
    horizons: List[int] = HORIZONS,
    models: Optional[List[str]] = None,
    save_path: Optional[Path] = None
) -> None:
    """Scatterplot of QLIKE ratio vs rho_1 for key models."""
    if models is None:
        models = ['TTM', 'Log-HAR', 'Chronos-Bolt-S']

    n_models = len(models)
    n_h = len(horizons)
    fig, axes = plt.subplots(n_models, n_h, figsize=(5 * n_h, 4 * n_models))
    if n_models == 1:
        axes = [axes]
    if n_h == 1:
        axes = [[ax] for ax in axes]

    persistence_series = pd.Series(persistence_map)

    for row_i, model in enumerate(models):
        for col_j, h in enumerate(horizons):
            ax = axes[row_i][col_j]
            col = f'{model}_ratio_h{h}'
            if col not in ratio_df.columns:
                continue
            common = ratio_df.index.intersection(persistence_series.index)
            x = persistence_series[common].values
            y = ratio_df.loc[common, col].values
            valid = ~(np.isnan(x) | np.isnan(y))
            if valid.sum() < 3:
                continue
            color = '#FF9800' if model in TSFM_MODELS else '#2196F3'
            ax.scatter(x[valid], y[valid], color=color, alpha=0.6, s=40)
            if valid.sum() >= 3:
                slope, intercept, r, p, _ = stats.linregress(x[valid], y[valid])
                x_line = np.linspace(x[valid].min(), x[valid].max(), 100)
                ax.plot(x_line, intercept + slope * x_line, 'r--', linewidth=1.5)
                ax.text(0.05, 0.95, f'r={r:.2f}, p={p:.2f}',
                        transform=ax.transAxes, fontsize=8, va='top')
            ax.axhline(1.0, color='black', linestyle='--', linewidth=0.8)
            ax.set_xlabel('rho_1 (log sigma)', fontsize=8)
            ax.set_ylabel('QLIKE Ratio', fontsize=8)
            ax.set_title(f'{model}, h={h}', fontsize=9, fontweight='bold')
            ax.grid(alpha=0.3)

    fig.suptitle('QLIKE Ratio vs Persistence (rho_1) by Model and Horizon',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


def plot_mcs_heatmap(
    ratio_df: pd.DataFrame,
    h: int = 1,
    save_path: Optional[Path] = None
) -> None:
    """Heatmap of QLIKE ratios per asset and model."""
    cols = [f'{m}_ratio_h{h}' for m in ALL_MODELS if f'{m}_ratio_h{h}' in ratio_df.columns]
    model_names = [c.replace(f'_ratio_h{h}', '') for c in cols]
    data = ratio_df[cols].copy()
    data.columns = model_names

    fig, ax = plt.subplots(figsize=(max(12, len(cols)), max(8, len(ratio_df) * 0.3 + 2)))
    sns.heatmap(
        data.T, annot=False, cmap='RdYlGn_r', center=1.0,
        vmin=0.9, vmax=1.1, ax=ax,
        cbar_kws={'label': 'QLIKE Ratio vs Log-HAR'}
    )
    ax.set_title(f'QLIKE Ratio Heatmap by Asset and Model (h={h})', fontweight='bold')
    ax.set_xlabel('Asset')
    ax.set_ylabel('Model')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


def save_results(results: Dict) -> None:
    """Save experiment 6 results."""
    if 'ratio_df' in results and not results['ratio_df'].empty:
        results['ratio_df'].to_csv(RESULTS_DIR / 'exp6_asset_qlike_ratios.csv')
        plot_heterogeneity_boxplots(
            results['ratio_df'],
            save_path=RESULTS_DIR / 'exp6_heterogeneity_boxplots.png'
        )
        plot_mcs_heatmap(
            results['ratio_df'], h=1,
            save_path=RESULTS_DIR / 'exp6_qlike_heatmap_h1.png'
        )
    if 'heterogeneity_stats' in results:
        results['heterogeneity_stats'].to_csv(RESULTS_DIR / 'exp6_heterogeneity_stats.csv', index=False)
    if 'persistence_analysis' in results and not results['persistence_analysis'].empty:
        results['persistence_analysis'].to_csv(RESULTS_DIR / 'exp6_persistence_analysis.csv', index=False)
    if 'persistence_map' in results and 'ratio_df' in results:
        plot_persistence_scatter(
            results['persistence_map'],
            results['ratio_df'],
            save_path=RESULTS_DIR / 'exp6_persistence_scatter.png'
        )
        pd.Series(results['persistence_map'], name='rho_1').to_csv(
            RESULTS_DIR / 'exp6_persistence_map.csv'
        )
    print(f"\nExp 6 results saved to {RESULTS_DIR}/")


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

    print(f"\nRunning Experiment 6: Architecture Heterogeneity ({len(assets)} assets)")
    print("=" * 60)

    results = run_experiment_6(assets=assets, horizons=horizons, verbose=True)
    if results:
        save_results(results)
    print("\nExperiment 6 complete.")
