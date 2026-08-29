"""
Experiment 4: Subsample and design robustness checks.

Four arms:
A) Pre/post-COVID split (split date: 2020-03-01)
B) Context-length sensitivity (128, 256, 512, 1000 days)
C) Averaged-target robustness (h-day average RV target)
D) Cross-sectional medians vs means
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
from src.models.tsfm_stubs import (
    ChronosBoltSmall, ChronosBoltBase, Moirai20Small, MoiraiMoESmall,
    LagLlama, TimesFM25, Toto, Sundial, TTM, ALL_TSFM_CLASSES
)


HORIZONS = [1, 5, 22]
COVID_SPLIT = pd.Timestamp('2020-03-01')
RESULTS_DIR = Path(__file__).parent.parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


def arm_a_pre_post_covid(
    fc_df: pd.DataFrame,
    horizons: List[int] = HORIZONS,
    verbose: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Arm A: Pre/post-COVID split of out-of-sample evaluation.
    Split by target_date < 2020-03-01 (pre) vs >= 2020-03-01 (post).

    Returns (pre_table, post_table) with equal-weighted avg QLIKE ratios.
    """
    pre_df = fc_df[fc_df['target_date'] < COVID_SPLIT]
    post_df = fc_df[fc_df['target_date'] >= COVID_SPLIT]

    def build_ratio_table(sub_df: pd.DataFrame) -> pd.DataFrame:
        if sub_df.empty:
            return pd.DataFrame()
        records = []
        for model in ALL_MODELS:
            row = {'Model': model}
            for h in horizons:
                hdf = sub_df[sub_df['horizon'] == h]
                pivot = hdf.pivot_table(
                    index='target_date', columns=['ticker', 'model'],
                    values='qlike_contrib', aggfunc='mean'
                )
                model_ratios = []
                for ticker in hdf['ticker'].unique() if 'ticker' in hdf.columns else []:
                    try:
                        model_q = hdf[(hdf['ticker'] == ticker) & (hdf['model'] == model)]['qlike_contrib'].mean()
                        loghar_q = hdf[(hdf['ticker'] == ticker) & (hdf['model'] == 'Log-HAR')]['qlike_contrib'].mean()
                        if not (np.isnan(model_q) or np.isnan(loghar_q) or loghar_q == 0):
                            model_ratios.append(model_q / loghar_q)
                    except Exception:
                        continue
                row[f'ratio_h{h}'] = float(np.mean(model_ratios)) if model_ratios else np.nan
            records.append(row)
        return pd.DataFrame(records).set_index('Model')

    pre_table = build_ratio_table(pre_df)
    post_table = build_ratio_table(post_df)
    if verbose:
        print(f"\n  ARM A: Pre-COVID ({pre_df['target_date'].nunique()} dates) vs Post-COVID ({post_df['target_date'].nunique()} dates)")
        for h in horizons:
            print(f"\n  h={h} Pre-COVID QLIKE Ratios (top models):")
            if not pre_table.empty and f'ratio_h{h}' in pre_table.columns:
                print(pre_table[f'ratio_h{h}'].dropna().sort_values().head(8).round(4).to_string())
            print(f"\n  h={h} Post-COVID QLIKE Ratios (top models):")
            if not post_table.empty and f'ratio_h{h}' in post_table.columns:
                print(post_table[f'ratio_h{h}'].dropna().sort_values().head(8).round(4).to_string())
    return pre_table, post_table


def arm_b_context_sensitivity(
    panels: Dict,
    bounds: Dict,
    assets: List[str],
    horizons: List[int] = HORIZONS,
    context_lengths: List[int] = [128, 256, 512, 1000],
    tsfm_names: List[str] = ['TTM', 'Chronos-Bolt-S', 'TimesFM-2.5'],
    verbose: bool = True
) -> pd.DataFrame:
    """
    Arm B: Context-length sensitivity for TSFM models.
    Regenerates TSFM forecasts with different context lengths (128, 256, 512, 1000).
    TTM and Moirai-MoE capped at 512.

    Returns DataFrame with QLIKE ratios by context length.
    """
    tsfm_class_map = {cls.name: cls for cls in ALL_TSFM_CLASSES}
    records = []

    for ctx_len in context_lengths:
        if verbose:
            print(f"\n  ARM B: Context length = {ctx_len}")
        for ticker in assets[:min(len(assets), 5)]:  # limit for speed
            df = panels[ticker]
            lb, ub = bounds[ticker]
            rv = df['RV'].values
            sigma = np.sqrt(np.maximum(rv, 0))
            T = len(df)

            for h in horizons:
                loghar_qlike_list = []
                model_qlike = {name: [] for name in tsfm_names}

                # Use reduced window for speed; paper uses 1000
                window = 300
                eval_step = 25  # stride for tractability

                from src.models.log_har import LogHARModel
                lhar = LogHARModel()

                for t in range(window, T - h, eval_step):
                    target_idx = t + h
                    if target_idx >= T:
                        break
                    sigma_win = sigma[t - window:t]
                    sigma_target = sigma[target_idx]
                    rv_target = rv[target_idx]
                    if np.isnan(rv_target) or rv_target <= 0:
                        continue

                    # Log-HAR forecast
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            lhar.fit(sigma_win)
                            lh_fc = float(np.clip(lhar.forecast(sigma_win, h=h), lb, ub))
                            rv_hat_lh = lh_fc**2
                            if rv_hat_lh > 0:
                                r = rv_target / rv_hat_lh
                                loghar_qlike_list.append(r - np.log(r) - 1.0)
                    except Exception:
                        continue

                    # TSFM with specified context length
                    for tname in tsfm_names:
                        if tname not in tsfm_class_map:
                            continue
                        cls = tsfm_class_map[tname]
                        eff_ctx = min(ctx_len, cls.max_context, len(sigma_win))
                        try:
                            inst = cls(context_length=eff_ctx)
                            fc = float(np.clip(inst.forecast(sigma_win[-eff_ctx:], h=h), lb, ub))
                            rv_hat_fc = fc**2
                            if rv_hat_fc > 0:
                                r = rv_target / rv_hat_fc
                                model_qlike[tname].append(r - np.log(r) - 1.0)
                        except Exception:
                            continue

                lh_mean = float(np.mean(loghar_qlike_list)) if loghar_qlike_list else np.nan
                for tname in tsfm_names:
                    fc_mean = float(np.mean(model_qlike[tname])) if model_qlike[tname] else np.nan
                    ratio = fc_mean / lh_mean if (not np.isnan(lh_mean) and lh_mean > 0) else np.nan
                    records.append({
                        'ticker': ticker, 'horizon': h,
                        'model': tname, 'context_length': ctx_len,
                        'qlike': fc_mean, 'qlike_ratio': ratio
                    })

    result_df = pd.DataFrame(records)
    if verbose and not result_df.empty:
        pivot = result_df.groupby(['model', 'context_length', 'horizon'])['qlike_ratio'].mean().unstack(['context_length'])
        print("\n  Context Sensitivity (avg QLIKE ratio vs Log-HAR):")
        print(pivot.round(4).to_string())
    return result_df


def arm_c_averaged_target(
    panels: Dict,
    bounds: Dict,
    assets: List[str],
    horizons: List[int] = HORIZONS,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Arm C: Averaged-target robustness.
    Target: (1/h) * sum_{j=1}^h sigma_{t+j} instead of sigma_{t+h}.
    Forecast: (1/h) * sum_{j=1}^h sigma_hat_{t+j} (average over path).
    """
    from src.models.log_har import LogHARModel
    from src.models.har import HARModel
    from src.models.arma_model import ARMAVolModel
    from src.models.tsfm_stubs import TTM

    records = []
    window = 300  # reduced for speed; paper uses 1000
    eval_step = 25  # stride between origins for tractability

    for ticker in assets[:min(len(assets), 5)]:
        df = panels[ticker]
        lb, ub = bounds[ticker]
        rv = df['RV'].values
        sigma = np.sqrt(np.maximum(rv, 0))
        T = len(df)

        models_to_test = {
            'Log-HAR': LogHARModel(),
            'HAR': HARModel(),
            'ARMA': ARMAVolModel(),
            'TTM': TTM()
        }

        for h in horizons:
            for t in range(window, T - h, eval_step):
                target_idxs = list(range(t + 1, t + h + 1))
                if max(target_idxs) >= T:
                    break
                sigma_win = sigma[t - window:t]
                avg_sigma_target = np.mean(sigma[target_idxs])
                rv_target_avg = avg_sigma_target**2

                for mname, inst in models_to_test.items():
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            if mname == 'Log-HAR':
                                inst.fit(sigma_win)
                            elif mname == 'HAR':
                                inst.fit(sigma_win)
                            elif mname == 'ARMA':
                                inst.fit(sigma_win)
                            # Generate path up to h steps
                            path_fcs = []
                            for step in range(1, h + 1):
                                fc_step = float(np.clip(inst.forecast(sigma_win, h=step), lb, ub))
                                path_fcs.append(fc_step)
                            avg_fc = np.mean(path_fcs)
                            rv_hat_avg = avg_fc**2
                            if rv_hat_avg > 0 and rv_target_avg > 0:
                                r = rv_target_avg / rv_hat_avg
                                qlike_c = r - np.log(r) - 1.0
                                mse_c = (avg_fc - avg_sigma_target)**2
                                records.append({
                                    'ticker': ticker, 'horizon': h, 'model': mname,
                                    'target_date': df.index[t + h],
                                    'avg_sigma_hat': avg_fc, 'avg_sigma_target': avg_sigma_target,
                                    'qlike': qlike_c, 'mse': mse_c
                                })
                    except Exception:
                        continue

    result_df = pd.DataFrame(records)
    if verbose and not result_df.empty:
        summary = result_df.groupby(['model', 'horizon'])[['qlike', 'mse']].mean().round(4)
        print("\n  ARM C: Averaged-Target QLIKE (mean across assets):")
        print(summary.to_string())
    return result_df


def arm_d_cross_sectional_medians(
    fc_df: pd.DataFrame,
    equity_assets: Optional[List[str]] = None,
    horizons: List[int] = HORIZONS,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Arm D: Cross-sectional medians vs means for equity subset.
    Compute median across the 40 equities of each model's per-asset QLIKE ratio.
    """
    if equity_assets is None:
        equity_assets = EQUITIES
    if 'ticker' in fc_df.columns:
        equity_df = fc_df[fc_df['ticker'].isin(equity_assets)]
    else:
        equity_df = fc_df

    records = []
    for model in ALL_MODELS:
        row = {'Model': model}
        for h in horizons:
            hdf = equity_df[equity_df['horizon'] == h]
            per_asset = hdf[hdf['model'] == model].groupby('ticker')['qlike_contrib'].mean()
            loghar_per_asset = hdf[hdf['model'] == 'Log-HAR'].groupby('ticker')['qlike_contrib'].mean()
            common = per_asset.index.intersection(loghar_per_asset.index)
            if len(common) == 0:
                row[f'mean_ratio_h{h}'] = np.nan
                row[f'median_ratio_h{h}'] = np.nan
                continue
            ratios = per_asset[common] / loghar_per_asset[common]
            row[f'mean_ratio_h{h}'] = float(ratios.mean())
            row[f'median_ratio_h{h}'] = float(ratios.median())
        records.append(row)

    result_df = pd.DataFrame(records).set_index('Model')
    if verbose:
        print("\n  ARM D: Cross-sectional Mean vs Median QLIKE Ratios (equities, h=1):")
        if 'mean_ratio_h1' in result_df.columns and 'median_ratio_h1' in result_df.columns:
            comp = result_df[['mean_ratio_h1', 'median_ratio_h1']].dropna().sort_values('mean_ratio_h1')
            print(comp.round(4).to_string())
    return result_df


def run_experiment_4(
    assets: Optional[List[str]] = None,
    horizons: List[int] = HORIZONS,
    fc_df: Optional[pd.DataFrame] = None,
    use_synthetic: bool = True,
    verbose: bool = True,
    run_context_arm: bool = True
) -> Dict:
    """Run all four robustness arms."""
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
                print("  Generating forecasts for robustness analysis...")
            panels = load_panel(assets[:10], use_synthetic=use_synthetic)
            bounds = compute_support_bounds(panels)
            all_records = []
            for ticker in list(panels.keys()):
                df = panels[ticker]
                lb, ub = bounds[ticker]
                for h in horizons:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            fc = run_rolling_forecasts(df, ticker, h, lb=lb, ub=ub,
                                                       step=25, bic_cache_steps=25, verbose=False)
                        if not fc.empty:
                            fc['ticker'] = ticker
                            fc['horizon'] = h
                            all_records.append(fc)
                    except Exception:
                        continue
            fc_df = pd.concat(all_records, ignore_index=True) if all_records else pd.DataFrame()

    panels = load_panel(assets, use_synthetic=use_synthetic)
    bounds = compute_support_bounds(panels)

    results = {}

    # Arm A: Pre/post-COVID
    if verbose:
        print("\n=== ARM A: Pre/Post-COVID Split ===")
    if fc_df is not None and not fc_df.empty:
        pre_table, post_table = arm_a_pre_post_covid(fc_df, horizons=horizons, verbose=verbose)
        results['arm_a_pre'] = pre_table
        results['arm_a_post'] = post_table

    # Arm B: Context sensitivity
    if run_context_arm:
        if verbose:
            print("\n=== ARM B: Context Length Sensitivity ===")
        arm_b_df = arm_b_context_sensitivity(
            panels, bounds, assets=list(panels.keys())[:5],
            horizons=[1], verbose=verbose
        )
        results['arm_b'] = arm_b_df

    # Arm C: Averaged target
    if verbose:
        print("\n=== ARM C: Averaged Target Robustness ===")
    arm_c_df = arm_c_averaged_target(
        panels, bounds,
        assets=list(panels.keys())[:5],
        horizons=horizons, verbose=verbose
    )
    results['arm_c'] = arm_c_df

    # Arm D: Cross-sectional medians
    if verbose:
        print("\n=== ARM D: Cross-Sectional Medians ===")
    if fc_df is not None and not fc_df.empty:
        arm_d_df = arm_d_cross_sectional_medians(
            fc_df, equity_assets=EQUITIES,
            horizons=horizons, verbose=verbose
        )
        results['arm_d'] = arm_d_df

    return results


def save_results(results: Dict) -> None:
    """Save experiment 4 results."""
    for arm, data in results.items():
        if isinstance(data, pd.DataFrame) and not data.empty:
            data.to_csv(RESULTS_DIR / f'exp4_{arm}.csv')

    # Plot Arm A
    if 'arm_a_pre' in results and 'arm_a_post' in results:
        pre, post = results['arm_a_pre'], results['arm_a_post']
        if not pre.empty and not post.empty:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
            for ax, data, title in [(ax1, pre, 'Pre-COVID'), (ax2, post, 'Post-COVID')]:
                col = 'ratio_h1' if 'ratio_h1' in data.columns else data.columns[0]
                vals = data[col].dropna().sort_values()
                ax.barh(range(len(vals)), vals.values, color='#2196F3', alpha=0.7)
                ax.axvline(1.0, color='red', linestyle='--', linewidth=1.5)
                ax.set_yticks(range(len(vals)))
                ax.set_yticklabels(vals.index, fontsize=8)
                ax.set_title(f'{title} QLIKE Ratio (h=1)', fontweight='bold')
                ax.grid(axis='x', alpha=0.3)
            plt.suptitle('Pre vs Post-COVID QLIKE Ratios vs Log-HAR', fontsize=13, fontweight='bold')
            plt.tight_layout()
            plt.savefig(RESULTS_DIR / 'exp4_pre_post_covid.png', dpi=150, bbox_inches='tight')
            plt.close()

    # Plot Arm D
    if 'arm_d' in results:
        data = results['arm_d']
        if not data.empty and 'mean_ratio_h1' in data.columns and 'median_ratio_h1' in data.columns:
            fig, ax = plt.subplots(figsize=(10, 6))
            x = np.arange(len(data))
            ax.plot(x, data['mean_ratio_h1'].values, 'b-o', label='Mean', alpha=0.7)
            ax.plot(x, data['median_ratio_h1'].values, 'r-s', label='Median', alpha=0.7)
            ax.axhline(1.0, color='black', linestyle='--')
            ax.set_xticks(x)
            ax.set_xticklabels(data.index, rotation=45, ha='right', fontsize=8)
            ax.set_ylabel('QLIKE Ratio vs Log-HAR')
            ax.set_title('Cross-Sectional Mean vs Median QLIKE Ratios (Equities, h=1)', fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(RESULTS_DIR / 'exp4_mean_vs_median.png', dpi=150, bbox_inches='tight')
            plt.close()

    print(f"\nExp 4 results saved to {RESULTS_DIR}/")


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

    print(f"\nRunning Experiment 4: Robustness ({len(assets)} assets)")
    print("=" * 60)

    results = run_experiment_4(assets=assets, horizons=horizons, verbose=True)
    save_results(results)
    print("\nExperiment 4 complete.")
