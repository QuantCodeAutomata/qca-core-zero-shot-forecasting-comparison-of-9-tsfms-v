"""
Master experiment runner for TSFM vs econometric realized-volatility forecasting comparison.

Usage:
    python run_all_experiments.py --quick        # Quick test: 5 assets, h=1 only
    python run_all_experiments.py --full         # Full 50 assets, all horizons (slow!)
    python run_all_experiments.py --n-assets N   # Custom number of assets

Experiments:
    1. Core forecasting comparison (9 TSFMs vs 8 econometric models)
    2. Statistical inference (DM, MCS, MZ, GR tests)
    3. MZ recalibration robustness
    4. Subsample/design robustness checks
    5. Forecast combination (TTM + Log-HAR)
    6. Architecture heterogeneity analysis
"""

import sys
import warnings
import traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from typing import List, Optional
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from data.assets import EQUITIES, FX_PAIRS, FUTURES, ALL_ASSETS
from results_writer import write_results_md


RESULTS_DIR = Path(__file__).parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


def run_all(
    assets: Optional[List[str]] = None,
    horizons: List[int] = [1, 5, 22],
    window: int = 1000,
    mcs_B: int = 500,
    verbose: bool = True,
    step: int = 10,
    bic_cache_steps: int = 30,
) -> dict:
    """
    Run all 6 experiments sequentially.
    Experiments 2-6 reuse forecasts from Experiment 1 when available.
    """
    if assets is None:
        assets = ALL_ASSETS

    print(f"\n{'='*70}")
    print(f"TSFMs vs Econometric Models: Realized Volatility Forecasting")
    print(f"{'='*70}")
    print(f"Assets: {len(assets)}, Horizons: {horizons}, Window: {window}")
    print(f"{'='*70}\n")

    all_results = {}
    fc_df = None  # shared forecast DataFrame for experiments 2-6

    # ── Experiment 1 ──────────────────────────────────────────────────────────
    t0 = time.time()
    print("\n[EXP 1] Core zero-shot forecasting comparison")
    print("-" * 50)
    try:
        from exp.exp_1_core_comparison import run_experiment_1, print_aggregate_table, save_results
        summaries, agg_table = run_experiment_1(
            assets=assets,
            horizons=horizons,
            window=window,
            use_synthetic=True,
            verbose=verbose,
            save_forecasts=True,
            step=step,
            bic_cache_steps=bic_cache_steps,
        )
        print_aggregate_table(agg_table)
        save_results(agg_table, summaries)
        all_results['exp1'] = {'summaries': summaries, 'aggregate_table': agg_table}

        # Load shared forecast DataFrame for subsequent experiments
        fc_path = RESULTS_DIR / 'exp1_forecasts.parquet'
        if fc_path.exists():
            fc_df = pd.read_parquet(fc_path)

        print(f"  [EXP 1 done in {time.time()-t0:.1f}s]")
    except Exception as e:
        print(f"  [EXP 1 ERROR]: {e}")
        if verbose:
            traceback.print_exc()

    # ── Experiment 2 ──────────────────────────────────────────────────────────
    t0 = time.time()
    print("\n[EXP 2] Statistical inference (DM, MCS, MZ, GR)")
    print("-" * 50)
    try:
        from exp.exp_2_statistical_tests import run_experiment_2, save_results as save_exp2
        exp2_results = run_experiment_2(
            assets=assets,
            horizons=horizons,
            fc_df=fc_df,
            use_synthetic=True,
            verbose=verbose,
            mcs_B=mcs_B
        )
        if exp2_results:
            save_exp2(exp2_results)
            all_results['exp2'] = exp2_results
        print(f"  [EXP 2 done in {time.time()-t0:.1f}s]")
    except Exception as e:
        print(f"  [EXP 2 ERROR]: {e}")
        if verbose:
            traceback.print_exc()

    # ── Experiment 3 ──────────────────────────────────────────────────────────
    t0 = time.time()
    print("\n[EXP 3] MZ recalibration robustness")
    print("-" * 50)
    try:
        from exp.exp_3_mz_recalibration import run_experiment_3, save_results as save_exp3
        recalib_df, comparison_table = run_experiment_3(
            assets=assets,
            horizons=horizons,
            fc_df=fc_df,
            use_synthetic=True,
            verbose=verbose
        )
        if not comparison_table.empty:
            save_exp3(recalib_df, comparison_table)
            all_results['exp3'] = {'recalib_df': recalib_df, 'comparison_table': comparison_table}
        print(f"  [EXP 3 done in {time.time()-t0:.1f}s]")
    except Exception as e:
        print(f"  [EXP 3 ERROR]: {e}")
        if verbose:
            traceback.print_exc()

    # ── Experiment 4 ──────────────────────────────────────────────────────────
    t0 = time.time()
    print("\n[EXP 4] Robustness checks (pre/post-COVID, context, avg target, medians)")
    print("-" * 50)
    try:
        from exp.exp_4_robustness import run_experiment_4, save_results as save_exp4
        exp4_results = run_experiment_4(
            assets=assets,
            horizons=horizons,
            fc_df=fc_df,
            use_synthetic=True,
            verbose=verbose,
            run_context_arm=True
        )
        if exp4_results:
            save_exp4(exp4_results)
            all_results['exp4'] = exp4_results
        print(f"  [EXP 4 done in {time.time()-t0:.1f}s]")
    except Exception as e:
        print(f"  [EXP 4 ERROR]: {e}")
        if verbose:
            traceback.print_exc()

    # ── Experiment 5 ──────────────────────────────────────────────────────────
    t0 = time.time()
    print("\n[EXP 5] Forecast combination (TTM + Log-HAR)")
    print("-" * 50)
    try:
        from exp.exp_5_forecast_combination import run_experiment_5, save_results as save_exp5
        combo_df, combo_table = run_experiment_5(
            assets=assets,
            horizons=horizons,
            fc_df=fc_df,
            use_synthetic=True,
            verbose=verbose
        )
        if not combo_table.empty:
            save_exp5(combo_df, combo_table)
            all_results['exp5'] = {'combo_df': combo_df, 'aggregate_table': combo_table}
        print(f"  [EXP 5 done in {time.time()-t0:.1f}s]")
    except Exception as e:
        print(f"  [EXP 5 ERROR]: {e}")
        if verbose:
            traceback.print_exc()

    # ── Experiment 6 ──────────────────────────────────────────────────────────
    t0 = time.time()
    print("\n[EXP 6] Architecture heterogeneity and persistence analysis")
    print("-" * 50)
    try:
        from exp.exp_6_heterogeneity import run_experiment_6, save_results as save_exp6
        exp6_results = run_experiment_6(
            assets=assets,
            horizons=horizons,
            fc_df=fc_df,
            use_synthetic=True,
            verbose=verbose
        )
        if exp6_results:
            save_exp6(exp6_results)
            all_results['exp6'] = exp6_results
        print(f"  [EXP 6 done in {time.time()-t0:.1f}s]")
    except Exception as e:
        print(f"  [EXP 6 ERROR]: {e}")
        if verbose:
            traceback.print_exc()

    # ── Write RESULTS.md ──────────────────────────────────────────────────────
    print("\n[Writing RESULTS.md]")
    try:
        write_results_md(all_results, assets, horizons)
    except Exception as e:
        print(f"  [RESULTS.md ERROR]: {e}")
        traceback.print_exc()

    print(f"\n{'='*70}")
    print("All experiments complete. Results saved to results/")
    print(f"{'='*70}\n")

    return all_results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run all TSFMs vs Econometrics experiments')
    parser.add_argument('--quick', action='store_true',
                        help='Quick run: 5 assets, h=1 only, window=300')
    parser.add_argument('--full', action='store_true',
                        help='Full run: all 50 assets, all horizons')
    parser.add_argument('--n-assets', type=int, default=None,
                        help='Number of assets to use (from ALL_ASSETS list)')
    parser.add_argument('--horizons', nargs='+', type=int, default=[1, 5, 22])
    parser.add_argument('--window', type=int, default=1000)
    parser.add_argument('--mcs-B', type=int, default=500,
                        help='Bootstrap replications for MCS (paper uses 10000)')
    parser.add_argument('--step', type=int, default=None,
                        help='Stride between forecast origins (overrides mode default)')
    parser.add_argument('--bic-cache-steps', type=int, default=None,
                        help='BIC re-estimation frequency (overrides mode default)')
    args = parser.parse_args()

    if args.quick:
        assets = EQUITIES[:5] + FX_PAIRS[:1]
        horizons = [1]
        window = 300
    elif args.full:
        assets = ALL_ASSETS
        horizons = args.horizons
        window = args.window
    elif args.n_assets:
        assets = ALL_ASSETS[:args.n_assets]
        horizons = args.horizons
        window = args.window
    else:
        # Default: moderate size for reasonable runtime
        assets = EQUITIES[:10] + FX_PAIRS[:2] + FUTURES[:2]
        horizons = args.horizons
        window = args.window

    # Speed parameters: step strides the rolling window (evaluate every Nth origin),
    # bic_cache_steps re-runs BIC order search only once per N fits.
    if args.quick:
        step, bic_cache_steps = 25, 100
    elif args.full:
        step, bic_cache_steps = 5, 20
    else:
        step, bic_cache_steps = 10, 40

    # Allow explicit CLI overrides
    if args.step is not None:
        step = args.step
    if args.bic_cache_steps is not None:
        bic_cache_steps = args.bic_cache_steps

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        results = run_all(
            assets=assets,
            horizons=horizons,
            window=window,
            mcs_B=args.mcs_B,
            verbose=True,
            step=step,
            bic_cache_steps=bic_cache_steps,
        )
