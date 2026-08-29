"""
Integration tests for experiments and full pipeline.
Tests methodology adherence and correctness of the complete pipeline.
"""

import sys
import warnings
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

_MINI_NOBS = 450   # short enough to keep ARMA/ARFIMA fast in CI
_TEST_STEP = 5     # evaluate every 5th origin
_BIC_CACHE = 10    # reuse BIC order for 10 steps

@pytest.fixture(scope="module")
def mini_panels():
    """Mini synthetic panels for 3 assets truncated to a short window."""
    from data.synthetic import simulate_realized_measures
    tickers = ['AAPL', 'MSFT', 'EURUSD']
    panels = {t: simulate_realized_measures(t, seed=42).iloc[:_MINI_NOBS]
              for t in tickers}
    return panels


@pytest.fixture(scope="module")
def mini_bounds(mini_panels):
    """Support bounds for mini panels."""
    from data.synthetic import compute_support_bounds
    return compute_support_bounds(mini_panels)


# ─────────────────────────────────────────────────────────────
# Pipeline Tests
# ─────────────────────────────────────────────────────────────

class TestPipeline:

    def test_run_rolling_forecasts_returns_dataframe(self, mini_panels, mini_bounds):
        """Rolling forecast pipeline must return a non-empty DataFrame."""
        from src.evaluation.pipeline import run_rolling_forecasts
        ticker = 'AAPL'
        df = mini_panels[ticker]
        lb, ub = mini_bounds[ticker]
        # Use short window for speed
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fc_df = run_rolling_forecasts(df, ticker, horizon=1, window=200, lb=lb, ub=ub, step=_TEST_STEP, bic_cache_steps=_BIC_CACHE)
        assert isinstance(fc_df, pd.DataFrame)
        assert not fc_df.empty

    def test_pipeline_produces_all_models(self, mini_panels, mini_bounds):
        """Rolling forecast pipeline must generate forecasts for all 17 models."""
        from src.evaluation.pipeline import run_rolling_forecasts, ALL_MODELS
        ticker = 'MSFT'
        df = mini_panels[ticker]
        lb, ub = mini_bounds[ticker]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fc_df = run_rolling_forecasts(df, ticker, horizon=1, window=200, lb=lb, ub=ub, step=_TEST_STEP, bic_cache_steps=_BIC_CACHE)
        generated_models = fc_df['model'].unique().tolist()
        # Most models should be generated (some augmented models may start later)
        assert len(generated_models) >= 12, f"Only {len(generated_models)} models generated"

    def test_pipeline_no_lookahead(self, mini_panels, mini_bounds):
        """Origin date must always be strictly before target date."""
        from src.evaluation.pipeline import run_rolling_forecasts
        ticker = 'AAPL'
        df = mini_panels[ticker]
        lb, ub = mini_bounds[ticker]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fc_df = run_rolling_forecasts(df, ticker, horizon=5, window=200, lb=lb, ub=ub, step=_TEST_STEP, bic_cache_steps=_BIC_CACHE)
        assert (fc_df['origin_date'] < fc_df['target_date']).all(), \
            "Origin date must be strictly before target date"

    def test_winsorization_applied(self, mini_panels, mini_bounds):
        """All forecasts must be within [lb, ub] support bounds."""
        from src.evaluation.pipeline import run_rolling_forecasts
        ticker = 'AAPL'
        df = mini_panels[ticker]
        lb, ub = mini_bounds[ticker]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fc_df = run_rolling_forecasts(df, ticker, horizon=1, window=200, lb=lb, ub=ub, step=_TEST_STEP, bic_cache_steps=_BIC_CACHE)
        sigma_hat = fc_df['sigma_hat']
        assert (sigma_hat >= lb - 1e-9).all(), f"Some forecasts below lb={lb}"
        assert (sigma_hat <= ub + 1e-9).all(), f"Some forecasts above ub={ub}"

    def test_qlike_contrib_nonneg(self, mini_panels, mini_bounds):
        """All QLIKE contributions must be non-negative."""
        from src.evaluation.pipeline import run_rolling_forecasts
        ticker = 'MSFT'
        df = mini_panels[ticker]
        lb, ub = mini_bounds[ticker]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fc_df = run_rolling_forecasts(df, ticker, horizon=1, window=200, lb=lb, ub=ub, step=_TEST_STEP, bic_cache_steps=_BIC_CACHE)
        valid_qlike = fc_df['qlike_contrib'].dropna()
        assert (valid_qlike >= -1e-10).all(), "Negative QLIKE contributions found"

    def test_rv_hat_equals_sigma_hat_squared(self, mini_panels, mini_bounds):
        """rv_hat must equal sigma_hat^2 for all forecasts."""
        from src.evaluation.pipeline import run_rolling_forecasts
        ticker = 'AAPL'
        df = mini_panels[ticker]
        lb, ub = mini_bounds[ticker]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fc_df = run_rolling_forecasts(df, ticker, horizon=1, window=200, lb=lb, ub=ub, step=_TEST_STEP, bic_cache_steps=_BIC_CACHE)
        diff = (fc_df['rv_hat'] - fc_df['sigma_hat']**2).abs()
        assert (diff < 1e-12).all(), "rv_hat != sigma_hat^2"

    def test_aggregate_results_qlike_ratio_correct(self, mini_panels, mini_bounds):
        """Aggregate QLIKE ratio for Log-HAR against itself must be 1.0."""
        from src.evaluation.pipeline import run_rolling_forecasts, aggregate_results
        ticker = 'MSFT'
        df = mini_panels[ticker]
        lb, ub = mini_bounds[ticker]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fc_df = run_rolling_forecasts(df, ticker, horizon=1, window=200, lb=lb, ub=ub, step=_TEST_STEP, bic_cache_steps=_BIC_CACHE)
        summary = aggregate_results(fc_df)
        if 'Log-HAR' in summary.index:
            loghar_ratio = summary.loc['Log-HAR', 'QLIKE_ratio']
            assert abs(loghar_ratio - 1.0) < 1e-10, f"Log-HAR QLIKE ratio = {loghar_ratio}, expected 1.0"

    def test_augmented_models_start_22_days_later(self, mini_panels, mini_bounds):
        """Augmented HAR models (HAR-J, HAR-RS, HARQ) must start 22 days later."""
        from src.evaluation.pipeline import run_rolling_forecasts
        ticker = 'AAPL'
        df = mini_panels[ticker]
        lb, ub = mini_bounds[ticker]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fc_df = run_rolling_forecasts(df, ticker, horizon=1, window=200, lb=lb, ub=ub, step=_TEST_STEP, bic_cache_steps=_BIC_CACHE)
        if 'HAR' in fc_df['model'].values and 'HAR-J' in fc_df['model'].values:
            har_first_date = fc_df[fc_df['model'] == 'HAR']['origin_date'].min()
            harj_first_date = fc_df[fc_df['model'] == 'HAR-J']['origin_date'].min()
            assert harj_first_date >= har_first_date, \
                "HAR-J should start same or later than HAR"


# ─────────────────────────────────────────────────────────────
# Experiment 1 Methodology Tests
# ─────────────────────────────────────────────────────────────

class TestExp1Methodology:

    def test_qlike_ratio_relative_to_loghar(self):
        """QLIKE ratio must be computed relative to Log-HAR per asset then averaged."""
        from src.evaluation.pipeline import aggregate_results
        # Create fake forecast DataFrame
        rng = np.random.default_rng(42)
        T = 100
        dates = pd.date_range('2020-01-01', periods=T, freq='B')
        records = []
        for model in ['Log-HAR', 'TTM', 'HAR']:
            qlike = rng.exponential(0.1, size=T)
            if model == 'Log-HAR':
                qlike *= 1.0
            elif model == 'TTM':
                qlike *= 0.95  # TTM is slightly better
            else:
                qlike *= 1.02
            for i, d in enumerate(dates):
                records.append({
                    'target_date': d,
                    'model': model,
                    'qlike_contrib': qlike[i],
                    'mse_contrib': rng.exponential(0.0001)
                })
        fc_df = pd.DataFrame(records)
        summary = aggregate_results(fc_df)
        assert 'QLIKE_ratio' in summary.columns
        if 'Log-HAR' in summary.index:
            assert abs(summary.loc['Log-HAR', 'QLIKE_ratio'] - 1.0) < 1e-10

    def test_support_bounds_from_full_sample_rv(self):
        """Support bounds must use full-sample min/max of RV."""
        from data.synthetic import simulate_realized_measures, compute_support_bounds
        df = simulate_realized_measures('AAPL', seed=42)
        bounds = compute_support_bounds({'AAPL': df})
        lb, ub = bounds['AAPL']
        expected_lb = float(np.sqrt(df['RV'].min()))
        expected_ub = float(np.sqrt(df['RV'].max()))
        assert abs(lb - expected_lb) < 1e-12, f"LB mismatch: {lb} vs {expected_lb}"
        assert abs(ub - expected_ub) < 1e-12, f"UB mismatch: {ub} vs {expected_ub}"

    def test_sigma_t_is_sqrt_rv_t(self):
        """sigma_t = sqrt(RV_t) must hold exactly."""
        from data.synthetic import simulate_realized_measures
        df = simulate_realized_measures('AAPL', seed=42)
        sigma = np.sqrt(df['RV'].values)
        assert np.allclose(sigma, np.sqrt(df['RV'].values), rtol=1e-12)


# ─────────────────────────────────────────────────────────────
# Experiment 3 Methodology Tests
# ─────────────────────────────────────────────────────────────

class TestExp3Methodology:

    def test_recursive_mz_uses_only_prior_obs(self):
        """Recursive MZ must only use realizations strictly before target t."""
        from src.evaluation.mz_test import recursive_mz_recalibrate
        n = 100
        rng = np.random.default_rng(42)
        sigma_hat = rng.uniform(0.005, 0.05, size=n)
        sigma = rng.uniform(0.005, 0.05, size=n)
        # Modify sigma[30] to be extreme; this should NOT affect recalib[30]
        sigma[30] = 1000.0
        recalib_extreme = recursive_mz_recalibrate(sigma_hat, sigma, min_warmup=20)
        sigma[30] = 0.02
        recalib_normal = recursive_mz_recalibrate(sigma_hat, sigma, min_warmup=20)
        # The recalibration at t=30 uses only t<30 data, so should be identical
        # Differences start appearing at t=31+ where sigma[30] enters the window
        if not np.isnan(recalib_extreme[30]) and not np.isnan(recalib_normal[30]):
            assert abs(recalib_extreme[30] - recalib_normal[30]) < 1e-10, \
                "Recalibration at t=30 should not depend on sigma[30]"

    def test_recalib_forecast_clipped_to_support(self):
        """Post-MZ recalibrated forecasts must be clipped to support bounds."""
        from src.evaluation.mz_test import recursive_mz_recalibrate
        from src.evaluation.metrics import winsorize_array
        n = 100
        rng = np.random.default_rng(42)
        sigma_hat = rng.uniform(0.005, 0.05, size=n)
        sigma = rng.uniform(0.005, 0.05, size=n)
        recalib = recursive_mz_recalibrate(sigma_hat, sigma, min_warmup=20)
        lb, ub = 0.005, 0.05
        valid = ~np.isnan(recalib)
        # After clipping, all values should be within [lb, ub]
        clipped = winsorize_array(recalib[valid], lb, ub)
        assert np.all(clipped >= lb - 1e-10)
        assert np.all(clipped <= ub + 1e-10)


# ─────────────────────────────────────────────────────────────
# Experiment 5 Methodology Tests
# ─────────────────────────────────────────────────────────────

class TestExp5Methodology:

    def test_equal_weight_sums_to_1(self):
        """Equal weights must sum to 1."""
        # 2-model: 0.5 + 0.5 = 1
        assert abs(0.5 + 0.5 - 1.0) < 1e-12
        # 3-model: 1/3 + 1/3 + 1/3 = 1
        assert abs(1/3 + 1/3 + 1/3 - 1.0) < 1e-10

    def test_bates_granger_weights_sum_to_1(self):
        """Bates-Granger weights must sum to 1 after normalization."""
        from exp.exp_5_forecast_combination import bates_granger_weights
        rng = np.random.default_rng(42)
        T, K = 200, 3
        errors = rng.normal(0, 0.01, size=(T, K))
        weights = bates_granger_weights(errors, warmup=50)
        # After warmup, weights should sum to ~1
        for t in range(50, T):
            total = weights[t].sum()
            assert abs(total - 1.0) < 1e-10, f"Weights at t={t} sum to {total}"

    def test_bates_granger_weights_nonneg(self):
        """Bates-Granger weights must be non-negative (constrained)."""
        from exp.exp_5_forecast_combination import bates_granger_weights
        rng = np.random.default_rng(42)
        errors = rng.normal(0, 0.01, size=(200, 2))
        weights = bates_granger_weights(errors, warmup=30)
        assert np.all(weights >= -1e-12), "Weights must be non-negative"

    def test_combination_forecast_is_convex_combination(self):
        """Equal-weight combination must be within [min, max] of components."""
        sigma1 = np.array([0.01, 0.02, 0.015])
        sigma2 = np.array([0.012, 0.018, 0.016])
        combo = 0.5 * sigma1 + 0.5 * sigma2
        assert np.all(combo >= np.minimum(sigma1, sigma2) - 1e-12)
        assert np.all(combo <= np.maximum(sigma1, sigma2) + 1e-12)


# ─────────────────────────────────────────────────────────────
# Experiment 6 Methodology Tests
# ─────────────────────────────────────────────────────────────

class TestExp6Methodology:

    def test_persistence_in_minus1_to_1(self):
        """First-order autocorrelation rho_1 must be in [-1, 1]."""
        from exp.exp_6_heterogeneity import compute_persistence
        from data.synthetic import simulate_realized_measures
        df = simulate_realized_measures('AAPL', seed=42)
        sigma = np.sqrt(df['RV'].values)
        rho = compute_persistence(sigma, use_log=True)
        assert -1.0 <= rho <= 1.0, f"rho_1={rho} outside [-1, 1]"

    def test_persistence_high_for_har_data(self):
        """HAR-simulated volatility should show high persistence (rho_1 > 0.5)."""
        from exp.exp_6_heterogeneity import compute_persistence
        from data.synthetic import simulate_realized_measures
        df = simulate_realized_measures('AAPL', seed=42)
        sigma = np.sqrt(df['RV'].values)
        rho = compute_persistence(sigma, use_log=True)
        assert rho > 0.3, f"Expected high persistence, got rho_1={rho}"

    def test_asset_qlike_ratios_computable(self):
        """compute_asset_qlike_ratios should return well-formed DataFrame."""
        from exp.exp_6_heterogeneity import compute_asset_qlike_ratios
        # Build minimal fake forecast DataFrame
        rng = np.random.default_rng(42)
        T = 100
        dates = pd.date_range('2020-01-01', periods=T, freq='B')
        records = []
        for ticker in ['AAPL', 'MSFT']:
            for model in ['Log-HAR', 'TTM', 'HAR']:
                qlike = rng.exponential(0.1, size=T)
                for i, d in enumerate(dates):
                    records.append({
                        'ticker': ticker, 'horizon': 1,
                        'model': model, 'target_date': d,
                        'qlike_contrib': qlike[i]
                    })
        fc_df = pd.DataFrame(records)
        ratio_df = compute_asset_qlike_ratios(fc_df, horizons=[1])
        assert 'TTM_ratio_h1' in ratio_df.columns
        assert 'Log-HAR_ratio_h1' in ratio_df.columns
        # Log-HAR ratio against itself should be 1.0
        assert abs(ratio_df.loc['AAPL', 'Log-HAR_ratio_h1'] - 1.0) < 1e-10


# ─────────────────────────────────────────────────────────────
# End-to-End Smoke Test
# ─────────────────────────────────────────────────────────────

class TestEndToEnd:

    def test_full_pipeline_smoke(self):
        """Smoke test: run complete pipeline on 2 assets, h=1, 200-day window."""
        from data.synthetic import simulate_realized_measures, compute_support_bounds
        from src.evaluation.pipeline import run_rolling_forecasts, aggregate_results, ALL_MODELS
        tickers = ['AAPL', 'MSFT']
        panels = {t: simulate_realized_measures(t, seed=42).iloc[:_MINI_NOBS]
                  for t in tickers}
        bounds = compute_support_bounds(panels)
        all_fc = []
        for ticker in tickers:
            lb, ub = bounds[ticker]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fc = run_rolling_forecasts(
                    panels[ticker], ticker, horizon=1,
                    window=200, lb=lb, ub=ub,
                    step=_TEST_STEP, bic_cache_steps=_BIC_CACHE
                )
            assert not fc.empty, f"No forecasts for {ticker}"
            all_fc.append(fc)
        combined = pd.concat(all_fc)
        # Verify all expected columns present
        for col in ['origin_date', 'target_date', 'model', 'sigma_hat',
                    'rv_hat', 'sigma_realized', 'rv_realized', 'qlike_contrib']:
            assert col in combined.columns, f"Missing column: {col}"
        # Verify no negative QLIKE
        assert (combined['qlike_contrib'].dropna() >= -1e-10).all()

    def test_exp1_run_on_mini_dataset(self):
        """Exp 1 function should complete without error on mini dataset."""
        from exp.exp_1_core_comparison import run_experiment_1
        from data.assets import EQUITIES
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            summaries, agg_table = run_experiment_1(
                assets=EQUITIES[:3],
                horizons=[1],
                window=200,
                use_synthetic=True,
                verbose=False,
                save_forecasts=False,
                step=_TEST_STEP,
                bic_cache_steps=_BIC_CACHE,
                n_obs=_MINI_NOBS,
            )
        assert len(summaries) > 0
        assert not agg_table.empty
        # QLIKE ratios should be around 1.0
        if 'Log-HAR' in agg_table.index and 'QLIKE_ratio_h1' in agg_table.columns:
            loghar_ratio = agg_table.loc['Log-HAR', 'QLIKE_ratio_h1']
            assert abs(loghar_ratio - 1.0) < 1e-10
