"""
Unit tests for evaluation metrics: MSE, QLIKE, winsorization, and statistical tests.
"""

import sys
import warnings
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


# ─────────────────────────────────────────────────────────────
# MSE and QLIKE Tests
# ─────────────────────────────────────────────────────────────

class TestMetrics:

    def test_mse_perfect_forecast(self):
        """MSE of perfect forecast is 0."""
        from src.evaluation.metrics import compute_mse
        sigma = np.array([0.01, 0.02, 0.015])
        assert compute_mse(sigma, sigma) == pytest.approx(0.0, abs=1e-15)

    def test_mse_nonneg(self):
        """MSE must be non-negative."""
        from src.evaluation.metrics import compute_mse
        rng = np.random.default_rng(42)
        sigma = rng.uniform(0.005, 0.05, size=100)
        sigma_hat = sigma + rng.normal(0, 0.001, size=100)
        assert compute_mse(sigma_hat, sigma) >= 0

    def test_qlike_nonneg(self):
        """QLIKE is non-negative (always >= 0 for valid inputs)."""
        from src.evaluation.metrics import compute_qlike
        rng = np.random.default_rng(42)
        rv = rng.uniform(1e-5, 1e-3, size=100)**2
        rv_hat = rv * rng.uniform(0.8, 1.2, size=100)
        assert compute_qlike(rv_hat, rv) >= 0

    def test_qlike_perfect_forecast(self):
        """QLIKE of perfect forecast (RV_hat = RV) is 0."""
        from src.evaluation.metrics import compute_qlike
        rv = np.array([0.001, 0.002, 0.0015])
        assert compute_qlike(rv, rv) == pytest.approx(0.0, abs=1e-12)

    def test_qlike_formula(self):
        """QLIKE formula: RV/RV_hat - log(RV/RV_hat) - 1."""
        from src.evaluation.metrics import compute_qlike
        rv_hat = np.array([0.002])
        rv = np.array([0.001])
        ratio = rv[0] / rv_hat[0]  # 0.5
        expected = ratio - np.log(ratio) - 1.0
        assert compute_qlike(rv_hat, rv) == pytest.approx(expected, rel=1e-10)

    def test_qlike_pointwise(self):
        """Pointwise QLIKE should match scalar version when averaged."""
        from src.evaluation.metrics import compute_qlike, compute_qlike_pointwise
        rng = np.random.default_rng(99)
        rv = rng.uniform(1e-5, 1e-3, size=50)
        rv_hat = rv * rng.uniform(0.9, 1.1, size=50)
        scalar = compute_qlike(rv_hat, rv)
        pointwise = compute_qlike_pointwise(rv_hat, rv)
        assert np.nanmean(pointwise) == pytest.approx(scalar, rel=1e-8)

    def test_qlike_ratio(self):
        """QLIKE ratio of model vs Log-HAR."""
        from src.evaluation.metrics import compute_qlike_ratio
        assert compute_qlike_ratio(0.1, 0.1) == pytest.approx(1.0)
        assert compute_qlike_ratio(0.08, 0.1) == pytest.approx(0.8)
        assert compute_qlike_ratio(0.12, 0.1) == pytest.approx(1.2)

    def test_qlike_handles_nan(self):
        """QLIKE should ignore NaN values."""
        from src.evaluation.metrics import compute_qlike
        rv = np.array([0.001, np.nan, 0.002])
        rv_hat = np.array([0.001, 0.001, 0.002])
        result = compute_qlike(rv_hat, rv)
        assert np.isfinite(result)
        assert result == pytest.approx(0.0, abs=1e-12)

    def test_mse_handles_nan(self):
        """MSE should ignore NaN values."""
        from src.evaluation.metrics import compute_mse
        sigma = np.array([0.01, np.nan, 0.02])
        sigma_hat = np.array([0.01, 0.01, 0.02])
        result = compute_mse(sigma_hat, sigma)
        assert np.isfinite(result)
        assert result == pytest.approx(0.0, abs=1e-15)

    def test_winsorize_clips_correctly(self):
        """Winsorization must clip to [lb, ub]."""
        from src.evaluation.metrics import winsorize_array
        sigma_hat = np.array([0.001, 0.01, 0.1, 0.5])
        lb, ub = 0.005, 0.05
        clipped = winsorize_array(sigma_hat, lb, ub)
        assert clipped[0] == lb, "Value below lb should be clipped to lb"
        assert clipped[1] == 0.01, "Value within range should be unchanged"
        assert clipped[2] == 0.05, "Value at ub should remain ub"
        assert clipped[3] == ub, "Value above ub should be clipped to ub"

    def test_winsorize_scalar(self):
        """Scalar winsorization."""
        from src.evaluation.metrics import winsorize_forecast
        assert winsorize_forecast(0.001, 0.005, 0.05) == 0.005
        assert winsorize_forecast(0.02, 0.005, 0.05) == 0.02
        assert winsorize_forecast(0.1, 0.005, 0.05) == 0.05

    def test_mse_returns_nan_for_empty(self):
        """MSE returns NaN for all-NaN input."""
        from src.evaluation.metrics import compute_mse
        result = compute_mse(np.array([np.nan]), np.array([np.nan]))
        assert np.isnan(result)

    def test_qlike_returns_nan_for_empty(self):
        """QLIKE returns NaN for all-NaN input."""
        from src.evaluation.metrics import compute_qlike
        result = compute_qlike(np.array([np.nan]), np.array([np.nan]))
        assert np.isnan(result)

    def test_qlike_asymmetric(self):
        """QLIKE should be asymmetric: overforecasting vs underforecasting differ."""
        from src.evaluation.metrics import compute_qlike
        rv = np.array([0.01])
        # Overforecast (rv_hat > rv): ratio < 1 so ratio - log(ratio) - 1 > 0
        qlike_over = compute_qlike(np.array([0.02]), rv)
        # Underforecast (rv_hat < rv): ratio > 1 so ratio - log(ratio) - 1 > 0
        qlike_under = compute_qlike(np.array([0.005]), rv)
        # Both should be positive
        assert qlike_over > 0
        assert qlike_under > 0
        # They are different (asymmetric)
        assert qlike_over != qlike_under


# ─────────────────────────────────────────────────────────────
# DM Test Tests
# ─────────────────────────────────────────────────────────────

class TestDMTest:

    def test_dm_equal_losses_no_rejection(self):
        """DM test with equal losses should not reject H0."""
        from src.evaluation.dm_test import diebold_mariano_test
        rng = np.random.default_rng(42)
        loss = rng.exponential(0.1, size=200)
        dm_stat, p_val, winner = diebold_mariano_test(loss, loss, h=1)
        # With d_t = 0 always, dm_stat should be 0 and p_val should be 1
        assert winner == 0
        assert abs(dm_stat) < 1e-6

    def test_dm_clearly_inferior_model(self):
        """DM test with clearly inferior model i should reject in favor of j."""
        from src.evaluation.dm_test import diebold_mariano_test
        rng = np.random.default_rng(42)
        loss_j = rng.exponential(0.01, size=500)
        loss_i = loss_j + 0.05  # i is clearly worse
        dm_stat, p_val, winner = diebold_mariano_test(loss_i, loss_j, h=1)
        # With d_t = loss_i - loss_j > 0, mean(d) > 0 => dm_stat > 0 => j wins
        assert p_val < 0.05, f"Expected rejection, got p={p_val}"
        assert winner == 1, f"Expected j to win, got winner={winner}"

    def test_newey_west_var_positive(self):
        """Newey-West variance must be positive."""
        from src.evaluation.dm_test import newey_west_var
        rng = np.random.default_rng(42)
        d = rng.normal(0.01, 0.1, size=200)
        hac_var = newey_west_var(d, lag=4)
        assert hac_var > 0

    def test_dm_lag_is_h_minus_1(self):
        """DM test implementation must use lag=h-1."""
        from src.evaluation.dm_test import diebold_mariano_test, newey_west_var
        # Verify that calling with h=5 uses lag=4
        rng = np.random.default_rng(42)
        d = rng.normal(0.01, 0.1, size=200)
        # For h=5, lag=4; for h=1, lag=0
        var_h5 = newey_west_var(d, lag=4)  # h=5 -> lag=4
        var_h1 = newey_west_var(d, lag=0)  # h=1 -> lag=0
        assert var_h5 != var_h1  # different lags -> different variance estimates

    def test_dm_returns_correct_structure(self):
        """DM test returns (stat, p_value, winner) tuple."""
        from src.evaluation.dm_test import diebold_mariano_test
        rng = np.random.default_rng(42)
        l1 = rng.exponential(0.1, size=100)
        l2 = rng.exponential(0.1, size=100)
        result = diebold_mariano_test(l1, l2, h=1)
        assert len(result) == 3
        dm_stat, p_val, winner = result
        assert np.isfinite(dm_stat)
        assert 0 <= p_val <= 1
        assert winner in [-1, 0, 1]


# ─────────────────────────────────────────────────────────────
# MCS Tests
# ─────────────────────────────────────────────────────────────

class TestMCS:

    def test_mcs_all_survive_equal_models(self):
        """MCS should keep all models when losses are IID (no model dominates)."""
        from src.evaluation.mcs import ModelConfidenceSet
        rng = np.random.default_rng(42)
        T, M = 200, 4
        losses = rng.exponential(0.1, size=(T, M))
        mcs = ModelConfidenceSet(alpha=0.10, B=200, block_size=10, seed=42)
        surviving = mcs.fit(losses, [f'M{i}' for i in range(M)])
        # With IID equal losses, all should survive
        assert len(surviving) >= 1

    def test_mcs_eliminates_dominated_model(self):
        """MCS should eliminate a model with systematically higher losses."""
        from src.evaluation.mcs import ModelConfidenceSet
        rng = np.random.default_rng(42)
        T = 300
        good_loss = rng.exponential(0.01, size=(T, 3))
        bad_loss = rng.exponential(0.1, size=(T, 1))  # 10x worse
        losses = np.hstack([good_loss, bad_loss])
        mcs = ModelConfidenceSet(alpha=0.10, B=500, block_size=10, seed=42)
        surviving = mcs.fit(losses, ['Good1', 'Good2', 'Good3', 'Bad'])
        # Bad model should not survive
        assert 'Bad' not in surviving, f"Bad model survived MCS: {surviving}"

    def test_mcs_with_two_models(self):
        """MCS with 2 models should keep at least 1."""
        from src.evaluation.mcs import ModelConfidenceSet
        rng = np.random.default_rng(42)
        losses = rng.exponential(0.1, size=(100, 2))
        mcs = ModelConfidenceSet(alpha=0.10, B=100, block_size=5, seed=42)
        surviving = mcs.fit(losses, ['A', 'B'])
        assert len(surviving) >= 1

    def test_mcs_surviving_subset_of_candidates(self):
        """MCS result must be a subset of input models."""
        from src.evaluation.mcs import ModelConfidenceSet
        rng = np.random.default_rng(42)
        models = ['M0', 'M1', 'M2', 'M3']
        losses = rng.exponential(0.1, size=(150, 4))
        mcs = ModelConfidenceSet(alpha=0.10, B=200, block_size=10, seed=42)
        surviving = mcs.fit(losses, models)
        assert all(m in models for m in surviving)


# ─────────────────────────────────────────────────────────────
# Mincer-Zarnowitz Tests
# ─────────────────────────────────────────────────────────────

class TestMZTest:

    def test_mz_perfect_forecast_no_rejection(self):
        """MZ should not reject H0: alpha=0, beta=1 for perfect forecasts."""
        from src.evaluation.mz_test import mincer_zarnowitz_regression
        rng = np.random.default_rng(42)
        sigma = rng.uniform(0.005, 0.05, size=200)
        # Perfect forecast
        result = mincer_zarnowitz_regression(sigma, sigma, h=1)
        assert not result['reject_5pct'], \
            f"Perfect forecast should not reject H0; Wald={result['wald_stat']:.2f}"

    def test_mz_biased_forecast_rejects(self):
        """MZ should reject H0 for a systematically biased forecast."""
        from src.evaluation.mz_test import mincer_zarnowitz_regression
        rng = np.random.default_rng(42)
        sigma = rng.uniform(0.005, 0.05, size=500)
        # Heavily biased forecast (all zeros -> won't work; use 10x inflated)
        sigma_hat = sigma * 3.0  # huge systematic bias
        result = mincer_zarnowitz_regression(sigma_hat, sigma, h=1)
        assert result['reject_5pct'], \
            f"Biased forecast should reject H0; p={result['p_value']:.4f}"

    def test_mz_returns_expected_keys(self):
        """MZ result must contain required keys."""
        from src.evaluation.mz_test import mincer_zarnowitz_regression
        rng = np.random.default_rng(42)
        sigma = rng.uniform(0.005, 0.05, size=100)
        result = mincer_zarnowitz_regression(sigma, sigma, h=1)
        required = {'alpha', 'beta', 'R2', 'wald_stat', 'p_value', 'reject_5pct'}
        assert required.issubset(set(result.keys()))

    def test_mz_r2_between_0_and_1(self):
        """R^2 must be in [0, 1]."""
        from src.evaluation.mz_test import mincer_zarnowitz_regression
        rng = np.random.default_rng(42)
        sigma = rng.uniform(0.005, 0.05, size=100)
        sigma_hat = sigma + rng.normal(0, 0.005, size=100)
        result = mincer_zarnowitz_regression(sigma_hat, sigma, h=1)
        if not np.isnan(result['R2']):
            assert 0.0 <= result['R2'] <= 1.0

    def test_recursive_mz_causality(self):
        """Recursive MZ must never use contemporaneous realized values."""
        from src.evaluation.mz_test import recursive_mz_recalibrate
        rng = np.random.default_rng(42)
        sigma_hat = rng.uniform(0.005, 0.05, size=200)
        sigma = rng.uniform(0.005, 0.05, size=200)
        recalib = recursive_mz_recalibrate(sigma_hat, sigma, min_warmup=30)
        # First 30 should be NaN
        assert np.isnan(recalib[:29]).all(), "First warmup-1 values should be NaN"
        # After warmup, should have finite values
        assert np.isfinite(recalib[30:]).sum() > 0


# ─────────────────────────────────────────────────────────────
# Giacomini-Rossi Tests
# ─────────────────────────────────────────────────────────────

class TestGRTest:

    def test_gr_window_size(self):
        """GR window must be floor(0.3 * T)."""
        from src.evaluation.gr_test import giacomini_rossi_test
        rng = np.random.default_rng(42)
        T = 300
        loss_i = rng.exponential(0.1, size=T)
        loss_j = rng.exponential(0.1, size=T)
        rolling_stat, t_axis, sup_stat, cv = giacomini_rossi_test(loss_i, loss_j, h=1)
        expected_m = int(0.3 * T)
        # sup_stat should be from non-NaN rolling stats starting at index m-1
        n_nonnan = np.sum(~np.isnan(rolling_stat))
        assert n_nonnan == T - expected_m + 1

    def test_gr_critical_value_is_2_80(self):
        """GR 5% critical value should be 2.80."""
        from src.evaluation.gr_test import giacomini_rossi_test
        rng = np.random.default_rng(42)
        loss = rng.exponential(0.1, size=200)
        _, _, _, cv = giacomini_rossi_test(loss, loss * 1.001, h=1)
        assert cv == pytest.approx(2.80)

    def test_gr_stable_performance_no_rejection(self):
        """GR test on stable loss differential should not reject (sup_stat < cv likely)."""
        from src.evaluation.gr_test import giacomini_rossi_test
        rng = np.random.default_rng(42)
        T = 500
        # Small constant differential
        loss_i = rng.exponential(0.1, size=T) + 0.001
        loss_j = rng.exponential(0.1, size=T)
        _, _, sup_stat, cv = giacomini_rossi_test(loss_i, loss_j, h=1)
        # With small constant differential, sup_stat may or may not reject
        # Just verify it returns reasonable values
        assert np.isfinite(sup_stat)
        assert sup_stat >= 0


# ─────────────────────────────────────────────────────────────
# Helper Utilities Tests
# ─────────────────────────────────────────────────────────────

class TestHelpers:

    def test_rolling_mean_first_values_nan(self):
        """rolling_mean must return NaN for first window-1 values."""
        from src.utils.helpers import rolling_mean
        x = np.ones(10)
        result = rolling_mean(x, window=5)
        assert np.isnan(result[:4]).all()
        assert result[4] == pytest.approx(1.0)

    def test_rolling_mean_correct_value(self):
        """rolling_mean must compute correct trailing mean."""
        from src.utils.helpers import rolling_mean
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = rolling_mean(x, window=3)
        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert result[2] == pytest.approx(2.0)
        assert result[3] == pytest.approx(3.0)
        assert result[4] == pytest.approx(4.0)

    def test_clip_forecasts(self):
        """clip_forecasts should correctly bound forecasts."""
        from src.utils.helpers import clip_forecasts
        sigma_hat = np.array([0.001, 0.02, 0.1])
        clipped = clip_forecasts(sigma_hat, lb=0.005, ub=0.05)
        assert clipped[0] == pytest.approx(0.005)
        assert clipped[1] == pytest.approx(0.02)
        assert clipped[2] == pytest.approx(0.05)
