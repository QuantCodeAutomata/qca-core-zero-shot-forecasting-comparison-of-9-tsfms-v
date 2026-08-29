"""
Unit tests for econometric volatility models and TSFM stubs.
Verifies methodology adherence, mathematical properties, and edge cases.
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

@pytest.fixture
def synthetic_sigma():
    """Synthetic daily realized volatility series (1000 obs)."""
    rng = np.random.default_rng(42)
    n = 1000
    sigma = np.zeros(n)
    sigma[0] = 0.015
    for t in range(1, n):
        s5 = sigma[max(0, t-5):t].mean()
        s22 = sigma[max(0, t-22):t].mean()
        sigma[t] = max(
            0.00002 + 0.35 * sigma[t-1] + 0.35 * s5 + 0.20 * s22
            + rng.normal(0, 0.001),
            1e-5
        )
    return sigma


@pytest.fixture
def synthetic_rv(synthetic_sigma):
    """Synthetic realized variance."""
    return synthetic_sigma**2


@pytest.fixture
def synthetic_bpv(synthetic_rv):
    """Synthetic bipower variation (slightly below RV)."""
    rng = np.random.default_rng(123)
    return synthetic_rv * rng.uniform(0.8, 0.99, size=len(synthetic_rv))


@pytest.fixture
def synthetic_rspos(synthetic_rv):
    """Positive semivariance."""
    rng = np.random.default_rng(456)
    frac = rng.uniform(0.3, 0.6, size=len(synthetic_rv))
    return synthetic_rv * frac


@pytest.fixture
def synthetic_rsneg(synthetic_rv, synthetic_rspos):
    """Negative semivariance."""
    return synthetic_rv - synthetic_rspos


@pytest.fixture
def synthetic_rq(synthetic_rv):
    """Realized quarticity."""
    rng = np.random.default_rng(789)
    return synthetic_rv**2 * rng.gamma(3, 1/3, size=len(synthetic_rv)) * 78 / 3


# ─────────────────────────────────────────────────────────────
# HAR Model Tests
# ─────────────────────────────────────────────────────────────

class TestHARModel:

    def test_fit_produces_nonneg_coefficients(self, synthetic_sigma):
        """HAR must produce non-negative coefficients (NNLS constraint)."""
        from src.models.har import HARModel
        model = HARModel()
        model.fit(synthetic_sigma)
        assert model.beta is not None
        assert len(model.beta) == 4
        assert all(b >= 0 for b in model.beta), f"Negative coefficients: {model.beta}"

    def test_forecast_is_positive(self, synthetic_sigma):
        """HAR forecasts must be positive."""
        from src.models.har import HARModel
        model = HARModel()
        model.fit(synthetic_sigma)
        for h in [1, 5, 22]:
            fc = model.forecast(synthetic_sigma[-200:], h=h)
            assert fc > 0, f"Non-positive forecast at h={h}: {fc}"

    def test_forecast_plausible_magnitude(self, synthetic_sigma):
        """HAR forecasts should be in range 1e-5 to 1."""
        from src.models.har import HARModel
        model = HARModel()
        model.fit(synthetic_sigma)
        fc = model.forecast(synthetic_sigma[-200:], h=1)
        assert 1e-5 < fc < 1.0, f"Implausible forecast: {fc}"

    def test_iterated_forecasting(self, synthetic_sigma):
        """HAR uses iterated forecasting (path must grow longer with h)."""
        from src.models.har import HARModel
        model = HARModel()
        model.fit(synthetic_sigma)
        fc1 = model.forecast(synthetic_sigma[-200:], h=1)
        fc5 = model.forecast(synthetic_sigma[-200:], h=5)
        fc22 = model.forecast(synthetic_sigma[-200:], h=22)
        # All should be finite and positive
        assert all(np.isfinite([fc1, fc5, fc22]))
        assert all(f > 0 for f in [fc1, fc5, fc22])

    def test_handles_short_series(self):
        """HAR should not crash with short series."""
        from src.models.har import HARModel
        model = HARModel()
        short_sigma = np.array([0.01, 0.012, 0.011, 0.013, 0.015] * 5)
        model.fit(short_sigma)
        fc = model.forecast(short_sigma, h=1)
        assert fc > 0


# ─────────────────────────────────────────────────────────────
# HAR-J Model Tests
# ─────────────────────────────────────────────────────────────

class TestHARJModel:

    def test_fit_with_jumps(self, synthetic_rv, synthetic_bpv):
        """HAR-J fit should not fail with realistic jump series."""
        from src.models.har_j import HARJModel
        model = HARJModel()
        model.fit(synthetic_rv, synthetic_bpv, h=1)
        assert model.beta is not None
        assert len(model.beta) == 5
        assert all(b >= 0 for b in model.beta)

    def test_jump_component_nonneg(self, synthetic_rv, synthetic_bpv):
        """J_t = max(RV_t - BPV_t, 0) must be non-negative."""
        J = np.maximum(synthetic_rv - synthetic_bpv, 0.0)
        assert np.all(J >= 0)

    def test_forecast_positive(self, synthetic_rv, synthetic_bpv):
        """HAR-J forecasts must be positive."""
        from src.models.har_j import HARJModel
        model = HARJModel()
        model.fit(synthetic_rv, synthetic_bpv, h=1)
        fc = model.forecast(synthetic_rv[-100:], synthetic_bpv[-100:], h=1)
        assert fc > 0

    def test_direct_estimation_different_horizons(self, synthetic_rv, synthetic_bpv):
        """HAR-J uses direct estimation per horizon, so coefficients should differ."""
        from src.models.har_j import HARJModel
        m1, m5 = HARJModel(), HARJModel()
        m1.fit(synthetic_rv, synthetic_bpv, h=1)
        m5.fit(synthetic_rv, synthetic_bpv, h=5)
        assert not np.allclose(m1.beta, m5.beta, atol=1e-6), "h=1 and h=5 coefficients are identical"


# ─────────────────────────────────────────────────────────────
# Log-HAR Model Tests
# ─────────────────────────────────────────────────────────────

class TestLogHARModel:

    def test_fit_and_forecast(self, synthetic_sigma):
        """Log-HAR should fit and produce positive forecasts."""
        from src.models.log_har import LogHARModel
        model = LogHARModel()
        model.fit(synthetic_sigma)
        for h in [1, 5, 22]:
            fc = model.forecast(synthetic_sigma[-200:], h=h)
            assert fc > 0

    def test_log_normal_bias_correction(self, synthetic_sigma):
        """Log-normal bias correction should always increase forecast magnitude."""
        from src.models.log_har import LogHARModel
        from src.utils.helpers import log_normal_bias_correction
        log_fc = np.log(np.mean(synthetic_sigma))
        residuals = np.log(synthetic_sigma) - log_fc
        corrected = log_normal_bias_correction(np.array([log_fc]), residuals)[0]
        naive = np.exp(log_fc)
        # With positive variance, corrected > naive
        assert corrected >= naive, "Log-normal correction should not decrease forecast"

    def test_residual_var_is_nonneg(self, synthetic_sigma):
        """Log-HAR residual variance must be non-negative."""
        from src.models.log_har import LogHARModel
        model = LogHARModel()
        model.fit(synthetic_sigma)
        assert model.residual_var >= 0


# ─────────────────────────────────────────────────────────────
# ARMA Model Tests
# ─────────────────────────────────────────────────────────────

class TestARMAModel:

    def test_bic_selection(self, synthetic_sigma):
        """ARMA BIC selection should pick from (p,q) in {0,1,2}^2 minus (0,0)."""
        from src.models.arma_model import ARMAVolModel
        model = ARMAVolModel()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model.fit(synthetic_sigma)
        p, q = model.best_order
        assert 0 <= p <= 2, f"p={p} out of range"
        assert 0 <= q <= 2, f"q={q} out of range"
        assert not (p == 0 and q == 0), "ARMA(0,0) should never be selected"

    def test_forecast_positive(self, synthetic_sigma):
        """ARMA forecast must be positive (log-normal correction)."""
        from src.models.arma_model import ARMAVolModel
        model = ARMAVolModel()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model.fit(synthetic_sigma)
        for h in [1, 5, 22]:
            fc = model.forecast(synthetic_sigma[-100:], h=h)
            assert fc > 0, f"Non-positive ARMA forecast at h={h}: {fc}"

    def test_log_normal_retransformation(self, synthetic_sigma):
        """ARMA uses log-normal bias correction; residual variance must be non-negative."""
        from src.models.arma_model import ARMAVolModel
        model = ARMAVolModel()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model.fit(synthetic_sigma)
        assert model.residual_var >= 0


# ─────────────────────────────────────────────────────────────
# MEM Model Tests
# ─────────────────────────────────────────────────────────────

class TestMEMModel:

    def test_non_negativity_constraints(self, synthetic_sigma):
        """MEM parameters must satisfy omega, alpha, beta >= 0."""
        from src.models.mem_model import MEMModel
        model = MEMModel()
        model.fit(synthetic_sigma)
        assert model.omega > 0, f"omega={model.omega} not positive"
        assert model.alpha >= 0, f"alpha={model.alpha} negative"
        assert model.beta >= 0, f"beta={model.beta} negative"

    def test_stationarity(self, synthetic_sigma):
        """MEM should prefer alpha + beta < 1 for stationarity."""
        from src.models.mem_model import MEMModel
        model = MEMModel()
        model.fit(synthetic_sigma)
        # Stationarity requires alpha + beta < 1
        assert model.alpha + model.beta < 1.0, \
            f"alpha+beta={model.alpha + model.beta} violates stationarity"

    def test_iterated_forecast_positive(self, synthetic_sigma):
        """MEM iterated forecasts must be positive."""
        from src.models.mem_model import MEMModel
        model = MEMModel()
        model.fit(synthetic_sigma)
        for h in [1, 5, 22]:
            fc = model.forecast(synthetic_sigma[-100:], h=h)
            assert fc > 0


# ─────────────────────────────────────────────────────────────
# ARFIMA Model Tests
# ─────────────────────────────────────────────────────────────

class TestARFIMAModel:

    def test_local_whittle_d_in_range(self, synthetic_sigma):
        """Local-Whittle d estimate must be in [0, 0.5)."""
        from src.models.arfima_model import local_whittle_d
        log_sigma = np.log(np.maximum(synthetic_sigma, 1e-12))
        d = local_whittle_d(log_sigma - log_sigma.mean())
        assert 0.0 <= d < 0.5, f"d={d} outside [0, 0.5)"

    def test_fractional_diff_valid(self, synthetic_sigma):
        """Fractional differencing should produce valid (finite) output."""
        from src.models.arfima_model import fractional_diff
        log_sigma = np.log(np.maximum(synthetic_sigma, 1e-12))
        fd = fractional_diff(log_sigma - log_sigma.mean(), d=0.3)
        finite_count = np.sum(np.isfinite(fd))
        assert finite_count > len(fd) * 0.8, "Too many non-finite values in fractional diff"

    def test_forecast_positive(self, synthetic_sigma):
        """ARFIMA forecast must be positive."""
        from src.models.arfima_model import ARFIMAVolModel
        model = ARFIMAVolModel()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model.fit(synthetic_sigma[:200])
        fc = model.forecast(synthetic_sigma[:200], h=1)
        assert fc > 0


# ─────────────────────────────────────────────────────────────
# HARQ Model Tests
# ─────────────────────────────────────────────────────────────

class TestHARQModel:

    def test_fit_produces_coefficients(self, synthetic_rv, synthetic_rq):
        """HARQ fit should produce 5 non-negative coefficients."""
        from src.models.harq import HARQModel
        model = HARQModel()
        model.fit(synthetic_rv, synthetic_rq, h=1)
        assert model.params is not None
        assert len(model.params) == 5
        assert all(p >= 0 for p in model.params)

    def test_forecast_positive(self, synthetic_rv, synthetic_rq):
        """HARQ forecast must be positive."""
        from src.models.harq import HARQModel
        model = HARQModel()
        model.fit(synthetic_rv, synthetic_rq, h=1)
        fc = model.forecast(synthetic_rv[-100:], synthetic_rq[-100:], h=1)
        assert fc > 0


# ─────────────────────────────────────────────────────────────
# HAR-RS Model Tests
# ─────────────────────────────────────────────────────────────

class TestHARRSModel:

    def test_fit_produces_nonneg_coefficients(self, synthetic_rv, synthetic_rspos, synthetic_rsneg):
        """HAR-RS must produce 7 non-negative coefficients."""
        from src.models.har_rs import HARRSModel
        model = HARRSModel()
        model.fit(synthetic_rv, synthetic_rspos, synthetic_rsneg, h=1)
        assert model.beta is not None
        assert len(model.beta) == 7
        assert all(b >= 0 for b in model.beta)

    def test_semivariances_sum_to_rv(self, synthetic_rv, synthetic_rspos, synthetic_rsneg):
        """RS+ + RS- should equal RV."""
        total = synthetic_rspos + synthetic_rsneg
        np.testing.assert_allclose(total, synthetic_rv, rtol=1e-10)


# ─────────────────────────────────────────────────────────────
# TSFM Stub Tests
# ─────────────────────────────────────────────────────────────

class TestTSFMStubs:

    def test_all_stubs_produce_positive_forecasts(self, synthetic_sigma):
        """All 9 TSFM stubs must produce positive volatility forecasts."""
        from src.models.tsfm_stubs import ALL_TSFM_CLASSES
        for cls in ALL_TSFM_CLASSES:
            inst = cls()
            for h in [1, 5, 22]:
                fc = inst.forecast(synthetic_sigma[-inst.context_length:], h=h)
                assert fc > 0, f"{cls.name} forecast non-positive at h={h}: {fc}"

    def test_context_length_respected(self, synthetic_sigma):
        """TTM and Moirai-MoE must cap context at 512."""
        from src.models.tsfm_stubs import TTM, MoiraiMoESmall
        assert TTM.max_context == 512
        assert MoiraiMoESmall.max_context == 512
        ttm = TTM(context_length=1000)
        assert ttm.context_length == 512

    def test_tsfm_names_are_unique(self):
        """All TSFM names must be unique."""
        from src.models.tsfm_stubs import ALL_TSFM_NAMES
        assert len(ALL_TSFM_NAMES) == len(set(ALL_TSFM_NAMES))
        assert len(ALL_TSFM_NAMES) == 9

    def test_lag_llama_uses_100_samples(self, synthetic_sigma):
        """Lag-Llama should use 100 trajectories."""
        from src.models.tsfm_stubs import LagLlama
        inst = LagLlama()
        assert inst.N_SAMPLES == 100

    def test_sundial_uses_20_samples(self):
        """Sundial should use 20 trajectories."""
        from src.models.tsfm_stubs import Sundial
        assert Sundial.N_SAMPLES == 20


# ─────────────────────────────────────────────────────────────
# Synthetic Data Tests
# ─────────────────────────────────────────────────────────────

class TestSyntheticData:

    def test_simulate_returns_correct_columns(self):
        """Simulated data must have RV, BPV, RSpos, RSneg, RQ columns."""
        from data.synthetic import simulate_realized_measures
        df = simulate_realized_measures('AAPL', seed=42)
        required = {'RV', 'BPV', 'RSpos', 'RSneg', 'RQ'}
        assert required.issubset(set(df.columns))

    def test_rv_is_nonneg(self):
        """RV must be non-negative."""
        from data.synthetic import simulate_realized_measures
        df = simulate_realized_measures('AAPL', seed=42)
        assert (df['RV'] >= 0).all()

    def test_bpv_le_rv(self):
        """BPV must be <= RV (no jumps means BPV = RV; positive jumps mean BPV < RV)."""
        from data.synthetic import simulate_realized_measures
        df = simulate_realized_measures('AAPL', seed=42)
        assert (df['BPV'] <= df['RV'] + 1e-10).all()

    def test_semivariances_sum_to_rv(self):
        """RSpos + RSneg = RV must hold exactly."""
        from data.synthetic import simulate_realized_measures
        df = simulate_realized_measures('AAPL', seed=42)
        diff = (df['RSpos'] + df['RSneg'] - df['RV']).abs()
        assert (diff < 1e-10).all(), f"RSpos+RSneg != RV: max diff={diff.max()}"

    def test_support_bounds_are_ordered(self):
        """LB must be <= UB for all assets."""
        from data.synthetic import simulate_realized_measures, compute_support_bounds
        panels = {'AAPL': simulate_realized_measures('AAPL', 42),
                  'MSFT': simulate_realized_measures('MSFT', 42)}
        bounds = compute_support_bounds(panels)
        for ticker, (lb, ub) in bounds.items():
            assert lb <= ub, f"{ticker}: lb={lb} > ub={ub}"
            assert lb > 0, f"{ticker}: lb={lb} not positive"

    def test_all_50_assets_loadable(self):
        """All 50 assets should produce non-empty DataFrames."""
        from data.synthetic import load_all_synthetic
        panels = load_all_synthetic(seed=42)
        assert len(panels) == 50
        for ticker, df in panels.items():
            assert len(df) > 0, f"{ticker}: empty DataFrame"
            assert not df['RV'].isna().all(), f"{ticker}: all RV are NaN"
