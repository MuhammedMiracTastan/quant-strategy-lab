"""Tests for Parquet UTC loader, performance metrics, Monte Carlo, and portfolio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analytics.metrics import compute_max_underwater_duration, compute_metrics
from analytics.multiple_testing import (
    N_FAMILY_DAX,
    N_FAMILY_GOLD,
    N_FAMILY_USDJPY,
    N_REPO_GRID,
    N_REPO_STRUCTURAL,
    N_REPO_TOTAL,
    bonferroni_adjust,
    build_variant_inventory_df,
    classify_bonferroni_verdict,
)
from analytics.portfolio import build_risk_parity_portfolio
from analytics.robustness import run_monte_carlo_block_bootstrap, run_monte_carlo_bootstrap
from data.loader import dataframe_to_arrays, load_m1_parquet, save_m1_parquet, validate_m1_dataframe
from tests.conftest import make_synthetic_m1


def test_parquet_roundtrip_and_utc_validation(tmp_path: Path) -> None:
    df = make_synthetic_m1("2025-01-06 00:00:00", n_bars=10, base_price=156.5)
    path = tmp_path / "TEST_M1.parquet"
    save_m1_parquet(df, path)
    loaded = load_m1_parquet(path)
    assert len(loaded) == 10
    assert str(loaded["timestamp"].dt.tz) == "UTC"
    arrays = dataframe_to_arrays(loaded)
    assert arrays["timestamps_ns"].dtype == np.int64
    assert arrays["open"].flags["C_CONTIGUOUS"]

    # Reject timezone-naive timestamps
    naive = df.copy()
    naive["timestamp"] = naive["timestamp"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-naive"):
        validate_m1_dataframe(naive)

    # Reject OHLC inconsistency
    bad_ohlc = df.copy()
    bad_ohlc.loc[0, "high"] = bad_ohlc.loc[0, "low"] - 1.0
    with pytest.raises(ValueError, match="OHLC violation"):
        validate_m1_dataframe(bad_ohlc)


def test_metrics_edge_cases_and_monte_carlo() -> None:
    idx = pd.date_range("2025-01-01", periods=20, freq="B")
    flat = pd.Series(0.0, index=idx)
    m_empty = compute_metrics(None, flat, bar_max_drawdown=0.0)
    assert m_empty.total_trades == 0
    assert m_empty.sharpe == 0.0
    assert m_empty.max_drawdown == 0.0

    rets = np.array([0.01, -0.005, 0.012, -0.004, 0.008, -0.006, 0.015, -0.002])
    mc1 = run_monte_carlo_bootstrap(rets, n_iterations=1000, seed=123)
    mc2 = run_monte_carlo_bootstrap(rets, n_iterations=1000, seed=123)
    assert mc1.ci95_low_dd <= mc1.median_dd <= mc1.ci95_high_dd
    assert np.isclose(mc1.ci95_high_dd, mc2.ci95_high_dd)


def test_risk_parity_portfolio() -> None:
    rng = np.random.default_rng(99)
    idx = pd.date_range("2025-01-01", periods=60, freq="B")
    r_low = pd.Series(rng.normal(0.0005, 0.003, size=60), index=idx)
    r_high = pd.Series(rng.normal(0.0005, 0.012, size=60), index=idx)
    port = build_risk_parity_portfolio({"low_vol": r_low, "high_vol": r_high}, target_vol=0.10, vol_window=20)
    assert port.correlation_matrix.shape == (2, 2)
    assert np.isclose(port.correlation_matrix.loc["low_vol", "low_vol"], 1.0)
    # Lower volatility strategy must carry strictly higher average risk-parity weight
    assert port.weights["low_vol"].iloc[25:].mean() > port.weights["high_vol"].iloc[25:].mean()


def test_max_underwater_duration_recovered_and_unrecovered() -> None:
    """Max underwater duration must include ongoing unrecovered tails at sample end."""
    # 1. Flat equity -> 0 days, recovered
    idx_flat = pd.date_range("2025-01-01", periods=10, freq="D")
    assert compute_max_underwater_duration(pd.Series(1.0, index=idx_flat)) == (0, False)

    # 2. Shorter deeper DD (5d) + longer shallower recovered DD (15d) -> (15, False)
    idx = pd.date_range("2025-01-01", periods=40, freq="D")
    eq = np.full(40, 1.0)
    eq[1:5] = 0.80    # peak idx 0, recovers idx 5 -> 5 calendar days
    eq[6:21] = 0.95   # peak idx 5, recovers idx 21 -> 16 days
    # Make exact 15d spell: peak at idx 6, drop idx 7..20, recover idx 21 (21-6=15d)
    eq[6] = 1.0
    eq[7:21] = 0.95
    eq[21] = 1.01
    eq[22:] = 1.02
    assert compute_max_underwater_duration(pd.Series(eq, index=idx)) == (15, False)

    # 3. Ongoing unrecovered tail (30d) longer than earlier recovered DD (10d) -> (30, True)
    eq3 = np.full(45, 1.0)
    eq3[1:10] = 0.90   # peak 0, recovers 10 -> 10d
    eq3[14] = 1.10     # new peak at day 14
    eq3[15:] = 1.05    # stays below 1.10 through day 44 -> 44-14 = 30d unrecovered
    idx3 = pd.date_range("2025-01-01", periods=45, freq="D")
    assert compute_max_underwater_duration(pd.Series(eq3, index=idx3)) == (30, True)

    # Also verify compute_metrics exposes the same fields
    daily_rets = pd.Series(eq3, index=idx3).pct_change().fillna(0.0)
    m3 = compute_metrics(None, daily_rets)
    assert m3.max_underwater_days == 30
    assert m3.max_underwater_unrecovered is True

    # 4. Ongoing unrecovered tail (5d) shorter than earlier recovered DD (20d) -> (20, False)
    eq4 = np.full(30, 1.0)
    eq4[1:20] = 0.92   # peak 0, recovers 20 -> 20d
    eq4[24] = 1.10     # peak 24
    eq4[25:] = 1.08    # ends at 29 -> 29-24 = 5d unrecovered (< 20d)
    idx4 = pd.date_range("2025-01-01", periods=30, freq="D")
    assert compute_max_underwater_duration(pd.Series(eq4, index=idx4)) == (20, False)


def test_block_bootstrap_determinism_and_autocorrelation_sensitivity() -> None:
    """Block bootstrap must be deterministic and capture clustered drawdown risk."""
    # Alternating blocks of 10 wins (+2%) and 10 losses (-2%)
    regime = np.tile(np.concatenate([np.full(10, 0.02), np.full(10, -0.02)]), 10)
    assert regime.size == 200

    iid = run_monte_carlo_bootstrap(regime, n_iterations=1000, seed=77, block_size=1)
    blk_c1 = run_monte_carlo_block_bootstrap(regime, block_size=10, n_iterations=1000, seed=77, circular=True)
    blk_c2 = run_monte_carlo_block_bootstrap(regime, block_size=10, n_iterations=1000, seed=77, circular=True)
    blk_mv = run_monte_carlo_block_bootstrap(regime, block_size=10, n_iterations=1000, seed=77, circular=False)
    blk_big = run_monte_carlo_block_bootstrap(regime, block_size=500, n_iterations=100, seed=77)

    # Determinism
    np.testing.assert_array_equal(blk_c1.bootstrap_max_dds, blk_c2.bootstrap_max_dds)
    np.testing.assert_array_equal(blk_c1.bootstrap_total_returns, blk_c2.bootstrap_total_returns)
    assert blk_c1.p95_worst_dd == blk_c2.p95_worst_dd
    assert blk_c1.median_total_return == blk_c2.median_total_return

    # Both circular and moving block capture streak clustering -> strictly worse DDs than IID
    assert blk_c1.median_dd > iid.median_dd
    assert blk_c1.p95_worst_dd > iid.p95_worst_dd
    assert blk_mv.p95_worst_dd > iid.p95_worst_dd
    assert blk_big.n_trades == 200

    # Invalid block_size rejected
    with pytest.raises(ValueError, match="block_size"):
        run_monte_carlo_bootstrap(regime, block_size=0)


def test_bonferroni_and_variant_inventory() -> None:
    """Multiple-testing inventory counts and Bonferroni bounds must be exact."""
    assert N_FAMILY_DAX == 13
    assert N_FAMILY_GOLD == 42
    assert N_FAMILY_USDJPY == 5
    assert N_REPO_STRUCTURAL == 26
    assert N_REPO_GRID == 34
    assert N_REPO_TOTAL == 60
    inv = build_variant_inventory_df()
    assert len(inv) == 4
    assert int(inv.loc[inv["Family"] == "ALL_REPO", "N_Total"].iloc[0]) == 60
    assert np.isclose(bonferroni_adjust(0.0014, 13), 0.0182, atol=1e-12)
    assert bonferroni_adjust(0.0478, 42) == 1.0
    assert bonferroni_adjust(0.0, 60) == 0.0
    assert classify_bonferroni_verdict(0.0014, 0.0182, 0.084) == "SURVIVES FAMILY BONFERRONI (FAILS REPO)"
    assert classify_bonferroni_verdict(0.0270, 1.0, 1.0) == "BORDERLINE / FAILS BONFERRONI"
    assert classify_bonferroni_verdict(0.3333, 1.0, 1.0) == "NOT SIGNIFICANT (p_raw > 0.05)"
