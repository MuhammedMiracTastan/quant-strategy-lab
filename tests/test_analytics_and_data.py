"""Tests for Parquet UTC loader, performance metrics, Monte Carlo, and portfolio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analytics.metrics import compute_metrics
from analytics.portfolio import build_risk_parity_portfolio
from analytics.robustness import run_monte_carlo_bootstrap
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
