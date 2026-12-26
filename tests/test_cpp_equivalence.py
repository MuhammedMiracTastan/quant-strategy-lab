"""Bit-for-bit equivalence tests: C++20 (pybind11) vs Numba JIT vs Pure Python."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analytics.metrics import compute_metrics
from data.loader import dataframe_to_arrays, load_m1_parquet
from engine.costs import InstrumentCostSpec, get_cost_spec
from engine.simulator import (
    ACTION_MARKET_LONG,
    ACTION_MARKET_SHORT,
    ACTION_OCO_STOP,
    HAS_CPP_BACKEND,
    TRADE_DTYPE,
    _cpp_sim,
    build_effective_ask_arrays,
    run_simulation,
)
from engine.timezone import DEFAULT_SERVER_TZ, utc_ns_to_server_components
from research.gold_deep_dive import compute_causal_h1_features, simulate_gold_experiment_core
from research.gold_m1_validation import build_m1_volfilter_signals
from strategies import (
    channel_breakout_signals,
    daily_range_breakout_signals,
    turnaround_tuesday_signals,
)
from strategies.base import empty_signals
from tests.conftest import make_synthetic_m1, prepare_sim_inputs

pytestmark = pytest.mark.skipif(not HAS_CPP_BACKEND, reason="C++20 extension not built")

_INT_FIELDS = ("entry_idx", "exit_idx", "entry_time_ns", "exit_time_ns", "direction", "exit_reason", "bars_held")
_FLT_FIELDS = (
    "raw_entry_price",
    "raw_exit_price",
    "entry_price",
    "exit_price",
    "commission_cost",
    "swap_cost",
    "gross_return",
    "net_return",
    "mae",
    "mfe",
)


def _assert_trades_exact(t_cpp: np.ndarray, t_ref: np.ndarray, atol: float = 1e-12) -> None:
    assert t_cpp.dtype == TRADE_DTYPE, f"Expected dtype {TRADE_DTYPE}, got {t_cpp.dtype}"
    assert t_cpp.shape == t_ref.shape, f"Trade count mismatch: cpp={len(t_cpp)} vs ref={len(t_ref)}"
    for f in _INT_FIELDS:
        np.testing.assert_array_equal(t_cpp[f], t_ref[f], err_msg=f"Mismatch in int field '{f}'")
    for f in _FLT_FIELDS:
        np.testing.assert_allclose(t_cpp[f], t_ref[f], rtol=0.0, atol=atol, err_msg=f"Mismatch in float field '{f}'")


def _assert_results_exact(res_cpp, res_ref, atol: float = 1e-12) -> None:
    _assert_trades_exact(res_cpp.trades, res_ref.trades, atol=atol)
    np.testing.assert_array_equal(res_cpp.unique_dates, res_ref.unique_dates)
    np.testing.assert_allclose(
        res_cpp.daily_equity.to_numpy(), res_ref.daily_equity.to_numpy(), rtol=0.0, atol=atol
    )
    np.testing.assert_allclose(
        res_cpp.daily_returns.to_numpy(), res_ref.daily_returns.to_numpy(), rtol=0.0, atol=atol
    )
    assert np.isclose(res_cpp.bar_max_drawdown, res_ref.bar_max_drawdown, rtol=0.0, atol=atol)


def test_cpp_synthetic_all_order_types_and_costs() -> None:
    """Market, OCO (incl. simultaneous tie-break), SL-first, Trailing, Time exit, 3x Wed swap."""
    # Start Tuesday 2025-01-07 10:00 UTC -> spans Wednesday rollover (3x swap!)
    df = make_synthetic_m1("2025-01-07 10:00:00", n_bars=60, base_price=100.0, freq="1h")
    rng = np.random.default_rng(2025)
    c = 100.0 + rng.normal(0, 0.8, size=60).cumsum()
    o = np.roll(c, 1)
    o[0] = 100.0
    h = np.maximum(o, c) + 0.7
    l = np.minimum(o, c) - 0.7
    # Force bar 12 to touch both SL and TP; force bar 28 to trigger both OCO legs
    df["open"] = o
    df["high"] = h
    df["low"] = l
    df["close"] = c
    df.loc[12, ["open", "high", "low", "close"]] = [100.0, 103.0, 97.0, 101.0]
    df.loc[28, ["open", "high", "low", "close"]] = [100.0, 102.5, 97.5, 100.2]

    arrays, st = prepare_sim_inputs(df)
    sig = empty_signals(len(df))

    # Trade 1: Market Long hitting same-bar SL before TP at bar 12
    sig.action_type[11] = ACTION_MARKET_LONG
    sig.long_sl_price[11] = 99.0
    sig.long_tp_price[11] = 101.0

    # Trade 2: Market Short with trailing stop held across Wed rollover
    sig.action_type[15] = ACTION_MARKET_SHORT
    sig.short_sl_price[15] = df.loc[15, "open"] + 3.0
    sig.short_tp_price[15] = df.loc[15, "open"] - 6.0
    sig.trail_activation_dist[15] = 0.5
    sig.trail_offset_dist[15] = 0.4
    sig.force_exit[26] = 1

    # Trade 3: OCO Stop simultaneous trigger tie-break at bar 28
    sig.action_type[27] = ACTION_OCO_STOP
    sig.buy_stop_price[27] = 100.8
    sig.sell_stop_price[27] = 98.5
    sig.long_sl_price[27] = 98.5
    sig.short_sl_price[27] = 100.8
    sig.cancel_pending[40] = 1
    sig.force_exit[40] = 1

    # Trade 4: Market Long held across Thursday/Friday to EOD
    sig.action_type[45] = ACTION_MARKET_LONG
    sig.long_sl_price[45] = df.loc[45, "open"] - 5.0
    sig.trail_activation_dist[45] = 0.6
    sig.trail_offset_dist[45] = 0.5

    spec = InstrumentCostSpec("SYNTH", 0.01, 12.0, 4.0, 0.0002, -0.0003, -0.0001, 2)
    for mult in (0.0, 1.0, 2.0):
        r_cpp = run_simulation(arrays, st, sig, spec, cost_multiplier=mult, backend="cpp")
        r_nb = run_simulation(arrays, st, sig, spec, cost_multiplier=mult, backend="numba")
        r_py = run_simulation(arrays, st, sig, spec, cost_multiplier=mult, backend="python")
        assert r_cpp.backend == "cpp"
        assert r_nb.backend == "numba"
        assert r_py.backend == "python"
        _assert_results_exact(r_cpp, r_nb, atol=1e-12)
        _assert_results_exact(r_cpp, r_py, atol=1e-12)


def test_cpp_extended_be_lock_and_stagnant_timeout() -> None:
    """Verify C++ simulate_extended_core matches research Numba kernel bit-for-bit."""
    df = make_synthetic_m1("2025-01-06 00:00:00", n_bars=80, base_price=2000.0, freq="1h")
    df.loc[1, ["open", "high", "low", "close"]] = [2000.0, 2012.0, 1999.0, 2009.0]  # activates BE lock
    df.loc[2, ["open", "high", "low", "close"]] = [2009.0, 2015.0, 1999.5, 2000.5]  # hits BE SL=2000
    # Second trade goes stagnant slightly negative past 24h timeout
    for i in range(10, 45):
        df.loc[i, ["open", "high", "low", "close"]] = [2000.0, 2002.0, 1998.0, 1999.0]

    arrays, st = prepare_sim_inputs(df)
    sig = empty_signals(len(df))
    sig.action_type[0] = ACTION_MARKET_LONG
    sig.long_sl_price[0] = 1990.0
    sig.long_tp_price[0] = 2030.0
    sig.trail_activation_dist[0] = 10.0
    sig.trail_offset_dist[0] = 10.0

    sig.action_type[10] = ACTION_MARKET_LONG
    sig.long_sl_price[10] = 1980.0
    sig.long_tp_price[10] = 2040.0
    sig.trail_activation_dist[10] = 10.0
    sig.trail_offset_dist[10] = 10.0

    spec = get_cost_spec("XAUUSD")
    base_spread_price = float(spec.spread_pts * spec.point_size)
    cost_params = spec.to_kernel_params(1.0)[1:]
    ask_o, ask_h, ask_l, ask_c = build_effective_ask_arrays(arrays, base_spread_price, 1.0)
    timeout_ns = np.int64(24 * 3_600_000_000_000)

    for be_only in (False, True):
        for t_ns in (np.int64(0), timeout_ns):
            out_cpp = _cpp_sim.simulate_extended_core(
                arrays["timestamps_ns"], arrays["open"], arrays["high"], arrays["low"], arrays["close"],
                ask_o, ask_h, ask_l, ask_c,
                st.server_date_id, st.weekday, sig.action_type,
                sig.buy_stop_price, sig.sell_stop_price,
                sig.long_sl_price, sig.long_tp_price, sig.short_sl_price, sig.short_tp_price,
                sig.trail_activation_dist, sig.trail_offset_dist,
                sig.force_exit, sig.cancel_pending,
                *cost_params, be_only, int(t_ns),
            )
            out_nb = simulate_gold_experiment_core(
                arrays["timestamps_ns"], arrays["open"], arrays["high"], arrays["low"], arrays["close"],
                ask_o, ask_h, ask_l, ask_c,
                st.server_date_id, st.weekday, sig.action_type,
                sig.buy_stop_price, sig.sell_stop_price,
                sig.long_sl_price, sig.long_tp_price, sig.short_sl_price, sig.short_tp_price,
                sig.trail_activation_dist, sig.trail_offset_dist,
                sig.force_exit, sig.cancel_pending,
                *cost_params, be_only, t_ns,
            )
            _assert_trades_exact(out_cpp[0], out_nb[0], atol=1e-12)
            np.testing.assert_array_equal(out_cpp[1], out_nb[1])
            np.testing.assert_allclose(out_cpp[2], out_nb[2], rtol=0.0, atol=1e-12)
            assert np.isclose(out_cpp[3], out_nb[3], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    "symbol,parquet_name,strategy_kind",
    [
        pytest.param(
            "DEUIDXEUR",
            "DEUIDXEUR_M1.parquet",
            "dax",
            marks=pytest.mark.skipif(
                not (Path("data/parquet") / "DEUIDXEUR_M1.parquet").exists(),
                reason="Real Dukascopy Parquet dataset not present in checkout",
            ),
        ),
        pytest.param(
            "XAUUSD",
            "XAUUSD_M1.parquet",
            "gold_h1",
            marks=pytest.mark.skipif(
                not (Path("data/parquet") / "XAUUSD_M1.parquet").exists(),
                reason="Real Dukascopy Parquet dataset not present in checkout",
            ),
        ),
        pytest.param(
            "XAUUSD",
            "XAUUSD_M1.parquet",
            "gold_v3",
            marks=pytest.mark.skipif(
                not (Path("data/parquet") / "XAUUSD_M1.parquet").exists(),
                reason="Real Dukascopy Parquet dataset not present in checkout",
            ),
        ),
        pytest.param(
            "USDJPY",
            "USDJPY_M1.parquet",
            "usdjpy",
            marks=pytest.mark.skipif(
                not (Path("data/parquet") / "USDJPY_M1.parquet").exists(),
                reason="Real Dukascopy Parquet dataset not present in checkout",
            ),
        ),
    ],
)
def test_cpp_real_11y_equivalence(symbol: str, parquet_name: str, strategy_kind: str) -> None:
    """Bit-for-bit parity across all 11.29M real M1 bars (2016-2026)."""
    path = Path("data/parquet") / parquet_name
    if not path.exists():
        pytest.skip(f"Missing dataset: {path}")

    df = load_m1_parquet(path)
    arrays = dataframe_to_arrays(df)
    st = utc_ns_to_server_components(arrays["timestamps_ns"], DEFAULT_SERVER_TZ)
    del df

    if strategy_kind == "dax":
        sig = turnaround_tuesday_signals(arrays, st, sma_days=40)
    elif strategy_kind == "gold_h1":
        sig = channel_breakout_signals(arrays, st, lookback_hours=175)
    elif strategy_kind == "gold_v3":
        h1 = compute_causal_h1_features(arrays, lookback_hours=175)
        sig = build_m1_volfilter_signals(arrays, h1, sl_pct=0.005, trail_act_pct=0.005, trail_off_pct=0.005)
    else:
        sig = daily_range_breakout_signals(arrays, st, range_hours=6)

    cost = get_cost_spec(symbol)
    r_cpp = run_simulation(arrays, st, sig, cost, cost_multiplier=1.0, backend="cpp")
    r_nb = run_simulation(arrays, st, sig, cost, cost_multiplier=1.0, backend="numba")

    _assert_results_exact(r_cpp, r_nb, atol=1e-12)

    m_cpp = compute_metrics(r_cpp.trades, r_cpp.daily_returns, bar_max_drawdown=r_cpp.bar_max_drawdown)
    m_nb = compute_metrics(r_nb.trades, r_nb.daily_returns, bar_max_drawdown=r_nb.bar_max_drawdown)
    assert m_cpp.total_trades == m_nb.total_trades
    assert np.isclose(m_cpp.profit_factor, m_nb.profit_factor, rtol=0.0, atol=1e-12)
    assert np.isclose(m_cpp.total_return, m_nb.total_return, rtol=0.0, atol=1e-12)
    assert np.isclose(m_cpp.realized_max_drawdown, m_nb.realized_max_drawdown, rtol=0.0, atol=1e-12)
    assert np.isclose(m_cpp.bar_max_drawdown, m_nb.bar_max_drawdown, rtol=0.0, atol=1e-12)
