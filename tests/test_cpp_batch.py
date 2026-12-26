"""TDD tests for C++20 std::jthread batch engine, deterministic bootstrap, and SWAR boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from analytics.robustness import run_monte_carlo_block_bootstrap
from engine.costs import InstrumentCostSpec
from engine.simulator import (
    ACTION_BUY_STOP,
    ACTION_MARKET_LONG,
    ACTION_MARKET_SHORT,
    ACTION_OCO_STOP,
    HAS_CPP_BACKEND,
    TRADE_DTYPE,
    _cpp_sim,
    build_effective_ask_arrays,
    simulate_core,
)
from research.gold_deep_dive import simulate_gold_experiment_core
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


def _assert_out_equal(out_a, out_b, atol: float = 1e-12) -> None:
    ta, da, ea, dda = out_a
    tb, db, eb, ddb = out_b
    assert ta.dtype == TRADE_DTYPE
    assert ta.shape == tb.shape, f"Trade count mismatch: {len(ta)} vs {len(tb)}"
    for f in _INT_FIELDS:
        np.testing.assert_array_equal(ta[f], tb[f], err_msg=f"Int mismatch in {f}")
    for f in _FLT_FIELDS:
        if atol == 0.0:
            np.testing.assert_array_equal(ta[f], tb[f], err_msg=f"Exact float mismatch in {f}")
        else:
            np.testing.assert_allclose(ta[f], tb[f], rtol=0.0, atol=atol, err_msg=f"Float mismatch in {f}")
    np.testing.assert_array_equal(da, db)
    if atol == 0.0:
        np.testing.assert_array_equal(ea, eb)
        assert dda == ddb
    else:
        np.testing.assert_allclose(ea, eb, rtol=0.0, atol=atol)
        assert np.isclose(dda, ddb, rtol=0.0, atol=atol)


def _build_task_tuple(sig, slip_p, comm_r, sw_l, sw_s, sw_3x, be_only=False, stag_ns=0):
    return (
        np.ascontiguousarray(sig.action_type, dtype=np.int8),
        np.ascontiguousarray(sig.buy_stop_price, dtype=np.float64),
        np.ascontiguousarray(sig.sell_stop_price, dtype=np.float64),
        np.ascontiguousarray(sig.long_sl_price, dtype=np.float64),
        np.ascontiguousarray(sig.long_tp_price, dtype=np.float64),
        np.ascontiguousarray(sig.short_sl_price, dtype=np.float64),
        np.ascontiguousarray(sig.short_tp_price, dtype=np.float64),
        np.ascontiguousarray(sig.trail_activation_dist, dtype=np.float64),
        np.ascontiguousarray(sig.trail_offset_dist, dtype=np.float64),
        np.ascontiguousarray(sig.force_exit, dtype=np.int8),
        np.ascontiguousarray(sig.cancel_pending, dtype=np.int8),
        float(slip_p),
        float(comm_r),
        float(sw_l),
        float(sw_s),
        int(sw_3x),
        bool(be_only),
        int(stag_ns),
    )


def test_simulate_batch_matches_single_cpp_and_numba() -> None:
    """simulate_batch (1T & 4T) matches single C++20 and Numba across K=12 heterogeneous tasks."""
    # Start Tuesday 2025-01-07 -> includes Wednesday 3x swap rollover
    df = make_synthetic_m1("2025-01-07 08:00:00", n_bars=96, base_price=100.0, freq="1h")
    rng = np.random.default_rng(77)
    c = 100.0 + rng.normal(0.0, 0.7, size=96).cumsum()
    o = np.roll(c, 1)
    o[0] = 100.0
    h = np.maximum(o, c) + 0.8
    l = np.minimum(o, c) - 0.8
    df["open"] = o
    df["high"] = h
    df["low"] = l
    df["close"] = c
    # Force same-bar SL+TP and simultaneous OCO bars
    df.loc[18, ["open", "high", "low", "close"]] = [100.0, 103.5, 96.5, 101.0]
    df.loc[42, ["open", "high", "low", "close"]] = [100.0, 102.5, 97.5, 100.2]

    arrays, st = prepare_sim_inputs(df)
    spec = InstrumentCostSpec("SYNTH", 0.01, 10.0, 4.0, 0.0002, -0.0003, -0.0001, 2)
    sp = float(spec.spread_pts * spec.point_size)
    ao, ah, al, ac = build_effective_ask_arrays(arrays, sp, 1.0)
    ts = np.ascontiguousarray(arrays["timestamps_ns"], dtype=np.int64)
    bo = np.ascontiguousarray(arrays["open"], dtype=np.float64)
    bh = np.ascontiguousarray(arrays["high"], dtype=np.float64)
    bl = np.ascontiguousarray(arrays["low"], dtype=np.float64)
    bc = np.ascontiguousarray(arrays["close"], dtype=np.float64)
    sd = np.ascontiguousarray(st.server_date_id, dtype=np.int32)
    sw = np.ascontiguousarray(st.weekday, dtype=np.int8)

    tasks = []
    sigs = []
    configs = []
    timeout_ns = 12 * 3_600_000_000_000

    for k in range(12):
        sig = empty_signals(len(df))
        if k % 4 == 0:
            sig.action_type[5 + k] = ACTION_MARKET_LONG
            sig.long_sl_price[5 + k] = float(bo[5 + k] - 1.5)
            sig.long_tp_price[5 + k] = float(bo[5 + k] + 2.5)
            sig.trail_activation_dist[5 + k] = 0.6 if k >= 4 else np.nan
            sig.trail_offset_dist[5 + k] = 0.4 if k >= 4 else np.nan
            sig.force_exit[min(90, 50 + k)] = 1
        elif k % 4 == 1:
            sig.action_type[10 + k] = ACTION_MARKET_SHORT
            sig.short_sl_price[10 + k] = float(bo[10 + k] + 1.8)
            sig.short_tp_price[10 + k] = float(bo[10 + k] - 3.0)
            sig.trail_activation_dist[10 + k] = 0.5
            sig.trail_offset_dist[10 + k] = 0.4
            sig.force_exit[min(92, 60 + k)] = 1
        elif k % 4 == 2:
            sig.action_type[41] = ACTION_OCO_STOP
            sig.buy_stop_price[41] = 100.8 + 0.05 * (k // 4)
            sig.sell_stop_price[41] = 98.8 - 0.05 * (k // 4)
            sig.long_sl_price[41] = 98.0
            sig.short_sl_price[41] = 102.0
            sig.cancel_pending[70] = 1
            sig.force_exit[80] = 1
        else:
            sig.action_type[17] = ACTION_MARKET_LONG
            sig.long_sl_price[17] = 99.0
            sig.long_tp_price[17] = 101.0
            sig.action_type[50] = ACTION_BUY_STOP
            sig.buy_stop_price[50] = float(bh[50] + 0.3)
            sig.long_sl_price[50] = float(bh[50] - 1.5)
            sig.force_exit[85] = 1

        mult = [0.0, 1.0, 1.5, 2.0][k % 4]
        _, slip_p, comm_r, sw_l, sw_s, sw_3x = spec.to_kernel_params(mult)
        be_only = k in (4, 8, 9)
        stag = timeout_ns if k in (1, 5, 11) else 0
        tasks.append(_build_task_tuple(sig, slip_p, comm_r, sw_l, sw_s, sw_3x, be_only=be_only, stag_ns=stag))
        sigs.append(sig)
        configs.append((slip_p, comm_r, sw_l, sw_s, sw_3x, be_only, stag))

    res_1t = _cpp_sim.simulate_batch(ts, bo, bh, bl, bc, ao, ah, al, ac, sd, sw, tasks, num_threads=1)
    res_4t = _cpp_sim.simulate_batch(ts, bo, bh, bl, bc, ao, ah, al, ac, sd, sw, tasks, num_threads=4)
    assert len(res_1t) == 12
    assert len(res_4t) == 12

    for k in range(12):
        sig = sigs[k]
        slip_p, comm_r, sw_l, sw_s, sw_3x, be_only, stag = configs[k]
        # Exact 1T vs 4T parity
        _assert_out_equal(res_1t[k], res_4t[k], atol=0.0)
        # Single-call C++20 extended parity
        ref_cpp = _cpp_sim.simulate_extended_core(
            ts, bo, bh, bl, bc, ao, ah, al, ac, sd, sw,
            sig.action_type, sig.buy_stop_price, sig.sell_stop_price,
            sig.long_sl_price, sig.long_tp_price, sig.short_sl_price, sig.short_tp_price,
            sig.trail_activation_dist, sig.trail_offset_dist, sig.force_exit, sig.cancel_pending,
            slip_p, comm_r, sw_l, sw_s, sw_3x, be_only, stag,
        )
        _assert_out_equal(res_1t[k], ref_cpp, atol=1e-12)
        # Numba reference parity
        if not be_only and stag == 0:
            ref_nb = simulate_core(
                ts, bo, bh, bl, bc, ao, ah, al, ac, sd, sw,
                sig.action_type, sig.buy_stop_price, sig.sell_stop_price,
                sig.long_sl_price, sig.long_tp_price, sig.short_sl_price, sig.short_tp_price,
                sig.trail_activation_dist, sig.trail_offset_dist, sig.force_exit, sig.cancel_pending,
                slip_p, comm_r, sw_l, sw_s, sw_3x,
            )
        else:
            ref_nb = simulate_gold_experiment_core(
                ts, bo, bh, bl, bc, ao, ah, al, ac, sd, sw,
                sig.action_type, sig.buy_stop_price, sig.sell_stop_price,
                sig.long_sl_price, sig.long_tp_price, sig.short_sl_price, sig.short_tp_price,
                sig.trail_activation_dist, sig.trail_offset_dist, sig.force_exit, sig.cancel_pending,
                slip_p, comm_r, sw_l, sw_s, sw_3x, be_only, np.int64(stag),
            )
        _assert_out_equal(res_4t[k], ref_nb, atol=1e-12)


def test_block_bootstrap_batch_determinism_and_statistical_consistency() -> None:
    """Bit-for-bit determinism across threads and distribution agreement with Python reference."""
    rng = np.random.default_rng(1234)
    # AR(1) series with positive autocorrelation (clustered losses)
    n = 500
    eps = rng.normal(0.0004, 0.012, size=n)
    rets = np.empty(n, dtype=np.float64)
    rets[0] = eps[0]
    for i in range(1, n):
        rets[i] = 0.55 * rets[i - 1] + eps[i]

    # Exact bit-for-bit equality across num_threads = 1, 4, 0 (auto)
    dd1, r1 = _cpp_sim.block_bootstrap_batch(rets, n_iterations=5000, block_size=5, seed=42, circular=True, num_threads=1)
    dd4, r4 = _cpp_sim.block_bootstrap_batch(rets, n_iterations=5000, block_size=5, seed=42, circular=True, num_threads=4)
    dda, ra = _cpp_sim.block_bootstrap_batch(rets, n_iterations=5000, block_size=5, seed=42, circular=True, num_threads=0)
    np.testing.assert_array_equal(dd1, dd4)
    np.testing.assert_array_equal(r1, r4)
    np.testing.assert_array_equal(dd1, dda)
    np.testing.assert_array_equal(r1, ra)

    # Moving block (circular=False) and IID (block_size=1) determinism
    mdd1, mr1 = _cpp_sim.block_bootstrap_batch(rets, n_iterations=2000, block_size=5, seed=7, circular=False, num_threads=1)
    mdd4, mr4 = _cpp_sim.block_bootstrap_batch(rets, n_iterations=2000, block_size=5, seed=7, circular=False, num_threads=4)
    np.testing.assert_array_equal(mdd1, mdd4)
    np.testing.assert_array_equal(mr1, mr4)

    idd1, ir1 = _cpp_sim.block_bootstrap_batch(rets, n_iterations=10000, block_size=1, seed=99, circular=True, num_threads=1)
    idd4, ir4 = _cpp_sim.block_bootstrap_batch(rets, n_iterations=10000, block_size=1, seed=99, circular=True, num_threads=4)
    np.testing.assert_array_equal(idd1, idd4)
    np.testing.assert_array_equal(ir1, ir4)

    # Block bootstrap preserves clustering -> higher P95 DD than IID on AR(1) series
    cdd, cret = _cpp_sim.block_bootstrap_batch(rets, n_iterations=10000, block_size=5, seed=99, circular=True, num_threads=4)
    assert np.percentile(cdd, 95.0) > np.percentile(idd4, 95.0)

    # Statistical agreement vs Python reference (different PRNG, same distribution)
    # Use scale-free log-return comparison for compounded terminal wealth (obs ~ +211%)
    py_mc = run_monte_carlo_block_bootstrap(rets, block_size=5, n_iterations=10000, seed=99, circular=True)
    assert abs(float(np.median(cdd)) - py_mc.median_dd) <= 0.025
    assert abs(float(np.percentile(cdd, 95.0)) - py_mc.p95_worst_dd) <= 0.025
    assert abs(
        float(np.median(np.log1p(cret))) - float(np.median(np.log1p(py_mc.bootstrap_total_returns)))
    ) <= 0.05

    # Edge cases
    z_dd, z_r = _cpp_sim.block_bootstrap_batch(rets, n_iterations=0, block_size=5, seed=1)
    assert z_dd.size == 0 and z_r.size == 0
    e_dd, e_r = _cpp_sim.block_bootstrap_batch(np.array([], dtype=np.float64), n_iterations=10, block_size=5, seed=1)
    np.testing.assert_array_equal(e_dd, np.zeros(10))
    np.testing.assert_array_equal(e_r, np.zeros(10))
    b_dd, b_r = _cpp_sim.block_bootstrap_batch(rets[:3], n_iterations=20, block_size=10, seed=1)
    assert b_dd.size == 20 and b_r.size == 20 and np.all(np.isfinite(b_dd))
    with pytest.raises(ValueError, match="block_size"):
        _cpp_sim.block_bootstrap_batch(rets, n_iterations=10, block_size=0)


@pytest.mark.parametrize("n_bars", [0, 1, 15, 16, 17, 31, 32, 33])
def test_swar_and_quiet_bar_boundary_lengths_vs_numba(n_bars: int) -> None:
    """SWAR 16-bar flat scan and quiet-bar fast-scan match Numba at all tail boundaries."""
    spec = InstrumentCostSpec("SYNTH", 0.01, 10.0, 2.0, 0.0001, -0.0002, -0.0001, 2)
    sp = float(spec.spread_pts * spec.point_size)
    _, slip_p, comm_r, sw_l, sw_s, sw_3x = spec.to_kernel_params(1.0)

    if n_bars == 0:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_i8 = np.empty(0, dtype=np.int8)
        empty_f64 = np.empty(0, dtype=np.float64)
        out_cpp = _cpp_sim.simulate_core(
            empty_i64, empty_f64, empty_f64, empty_f64, empty_f64,
            empty_f64, empty_f64, empty_f64, empty_f64, empty_i32, empty_i8,
            empty_i8, empty_f64, empty_f64, empty_f64, empty_f64, empty_f64, empty_f64,
            empty_f64, empty_f64, empty_i8, empty_i8,
            slip_p, comm_r, sw_l, sw_s, sw_3x,
        )
        out_nb = simulate_core(
            empty_i64, empty_f64, empty_f64, empty_f64, empty_f64,
            empty_f64, empty_f64, empty_f64, empty_f64, empty_i32, empty_i8,
            empty_i8, empty_f64, empty_f64, empty_f64, empty_f64, empty_f64, empty_f64,
            empty_f64, empty_f64, empty_i8, empty_i8,
            slip_p, comm_r, sw_l, sw_s, sw_3x,
        )
        _assert_out_equal(out_cpp, out_nb, atol=0.0)
        return

    # Scenario A: all-flat with date flip across 16-bar boundaries
    df = make_synthetic_m1("2025-01-08 10:00:00", n_bars=n_bars, base_price=100.0, freq="1h")
    arrays, st = prepare_sim_inputs(df)
    ao, ah, al, ac = build_effective_ask_arrays(arrays, sp, 1.0)
    ts = np.ascontiguousarray(arrays["timestamps_ns"], dtype=np.int64)
    bo = np.ascontiguousarray(arrays["open"], dtype=np.float64)
    bh = np.ascontiguousarray(arrays["high"], dtype=np.float64)
    bl = np.ascontiguousarray(arrays["low"], dtype=np.float64)
    bc = np.ascontiguousarray(arrays["close"], dtype=np.float64)
    sd = np.ascontiguousarray(st.server_date_id, dtype=np.int32)
    sw = np.ascontiguousarray(st.weekday, dtype=np.int8)

    sig_flat = empty_signals(n_bars)
    out_cpp = _cpp_sim.simulate_core(
        ts, bo, bh, bl, bc, ao, ah, al, ac, sd, sw,
        sig_flat.action_type, sig_flat.buy_stop_price, sig_flat.sell_stop_price,
        sig_flat.long_sl_price, sig_flat.long_tp_price, sig_flat.short_sl_price, sig_flat.short_tp_price,
        sig_flat.trail_activation_dist, sig_flat.trail_offset_dist, sig_flat.force_exit, sig_flat.cancel_pending,
        slip_p, comm_r, sw_l, sw_s, sw_3x,
    )
    out_nb = simulate_core(
        ts, bo, bh, bl, bc, ao, ah, al, ac, sd, sw,
        sig_flat.action_type, sig_flat.buy_stop_price, sig_flat.sell_stop_price,
        sig_flat.long_sl_price, sig_flat.long_tp_price, sig_flat.short_sl_price, sig_flat.short_tp_price,
        sig_flat.trail_activation_dist, sig_flat.trail_offset_dist, sig_flat.force_exit, sig_flat.cancel_pending,
        slip_p, comm_r, sw_l, sw_s, sw_3x,
    )
    _assert_out_equal(out_cpp, out_nb, atol=1e-12)

    # Scenario B: entries at boundary indices (0, 14, 15, 16, n-1) with exact SL/TP touch and EOD close
    for entry_i in sorted({0, min(14, n_bars - 1), min(15, n_bars - 1), min(16, n_bars - 1), n_bars - 1}):
        sig = empty_signals(n_bars)
        sig.action_type[entry_i] = ACTION_MARKET_LONG
        # Exact SL touch on last bar if entry_i < n_bars - 1
        bl_mod = bl.copy()
        bh_mod = bh.copy()
        sl_px = float(ao[entry_i] - 0.5)
        tp_px = float(ao[entry_i] + 0.5)
        sig.long_sl_price[entry_i] = sl_px
        sig.long_tp_price[entry_i] = tp_px
        sig.trail_activation_dist[entry_i] = 0.25
        sig.trail_offset_dist[entry_i] = 0.20
        if entry_i < n_bars - 1:
            # Force exact touch on final bar to exercise boundary break-out
            bl_mod[-1] = sl_px
            bh_mod[-1] = tp_px
        out_c = _cpp_sim.simulate_core(
            ts, bo, bh_mod, bl_mod, bc, ao, ah, al, ac, sd, sw,
            sig.action_type, sig.buy_stop_price, sig.sell_stop_price,
            sig.long_sl_price, sig.long_tp_price, sig.short_sl_price, sig.short_tp_price,
            sig.trail_activation_dist, sig.trail_offset_dist, sig.force_exit, sig.cancel_pending,
            slip_p, comm_r, sw_l, sw_s, sw_3x,
        )
        out_n = simulate_core(
            ts, bo, bh_mod, bl_mod, bc, ao, ah, al, ac, sd, sw,
            sig.action_type, sig.buy_stop_price, sig.sell_stop_price,
            sig.long_sl_price, sig.long_tp_price, sig.short_sl_price, sig.short_tp_price,
            sig.trail_activation_dist, sig.trail_offset_dist, sig.force_exit, sig.cancel_pending,
            slip_p, comm_r, sw_l, sw_s, sw_3x,
        )
        _assert_out_equal(out_c, out_n, atol=1e-12)
