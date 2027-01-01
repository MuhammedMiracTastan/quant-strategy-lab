"""TDD unit tests for Out-of-Asset IBS validation (SP500_IBS & DAX_IBS).

Covers:
  1. Zero look-ahead (future perturbation invariance) for SP500_IBS (NY 15:55)
     and DAX_IBS (Berlin 17:25) in both NoSL and SL_2xATR14 modes.
  2. DST alignment across winter EST, summer CEST, and US/EU spring & autumn
     DST mismatch weeks, plus truncated half-day skip without forward-fill.
  3. Full backward compatibility of NQ_IBS defaults vs explicit session_tz/close_time
     (synthetic + real Parquet check when available).
  4. Side-aware real Bid/Ask execution on C++20 (crossed-quote guard, zero NaN/inf,
     and atol=1e-12 parity vs Numba).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.loader import dataframe_to_arrays, load_m1_parquet
from engine.costs import get_cost_spec
from engine.simulator import (
    ACTION_MARKET_LONG,
    EXIT_SL,
    HAS_CPP_BACKEND,
    run_simulation,
)
from engine.timezone import DEFAULT_SERVER_TZ, utc_ns_to_server_components
from strategies.ibs_mean_reversion import (
    compute_causal_daily_atr,
    generate_signals as ibs_signals,
)
from tests.conftest import make_synthetic_m1, prepare_sim_inputs

NQ_PARQUET = Path(__file__).resolve().parent.parent / "data" / "parquet" / "USATECHIDXUSD_M1.parquet"


def _assert_signals_prefix_equal(sig_full, sig_cut, k: int) -> None:
    """Assert signal arrays on [0..k) are bit-identical (NaN-equal)."""
    for field in (
        "action_type",
        "force_exit",
        "cancel_pending",
        "buy_stop_price",
        "sell_stop_price",
        "long_sl_price",
        "long_tp_price",
        "short_sl_price",
        "short_tp_price",
        "trail_activation_dist",
        "trail_offset_dist",
    ):
        a = getattr(sig_full, field)[:k]
        b = getattr(sig_cut, field)[:k]
        np.testing.assert_array_equal(a, b, err_msg=f"Look-ahead detected in field {field}!")


def _perturb_future(df: pd.DataFrame, cut_idx: int, shift: float = 500.0) -> pd.DataFrame:
    out = df.copy()
    out.iloc[cut_idx:, out.columns.get_loc("open")] += shift
    out.iloc[cut_idx:, out.columns.get_loc("high")] += shift + 250.0
    out.iloc[cut_idx:, out.columns.get_loc("low")] += shift - 75.0
    out.iloc[cut_idx:, out.columns.get_loc("close")] += shift + 120.0
    return out


def _build_weekday_ibs_df(
    start_utc: str,
    n_calendar_days: int,
    base_price: float,
    session_tz: str,
    close_mod: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build weekday-only synthetic M1 DataFrame triggering an IBS Long on day 15."""
    df = make_synthetic_m1(start_utc, n_bars=n_calendar_days * 1440, base_price=base_price)
    arr0, _ = prepare_sim_inputs(df)
    st0 = utc_ns_to_server_components(arr0["timestamps_ns"], tz_name=session_tz)
    df = df.loc[st0.weekday < 5].reset_index(drop=True)

    arr1, _ = prepare_sim_inputs(df)
    st1 = utc_ns_to_server_components(arr1["timestamps_ns"], tz_name=session_tz)
    u_days = np.unique(st1.server_date_id)

    rng_base = base_price * 0.005
    # Days 0..14: exact constant daily TR = 2 * rng_base
    for d in u_days[:15]:
        md = st1.server_date_id == d
        df.loc[md, ["open", "high", "low", "close"]] = [
            base_price,
            base_price + rng_base,
            base_price - rng_base,
            base_price,
        ]

    # Day 15: bearish day closing near low (IBS = 0.025 < 0.10) -> Long at close_mod + 1
    m15 = st1.server_date_id == u_days[15]
    lo15 = base_price - 2.0 * rng_base
    hi15 = base_price + 2.0 * rng_base
    cl15 = lo15 + 0.025 * (hi15 - lo15)
    df.loc[m15, ["open", "high", "low", "close"]] = [cl15 + 1.0, hi15, lo15, cl15]
    exec15 = m15 & (st1.minute_of_day == close_mod + 1)
    df.loc[exec15, ["open", "high", "low", "close"]] = [cl15 + 1.0, cl15 + 3.0, cl15 - 1.0, cl15 + 1.0]

    # Day 16: rebound closing near high (IBS = 0.80 > 0.50) -> Exit at close_mod + 1
    m16 = st1.server_date_id == u_days[16]
    df.loc[m16, ["open", "high", "low", "close"]] = [
        base_price + 0.5 * rng_base,
        base_price + rng_base,
        base_price - rng_base,
        base_price + 0.6 * rng_base,
    ]
    return df, u_days


def test_sp500_and_dax_ibs_zero_lookahead_future_perturbation() -> None:
    """Perturbing bars after cutoff must not alter prior signals or shifted daily ATR."""
    configs = [
        ("America/New_York", "15:55", 15 * 60 + 55, 5000.0),
        ("Europe/Berlin", "17:25", 17 * 60 + 25, 20000.0),
    ]
    for sess_tz, close_str, close_mod, base_px in configs:
        df, _ = _build_weekday_ibs_df("2025-01-06 00:00:00", 26, base_px, sess_tz, close_mod)
        arr_full, _ = prepare_sim_inputs(df)
        st_full = utc_ns_to_server_components(arr_full["timestamps_ns"], tz_name=sess_tz)
        _, _, atr_full, _ = compute_causal_daily_atr(arr_full, st_full, atr_days=14)

        for sl_mult in (None, 2.0):
            sig_full = ibs_signals(
                arr_full,
                session_tz=sess_tz,
                close_time=close_str,
                sl_atr_mult=sl_mult,
                atr_days=14,
            )
            long_idxs = np.flatnonzero(sig_full.action_type == ACTION_MARKET_LONG)
            assert long_idxs.size == 1, f"Expected 1 long signal for {sess_tz} sl={sl_mult}"
            cut = int(long_idxs[0]) + 5

            df_pert = _perturb_future(df, cut, shift=base_px * 0.1)
            arr_pert, _ = prepare_sim_inputs(df_pert)
            sig_pert = ibs_signals(
                arr_pert,
                session_tz=sess_tz,
                close_time=close_str,
                sl_atr_mult=sl_mult,
                atr_days=14,
            )
            _assert_signals_prefix_equal(sig_full, sig_pert, cut)

            st_pert = utc_ns_to_server_components(arr_pert["timestamps_ns"], tz_name=sess_tz)
            _, _, atr_pert, _ = compute_causal_daily_atr(arr_pert, st_pert, atr_days=14)
            # First 16 days (indices 0..15) are strictly prior to perturbation on day 15 after close
            np.testing.assert_array_equal(atr_full[:16], atr_pert[:16])


def test_dst_alignment_ny_and_berlin_mismatch_weeks_and_halfday_skip() -> None:
    """Verify exact UTC exec minute across winter, summer, and US/EU DST mismatch weeks."""
    cases = [
        # (start_utc_monday, session_tz, close_time, expected_exec_utc_hour, expected_exec_utc_min)
        ("2025-01-06 05:00:00", "America/New_York", "15:55", 20, 56),  # EST (UTC-5)
        ("2025-03-17 05:00:00", "America/New_York", "15:55", 19, 56),  # Spring mismatch: US EDT (UTC-4)
        ("2025-03-17 05:00:00", "Europe/Berlin", "17:25", 16, 26),     # Spring mismatch: EU CET (UTC+1)
        ("2025-07-07 05:00:00", "Europe/Berlin", "17:25", 15, 26),     # Summer CEST (UTC+2)
        ("2025-10-27 05:00:00", "Europe/Berlin", "17:25", 16, 26),     # Autumn mismatch: EU CET (UTC+1)
        ("2025-10-27 05:00:00", "America/New_York", "15:55", 19, 56),  # Autumn mismatch: US EDT (UTC-4)
    ]
    for start_utc, sess_tz, close_str, exp_h, exp_m in cases:
        df = make_synthetic_m1(start_utc, n_bars=3 * 1440, base_price=20000.0)
        arr0, _ = prepare_sim_inputs(df)
        st = utc_ns_to_server_components(arr0["timestamps_ns"], tz_name=sess_tz)
        u_days = np.unique(st.server_date_id)

        # Day 0: low close (IBS = 0.025) -> Long at close_time + 1 min
        m0 = st.server_date_id == u_days[0]
        df.loc[m0, ["open", "high", "low", "close"]] = [19910.0, 20100.0, 19900.0, 19905.0]
        # Day 2: high close (IBS = 0.75) -> Exit at close_time + 1 min
        m2 = st.server_date_id == u_days[2]
        df.loc[m2, ["open", "high", "low", "close"]] = [20040.0, 20100.0, 19900.0, 20050.0]

        # Day 1: truncated half-day ending at 14:00 local -> must be skipped without ffill!
        if sess_tz == "Europe/Berlin":
            df.loc[st.server_date_id == u_days[1], ["open", "high", "low", "close"]] = [
                20090.0, 20100.0, 19900.0, 20095.0
            ]
        drop_mask = (st.server_date_id == u_days[1]) & (st.minute_of_day >= 14 * 60)
        df = df.loc[~drop_mask].reset_index(drop=True)

        arr, _ = prepare_sim_inputs(df)
        sig = ibs_signals(arr, session_tz=sess_tz, close_time=close_str)
        long_idxs = np.flatnonzero(sig.action_type == ACTION_MARKET_LONG)
        exit_idxs = np.flatnonzero(sig.force_exit == 1)

        assert long_idxs.size == 1, f"Failed entry for {start_utc} {sess_tz}"
        assert exit_idxs.size == 1, f"Failed exit (half-day skip) for {start_utc} {sess_tz}"

        e_ts = df["timestamp"].iloc[int(long_idxs[0])]
        x_ts = df["timestamp"].iloc[int(exit_idxs[0])]
        assert (e_ts.hour, e_ts.minute) == (exp_h, exp_m), f"{sess_tz} {start_utc}: got {e_ts}"
        assert (x_ts.hour, x_ts.minute) == (exp_h, exp_m), f"{sess_tz} {start_utc}: got {x_ts}"
        assert x_ts.date() == (e_ts + pd.Timedelta(days=2)).date()


def test_nq_ibs_backward_compatibility_and_real_parity() -> None:
    """Default NQ_IBS calls must match explicit session_tz/close_time bit-for-bit."""
    df, _ = _build_weekday_ibs_df("2025-01-06 00:00:00", 26, 20000.0, "America/New_York", 15 * 60 + 55)
    arr, _ = prepare_sim_inputs(df)

    for sl_mult in (None, 2.0):
        sig_def = ibs_signals(arr, sl_atr_mult=sl_mult)
        sig_str = ibs_signals(arr, sl_atr_mult=sl_mult, session_tz="America/New_York", close_time="15:55")
        sig_tup = ibs_signals(arr, sl_atr_mult=sl_mult, session_tz="America/New_York", close_time=(15, 55))
        _assert_signals_prefix_equal(sig_def, sig_str, len(arr["close"]))
        _assert_signals_prefix_equal(sig_def, sig_tup, len(arr["close"]))

    with pytest.raises(ValueError):
        ibs_signals(arr, close_time="25:00")
    with pytest.raises(ValueError):
        ibs_signals(arr, close_time="17:60")
    with pytest.raises(ValueError):
        ibs_signals(arr, close_time="1725")

    if NQ_PARQUET.exists():
        real_df = load_m1_parquet(NQ_PARQUET)
        real_arr = dataframe_to_arrays(real_df)
        real_st = utc_ns_to_server_components(real_arr["timestamps_ns"], tz_name=DEFAULT_SERVER_TZ)
        s_old = ibs_signals(real_arr, sl_atr_mult=None)
        s_new = ibs_signals(real_arr, session_tz="America/New_York", close_time="15:55", sl_atr_mult=None)
        _assert_signals_prefix_equal(s_old, s_new, len(real_arr["close"]))
        sim_nq = run_simulation(real_arr, real_st, s_new, get_cost_spec("USATECHIDXUSD"), cost_multiplier=1.0, backend="cpp")
        assert len(sim_nq.trades) == 219


def test_sp500_and_dax_ibs_side_aware_cpp20_execution() -> None:
    """Side-aware Bid/Ask C++20 execution (with crossed-quote guard) matches Numba atol=1e-12."""
    assert HAS_CPP_BACKEND is True, "C++20 backend must be compiled and active."
    cases = [
        ("USA500IDXUSD", "America/New_York", "15:55", 15 * 60 + 55, 5000.0, 0.5),
        ("DEUIDXEUR", "Europe/Berlin", "17:25", 17 * 60 + 25, 20000.0, 2.0),
    ]
    for sym, sess_tz, close_str, close_mod, base_px, spread in cases:
        df, u_days = _build_weekday_ibs_df("2025-01-06 00:00:00", 26, base_px, sess_tz, close_mod)
        arr_tmp, _ = prepare_sim_inputs(df)
        st_tmp = utc_ns_to_server_components(arr_tmp["timestamps_ns"], tz_name=sess_tz)
        # Crash day 16 morning to verify SL_2xATR14 triggers cleanly too
        m16_crash = (st_tmp.server_date_id == u_days[16]) & (st_tmp.minute_of_day == 10 * 60)
        crash_px = base_px * 0.97
        df.loc[m16_crash, ["open", "high", "low", "close"]] = [crash_px, crash_px + 2.0, crash_px - 5.0, crash_px]

        # Attach real-style Ask columns including a crossed-quote bar (ask < bid)
        df["ask_open"] = df["open"] + spread
        df["ask_high"] = df["high"] + spread
        df["ask_low"] = df["low"] + spread
        df["ask_close"] = df["close"] + spread
        crossed_idx = len(df) // 2
        df.loc[crossed_idx, ["ask_open", "ask_high", "ask_low", "ask_close"]] = (
            df.loc[crossed_idx, ["open", "high", "low", "close"]].to_numpy() - 1.0
        )

        arr = dataframe_to_arrays(df)
        st_athens = utc_ns_to_server_components(arr["timestamps_ns"], tz_name=DEFAULT_SERVER_TZ)
        cost = get_cost_spec(sym)

        for sl_mult in (None, 2.0):
            sig = ibs_signals(arr, session_tz=sess_tz, close_time=close_str, sl_atr_mult=sl_mult, atr_days=14)
            res_cpp = run_simulation(arr, st_athens, sig, cost, cost_multiplier=1.0, backend="cpp")
            res_nb = run_simulation(arr, st_athens, sig, cost, cost_multiplier=1.0, backend="numba")

            assert res_cpp.backend == "cpp"
            assert res_nb.backend == "numba"
            assert len(res_cpp.trades) == 1
            if sl_mult == 2.0:
                assert int(res_cpp.trades[0]["exit_reason"]) == EXIT_SL

            assert np.all(np.isfinite(res_cpp.daily_equity.to_numpy()))
            assert np.isfinite(res_cpp.bar_max_drawdown)
            assert np.all(np.isfinite(res_cpp.trades["net_return"]))

            np.testing.assert_allclose(
                res_cpp.daily_equity.to_numpy(), res_nb.daily_equity.to_numpy(), atol=1e-12, rtol=0.0
            )
            assert np.isclose(res_cpp.bar_max_drawdown, res_nb.bar_max_drawdown, atol=1e-12, rtol=0.0)
            for name in res_cpp.trades.dtype.names:
                a = res_cpp.trades[name]
                b = res_nb.trades[name]
                if np.issubdtype(a.dtype, np.floating):
                    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.0, equal_nan=True, err_msg=name)
                else:
                    np.testing.assert_array_equal(a, b, err_msg=name)
