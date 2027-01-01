"""TDD unit tests for Turtle System 2 Long+Short Donchian 50/20 Trend strategy.

Covers:
  1. Zero look-ahead (future perturbation invariance) on daily channels and signals.
  2. Exact Long / Short / Flat exit / direct Long<->Short reverse state machine.
  3. 16:00 Europe/Athens DST alignment, >=16:00 fallback, and missing-day skip (zero ffill/bfill).
  4. Side-aware Bid/Ask fills on reverses & C++20 vs Numba atol=1e-12 numerical parity.
  5. Long & Short overnight swap carry (incl. 3x Wednesday rollover) with zero double-counting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.loader import dataframe_to_arrays
from engine.costs import InstrumentCostSpec
from engine.simulator import (
    ACTION_MARKET_LONG,
    ACTION_MARKET_SHORT,
    EXIT_TIME,
    HAS_CPP_BACKEND,
    run_simulation,
)
from engine.timezone import DEFAULT_SERVER_TZ, utc_ns_to_server_components
from strategies.donchian_trend_ls import (
    compute_donchian_daily_channels,
    generate_signals as donchian_signals,
)


def _make_daily_ohlc_to_m1(
    daily_ohlc: list[tuple[float, float, float, float]],
    start_date_str: str = "2025-01-06",
    minutes_per_day: tuple[int, ...] = (10 * 60, 16 * 60, 18 * 60),
    tz_name: str = DEFAULT_SERVER_TZ,
    weekdays_only: bool = True,
) -> pd.DataFrame:
    """Create a sparse Bid M1 DataFrame spanning daily OHLC tuples in tz_name."""
    rows = []
    cur = pd.Timestamp(start_date_str)
    for o, h, lo, c in daily_ohlc:
        if weekdays_only:
            while cur.weekday() >= 5:
                cur += pd.Timedelta(days=1)
        for idx, mod in enumerate(minutes_per_day):
            ts_loc = pd.Timestamp(cur.year, cur.month, cur.day, mod // 60, mod % 60, tz=tz_name)
            ts_utc = ts_loc.tz_convert("UTC")
            if idx == 0:
                bo, bh, bl, bc = o, h, lo, c
            elif idx == len(minutes_per_day) - 1:
                bo, bh, bl, bc = c, c, c, c
            else:
                bo, bh, bl, bc = o, o, o, o
            rows.append((ts_utc, bo, bh, bl, bc, 100.0))
        cur += pd.Timedelta(days=1)

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    return df


def _assert_signals_prefix_equal(sig_a, sig_b, k: int) -> None:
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
        np.testing.assert_array_equal(
            getattr(sig_a, field)[:k],
            getattr(sig_b, field)[:k],
            err_msg=f"Look-ahead mismatch in {field}",
        )


def _zero_cost_spec(symbol: str = "TEST", swap_long: float = 0.0, swap_short: float = 0.0) -> InstrumentCostSpec:
    return InstrumentCostSpec(
        symbol=symbol,
        point_size=0.01,
        spread_pts=0.0,
        slippage_pts=0.0,
        commission=0.0,
        swap_long_daily=swap_long,
        swap_short_daily=swap_short,
        swap_3x_weekday=2,
    )


def test_donchian_zero_lookahead_future_perturbation() -> None:
    """Perturbing bars after cutoff leaves all prior channels and signals bit-identical."""
    # Days 0..55 flat [98, 102], day 56 closes at 105 (breaks 50d high=102 on day 57),
    # then days 57..79 drift higher/lower.
    daily = [(100.0, 102.0, 98.0, 100.0)] * 56
    daily.append((100.0, 106.0, 99.0, 105.0))  # day 56 -> triggers Long on day 57
    for i in range(23):
        px = 105.0 + (i % 5) - 2.0
        daily.append((px, px + 3.0, px - 3.0, px))

    df = _make_daily_ohlc_to_m1(daily)
    arr = dataframe_to_arrays(df)
    st = utc_ns_to_server_components(arr["timestamps_ns"], tz_name=DEFAULT_SERVER_TZ)

    _, _, eh0, el0, xl0, xh0, pc0 = compute_donchian_daily_channels(arr, st)
    sig0 = donchian_signals(arr, st)
    long_idxs = np.flatnonzero(sig0.action_type == ACTION_MARKET_LONG)
    assert long_idxs.size == 1
    cut = int(long_idxs[0]) + 1  # right after the entry bar on day 57

    df_pert = df.copy()
    df_pert.iloc[cut:, df_pert.columns.get_loc("open")] += 900.0
    df_pert.iloc[cut:, df_pert.columns.get_loc("high")] += 1200.0
    df_pert.iloc[cut:, df_pert.columns.get_loc("low")] -= 500.0
    df_pert.iloc[cut:, df_pert.columns.get_loc("close")] += 700.0
    arr_p = dataframe_to_arrays(df_pert)
    st_p = utc_ns_to_server_components(arr_p["timestamps_ns"], tz_name=DEFAULT_SERVER_TZ)

    _, _, eh1, el1, xl1, xh1, pc1 = compute_donchian_daily_channels(arr_p, st_p)
    sig1 = donchian_signals(arr_p, st_p)

    _assert_signals_prefix_equal(sig0, sig1, cut)
    # Days 0..57 channels only depend on days <= 56 (strictly before cut on day 57)
    for a, b in [(eh0, eh1), (el0, el1), (xl0, xl1), (xh0, xh1), (pc0, pc1)]:
        np.testing.assert_array_equal(a[:58], b[:58])


def test_donchian_state_machine_long_short_exit_and_reverse() -> None:
    """Verify warmup, Long->Flat, Short->Flat, Long->Short reverse, and Short->Long reverse."""
    daily: list[tuple[float, float, float, float]] = []
    # Days 0..30: wide outer band [95, 105]; days 31..50: tight inner band [98, 102]
    for d in range(51):
        if d <= 30:
            daily.append((100.0, 105.0, 95.0, 100.0))
        else:
            daily.append((100.0, 102.0, 98.0, 100.0))
    # Day 51: close=106 > entry_high(105) -> Day 52 LONG
    daily.append((100.0, 106.0, 99.0, 106.0))
    # Day 52: executes LONG; close=97 < exit_low(98) AND >= entry_low(95) -> Day 53 LONG->FLAT
    daily.append((106.0, 106.0, 96.5, 97.0))
    # Day 53: executes EXIT; close=94 < entry_low(95) -> Day 54 SHORT
    daily.append((97.0, 97.5, 93.5, 94.0))
    # Days 54..73 (20 quiet days): high<=101 so days 51..52 roll out of 20d exit_high
    for _ in range(20):
        daily.append((97.0, 101.0, 95.0, 97.0))
    # Day 74: close=102 > exit_high(101) AND <= entry_high(106) -> Day 75 SHORT->FLAT
    daily.append((97.0, 102.5, 96.5, 102.0))
    # Day 75: executes EXIT (flat)
    daily.append((102.0, 103.0, 101.0, 102.0))
    # Day 76: close=109 > entry_high(106) -> Day 77 LONG
    daily.append((102.0, 109.5, 101.5, 109.0))
    # Day 77: executes LONG; close=88 < entry_low(93.5) -> Day 78 DIRECT REVERSE LONG->SHORT
    daily.append((109.0, 109.0, 87.5, 88.0))
    # Day 78: executes REVERSE; close=115 > entry_high(109.5) -> Day 79 DIRECT REVERSE SHORT->LONG
    daily.append((88.0, 116.0, 87.5, 115.0))
    # Day 79..80: execute reverse & end bar
    daily.append((115.0, 116.0, 114.0, 115.0))
    daily.append((115.0, 116.0, 114.0, 115.0))

    df = _make_daily_ohlc_to_m1(daily)
    arr = dataframe_to_arrays(df)
    st = utc_ns_to_server_components(arr["timestamps_ns"], tz_name=DEFAULT_SERVER_TZ)
    sig = donchian_signals(arr, st)

    def day_sig(d: int) -> tuple[int, int]:
        i = d * 3 + 1
        return int(sig.force_exit[i]), int(sig.action_type[i])

    assert all(day_sig(d) == (0, 0) for d in range(52))
    assert day_sig(52) == (0, int(ACTION_MARKET_LONG))   # Flat -> Long
    assert day_sig(53) == (1, 0)                         # Long -> Flat
    assert day_sig(54) == (0, int(ACTION_MARKET_SHORT))  # Flat -> Short
    assert all(day_sig(d) == (0, 0) for d in range(55, 75))
    assert day_sig(75) == (1, 0)                         # Short -> Flat
    assert day_sig(76) == (0, 0)
    assert day_sig(77) == (0, int(ACTION_MARKET_LONG))   # Flat -> Long
    assert day_sig(78) == (1, int(ACTION_MARKET_SHORT))  # Long -> Short reverse
    assert day_sig(79) == (1, int(ACTION_MARKET_LONG))   # Short -> Long reverse

    res = run_simulation(arr, st, sig, _zero_cost_spec(), cost_multiplier=1.0, backend="cpp")
    assert res.backend == "cpp"
    closed_time = res.trades[res.trades["exit_reason"] == EXIT_TIME]
    assert len(closed_time) == 4
    np.testing.assert_array_equal(closed_time["direction"], [1, -1, 1, -1])


def test_donchian_exec_clock_dst_and_missing_bar_safety() -> None:
    """Verify 16:00 Europe/Athens DST alignment, >=16:00 fallback, and missing-day skip."""
    # Winter EET (UTC+2): 16:00 Athens = 14:00 UTC
    # Summer EEST (UTC+3): 16:00 Athens = 13:00 UTC
    for start_date, exp_utc_h in [("2024-11-04", 14), ("2025-05-05", 13)]:
        daily = [(100.0, 102.0, 98.0, 100.0)] * 52
        daily.append((100.0, 106.0, 99.0, 105.0))  # breakout day 52
        daily.append((105.0, 107.5, 104.0, 107.0))  # day 53: no bar >= 16:00 -> skipped! closes above day 52 high
        daily.append((107.0, 108.0, 106.0, 107.0))  # day 54: first bar >= 16:00 is 16:03 -> fallback entry!
        daily.append((107.0, 108.0, 106.0, 107.0))  # day 55: normal

        rows = []
        cur = pd.Timestamp(start_date)
        for d_idx, (o, h, lo, c) in enumerate(daily):
            while cur.weekday() >= 5:
                cur += pd.Timedelta(days=1)
            if d_idx == 53:
                mods = (10 * 60, 15 * 60 + 59)  # NO bar >= 16:00!
            elif d_idx == 54:
                mods = (10 * 60, 16 * 60 + 3, 18 * 60)  # fallback to 16:03!
            else:
                mods = (10 * 60, 16 * 60, 18 * 60)
            for m in mods:
                ts_utc = pd.Timestamp(cur.year, cur.month, cur.day, m // 60, m % 60, tz=DEFAULT_SERVER_TZ).tz_convert("UTC")
                rows.append((ts_utc, o, h, lo, c, 100.0))
            cur += pd.Timedelta(days=1)

        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        arr = dataframe_to_arrays(df)
        st = utc_ns_to_server_components(arr["timestamps_ns"], tz_name=DEFAULT_SERVER_TZ)
        sig = donchian_signals(arr, st)

        long_idxs = np.flatnonzero(sig.action_type == ACTION_MARKET_LONG)
        assert long_idxs.size == 1
        exec_ts = df["timestamp"].iloc[int(long_idxs[0])]
        # Must execute on fallback 16:03 of day 54 (not forward-filled on day 53)
        assert (exec_ts.hour, exec_ts.minute) == (exp_utc_h, 3), f"Got {exec_ts}"


def test_donchian_side_aware_bid_ask_and_cpp_numba_parity() -> None:
    """Verify exact Bid/Ask fill sides on reverses and atol=1e-12 C++20 vs Numba parity."""
    assert HAS_CPP_BACKEND is True
    daily = [(100.0, 102.0, 98.0, 100.0)] * 52
    daily.append((100.0, 106.0, 99.0, 105.0))   # day 52 -> day 53 Long entry at Ask open
    daily.append((106.0, 106.0, 90.0, 91.0))    # day 53 -> day 54 Reverse Long->Short
    daily.append((92.0, 112.0, 91.0, 111.0))    # day 54 -> day 55 Reverse Short->Long
    daily.append((110.0, 111.0, 109.0, 110.0))  # day 55 -> day 56 close bar
    daily.append((110.0, 111.0, 109.0, 110.0))  # day 56

    df = _make_daily_ohlc_to_m1(daily)
    spread = 2.0
    df["ask_open"] = df["open"] + spread
    df["ask_high"] = df["high"] + spread
    df["ask_low"] = df["low"] + spread
    df["ask_close"] = df["close"] + spread

    arr = dataframe_to_arrays(df)
    st = utc_ns_to_server_components(arr["timestamps_ns"], tz_name=DEFAULT_SERVER_TZ)
    sig = donchian_signals(arr, st)
    spec = _zero_cost_spec(symbol="PARITY", swap_long=-0.00015, swap_short=0.00005)

    res_cpp = run_simulation(arr, st, sig, spec, cost_multiplier=1.0, backend="cpp")
    res_nb = run_simulation(arr, st, sig, spec, cost_multiplier=1.0, backend="numba")

    assert res_cpp.backend == "cpp" and res_nb.backend == "numba"
    # Trade 0: Long (53->54 reverse), Trade 1: Short (54->55 reverse), Trade 2: Long (55->EOD)
    assert len(res_cpp.trades) == 3
    assert int(res_cpp.trades[2]["exit_reason"]) == 5  # EXIT_EOD

    # Trade 0 (Long): entered Ask open on day 53, exited Bid open on day 54
    t0 = res_cpp.trades[0]
    assert int(t0["direction"]) == 1
    assert np.isclose(t0["raw_entry_price"], arr["ask_open"][int(t0["entry_idx"])], atol=1e-12)
    assert np.isclose(t0["raw_exit_price"], arr["open"][int(t0["exit_idx"])], atol=1e-12)

    # Trade 1 (Short): entered Bid open on day 54, exited Ask open on day 55
    t1 = res_cpp.trades[1]
    assert int(t1["direction"]) == -1
    assert np.isclose(t1["raw_entry_price"], arr["open"][int(t1["entry_idx"])], atol=1e-12)
    assert np.isclose(t1["raw_exit_price"], arr["ask_open"][int(t1["exit_idx"])], atol=1e-12)

    # Exact C++20 vs Numba numerical parity (atol=1e-12)
    np.testing.assert_array_equal(res_cpp.unique_dates, res_nb.unique_dates)
    np.testing.assert_allclose(
        res_cpp.daily_equity.to_numpy(), res_nb.daily_equity.to_numpy(), atol=1e-12, rtol=0.0
    )
    assert np.isclose(res_cpp.bar_max_drawdown, res_nb.bar_max_drawdown, atol=1e-12, rtol=0.0)
    for name in res_cpp.trades.dtype.names:
        a, b = res_cpp.trades[name], res_nb.trades[name]
        if np.issubdtype(a.dtype, np.floating):
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.0, equal_nan=True, err_msg=name)
        else:
            np.testing.assert_array_equal(a, b, err_msg=name)


def test_donchian_swap_long_and_short_carry_no_double_count() -> None:
    """Verify Long negative swap and Short positive carry with 3x Wednesday rollover."""
    # Start Monday 2025-01-06; days 0..51 = 52 weekdays (day 51 = Tue 2025-03-18)
    daily = [(100.0, 102.0, 98.0, 100.0)] * 52
    daily.append((100.0, 106.0, 99.0, 105.0))   # day 52 (Wed 2025-03-19) -> Long on day 53 (Thu)
    daily.append((105.0, 106.0, 104.0, 105.0))  # day 53 (Thu): enter Long
    daily.append((105.0, 106.0, 104.0, 105.0))  # day 54 (Fri): +1 rollover
    daily.append((105.0, 106.0, 104.0, 105.0))  # day 55 (Mon): +1
    daily.append((105.0, 106.0, 104.0, 105.0))  # day 56 (Tue): +1
    daily.append((105.0, 106.0, 104.0, 105.0))  # day 57 (Wed): +1
    daily.append((105.0, 106.0, 90.0, 91.0))    # day 58 (Thu): +3 (Wed 3x!) -> Reverse to Short day 59 (Fri)
    daily.append((91.0, 92.0, 90.0, 91.0))      # day 59 (Fri): exit Long (total 7 mult), enter Short
    daily.append((91.0, 92.0, 90.0, 91.0))      # day 60 (Mon): +1
    daily.append((91.0, 92.0, 90.0, 91.0))      # day 61 (Tue): +1
    daily.append((91.0, 92.0, 90.0, 91.0))      # day 62 (Wed): +1
    daily.append((91.0, 112.0, 90.0, 111.0))    # day 63 (Thu): +3 (Wed 3x!) -> Reverse to Long day 64 (Fri)
    daily.append((111.0, 112.0, 110.0, 111.0))  # day 64 (Fri): exit Short (total 6 mult)

    df = _make_daily_ohlc_to_m1(daily, start_date_str="2025-01-06")
    arr = dataframe_to_arrays(df)
    st = utc_ns_to_server_components(arr["timestamps_ns"], tz_name=DEFAULT_SERVER_TZ)
    sig = donchian_signals(arr, st)

    swap_l, swap_s = -0.00020, 0.00010  # Long pays, Short earns positive carry
    spec = _zero_cost_spec(symbol="SWAPTEST", swap_long=swap_l, swap_short=swap_s)

    res = run_simulation(arr, st, sig, spec, cost_multiplier=1.0, backend="cpp")
    # Trade 0: Long (rev), Trade 1: Short (rev), Trade 2: Long (EOD)
    assert len(res.trades) == 3
    assert int(res.trades[2]["exit_reason"]) == 5  # EXIT_EOD

    # Long: Thu->Fri(1), Fri->Mon(1), Mon->Tue(1), Tue->Wed(1), Wed->Thu(3), Thu->Fri(1) = 8 mult
    t_long, t_short = res.trades[0], res.trades[1]
    assert int(t_long["direction"]) == 1 and int(t_short["direction"]) == -1

    # Count exact rollover multiplier from server_date_id transitions
    def _count_mult(e_idx: int, x_idx: int) -> float:
        total = 0.0
        for i in range(e_idx + 1, x_idx + 1):
            if st.server_date_id[i] != st.server_date_id[i - 1] and st.server_date_id[i] > st.server_date_id[i - 1]:
                total += 3.0 if int(st.weekday[i - 1]) == 2 else 1.0
        return total

    mult_l = _count_mult(int(t_long["entry_idx"]), int(t_long["exit_idx"]))
    mult_s = _count_mult(int(t_short["entry_idx"]), int(t_short["exit_idx"]))
    assert mult_l >= 7.0 and mult_s >= 5.0

    exp_swap_l = -swap_l * float(t_long["raw_entry_price"]) * mult_l
    exp_swap_s = -swap_s * float(t_short["raw_entry_price"]) * mult_s
    assert np.isclose(t_long["swap_cost"], exp_swap_l, atol=1e-12)
    assert np.isclose(t_short["swap_cost"], exp_swap_s, atol=1e-12)
    assert t_long["swap_cost"] > 0.0 and t_short["swap_cost"] < 0.0  # Long cost positive, Short carry credit negative
    assert np.isclose(
        t_long["net_return"],
        t_long["gross_return"] - t_long["swap_cost"] / t_long["raw_entry_price"],
        atol=1e-12,
    )
    assert np.isclose(
        t_short["net_return"],
        t_short["gross_return"] - t_short["swap_cost"] / t_short["raw_entry_price"],
        atol=1e-12,
    )
