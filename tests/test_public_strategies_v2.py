"""Unit tests for the 5 pre-registered public strategies and NQ/SP500 cost specs.

Covers:
  - engine.costs specs & aliases for USATECHIDXUSD / USA500IDXUSD (unchanged legacy 3)
  - NQ_IBS (timing/DST, half-day skip, shifted 2xATR14 SL, prefix invariance, C++ vs Numba)
  - XAU_ATR_BO (bull/bear trigger, weak close/range reject, SL/TP, same-bar SL-first,
    prefix invariance, C++ vs Numba)
  - NQ_MOM12 / SP500_MOM12 (13-month warmup, seamless multi-month hold, exit,
    prefix invariance, C++ vs Numba)
  - SP500_4H_FBR (winter/summer ET box, sweep+retest Long/Short, window bounds,
    same-bar reject, max 1 trade/day, prefix invariance, C++ vs Numba)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.fetch_dukascopy import JETTA_SYMBOL_MAP
from engine.costs import canonical_symbol, get_cost_spec
from engine.simulator import (
    ACTION_MARKET_LONG,
    ACTION_MARKET_SHORT,
    EXIT_SL,
    EXIT_TIME,
    HAS_CPP_BACKEND,
    run_simulation,
)
from engine.timezone import utc_ns_to_server_components
from strategies.atr_candle_breakout import generate_signals as atr_bo_signals
from strategies.failed_break_retest import generate_signals as fbr_signals
from strategies.ibs_mean_reversion import generate_signals as ibs_signals
from strategies.momentum_12m import generate_signals as mom12_signals
from tests.conftest import make_synthetic_m1, prepare_sim_inputs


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


def _assert_cpp_numba_equal(arrays, st, signals, cost_spec, cost_multiplier: float = 1.0) -> None:
    """Assert C++20 and Numba backends match within atol=1e-12."""
    assert HAS_CPP_BACKEND is True, "C++20 backend must be compiled and active."
    res_cpp = run_simulation(arrays, st, signals, cost_spec, cost_multiplier=cost_multiplier, backend="cpp")
    res_nb = run_simulation(arrays, st, signals, cost_spec, cost_multiplier=cost_multiplier, backend="numba")

    assert res_cpp.backend == "cpp"
    assert res_nb.backend == "numba"
    assert len(res_cpp.trades) == len(res_nb.trades)
    np.testing.assert_array_equal(res_cpp.unique_dates, res_nb.unique_dates)
    np.testing.assert_allclose(
        res_cpp.daily_equity.to_numpy(), res_nb.daily_equity.to_numpy(), atol=1e-12, rtol=0.0
    )
    assert np.isclose(res_cpp.bar_max_drawdown, res_nb.bar_max_drawdown, atol=1e-12, rtol=0.0)

    if len(res_cpp.trades) > 0:
        for name in res_cpp.trades.dtype.names:
            a = res_cpp.trades[name]
            b = res_nb.trades[name]
            if np.issubdtype(a.dtype, np.floating):
                np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.0, equal_nan=True, err_msg=name)
            else:
                np.testing.assert_array_equal(a, b, err_msg=name)


def _perturb_future_inplace(df: pd.DataFrame, cut_idx: int, shift: float = 500.0) -> pd.DataFrame:
    out = df.copy()
    out.iloc[cut_idx:, out.columns.get_loc("open")] += shift
    out.iloc[cut_idx:, out.columns.get_loc("high")] += shift + 200.0
    out.iloc[cut_idx:, out.columns.get_loc("low")] += shift - 50.0
    out.iloc[cut_idx:, out.columns.get_loc("close")] += shift + 100.0
    return out


# ── 1. Cost Specs, Aliases & Fetch Map ──────────────────────────────────────

def test_cost_specs_aliases_and_legacy_unchanged() -> None:
    """New NQ/SP500 specs & aliases work while legacy 3 specs remain exact."""
    assert JETTA_SYMBOL_MAP["USATECHIDXUSD"] == "USATECH.IDX-USD"
    assert JETTA_SYMBOL_MAP["USA500IDXUSD"] == "USA500.IDX-USD"

    for alias in ("NQ", "NDX", "NAS100", "USTEC", "US100", "USATECH", "USATECH.IDX-USD"):
        assert canonical_symbol(alias) == "USATECHIDXUSD"
    for alias in ("SPX", "SP500", "SPX500", "US500", "USA500", "USA500.IDX-USD"):
        assert canonical_symbol(alias) == "USA500IDXUSD"

    nq = get_cost_spec("NQ")
    assert nq.symbol == "USATECHIDXUSD"
    assert nq.point_size == 0.1 and nq.spread_pts == 15.0 and nq.slippage_pts == 5.0
    assert nq.commission == 0.0 and nq.swap_long_daily == -0.00022 and nq.swap_short_daily == -0.00005

    spx = get_cost_spec("SP500")
    assert spx.symbol == "USA500IDXUSD"
    assert spx.point_size == 0.1 and spx.spread_pts == 5.0 and spx.slippage_pts == 2.0
    assert spx.commission == 0.0 and spx.swap_long_daily == -0.00022 and spx.swap_short_daily == -0.00005

    # Legacy 3 symbols strictly untouched
    dax = get_cost_spec("DEUIDXEUR")
    assert (dax.point_size, dax.spread_pts, dax.slippage_pts, dax.commission, dax.swap_long_daily, dax.swap_short_daily) == (
        0.1, 15.0, 5.0, 0.0, -0.00018, -0.00005
    )
    xau = get_cost_spec("XAUUSD")
    assert (xau.point_size, xau.spread_pts, xau.slippage_pts, xau.commission, xau.swap_long_daily, xau.swap_short_daily) == (
        0.01, 25.0, 5.0, 0.00007, -0.00015, -0.00005
    )
    uj = get_cost_spec("USDJPY")
    assert (uj.point_size, uj.spread_pts, uj.slippage_pts, uj.commission, uj.swap_long_daily, uj.swap_short_daily) == (
        0.001, 8.0, 3.0, 0.00007, -0.00005, -0.00015
    )


# ── 2. NQ_IBS ───────────────────────────────────────────────────────────────

def test_nq_ibs_timing_dst_halfday_and_parity() -> None:
    """Verify winter EST & summer EDT 15:55 NY check, 15:56 execution, and half-day skip."""
    # Winter EST (UTC-5): 15:55 NY = 20:55 UTC, exec 15:56 NY = 20:56 UTC
    # Summer EDT (UTC-4): 15:55 NY = 19:55 UTC, exec 15:56 NY = 19:56 UTC
    for start_utc, exp_utc_hour in [
        ("2025-01-06 05:00:00", 20),  # Monday EST
        ("2025-07-07 04:00:00", 19),  # Monday EDT
    ]:
        df = make_synthetic_m1(start_utc, n_bars=3 * 1440, base_price=20000.0)
        arrays, st_athens = prepare_sim_inputs(df)
        ny = utc_ns_to_server_components(arrays["timestamps_ns"], tz_name="America/New_York")

        # Day 0 (Mon): wide range [19900, 20100], close at 19905 -> IBS = 0.025 < 0.10 -> LONG at 15:56 NY
        d0 = np.unique(ny.server_date_id)[0]
        d1 = np.unique(ny.server_date_id)[1]
        d2 = np.unique(ny.server_date_id)[2]
        m0 = ny.server_date_id == d0
        df.loc[m0, "high"] = 20100.0
        df.loc[m0, "low"] = 19900.0
        df.loc[m0, "close"] = 19905.0
        df.loc[m0, "open"] = 19910.0

        # Day 1 (Tue): drop afternoon bars >= 13:00 NY (simulate half-day) -> must be skipped!
        # Day 2 (Wed): range [19900, 20100], close at 20050 -> IBS = 0.75 > 0.50 -> EXIT at 15:56 NY
        m2 = ny.server_date_id == d2
        df.loc[m2, "high"] = 20100.0
        df.loc[m2, "low"] = 19900.0
        df.loc[m2, "close"] = 20050.0
        df.loc[m2, "open"] = 20040.0

        half_drop = (ny.server_date_id == d1) & (ny.minute_of_day >= 13 * 60)
        df = df.loc[~half_drop].reset_index(drop=True)
        arrays, st_athens = prepare_sim_inputs(df)

        sig = ibs_signals(arrays)
        long_idxs = np.flatnonzero(sig.action_type == ACTION_MARKET_LONG)
        exit_idxs = np.flatnonzero(sig.force_exit == 1)
        assert long_idxs.size == 1
        assert exit_idxs.size == 1

        e_ts = df["timestamp"].iloc[int(long_idxs[0])]
        x_ts = df["timestamp"].iloc[int(exit_idxs[0])]
        assert (e_ts.hour, e_ts.minute) == (exp_utc_hour, 56)
        assert (x_ts.hour, x_ts.minute) == (exp_utc_hour, 56)
        assert x_ts.date() == (e_ts + pd.Timedelta(days=2)).date()

        # Prefix invariance at check_idx + 1 (cut strictly after exec bar)
        cut = int(long_idxs[0]) + 5
        sig_pert = ibs_signals(prepare_sim_inputs(_perturb_future_inplace(df, cut))[0])
        _assert_signals_prefix_equal(sig, sig_pert, cut)

        # C++20 vs Numba equivalence
        _assert_cpp_numba_equal(arrays, st_athens, sig, get_cost_spec("USATECHIDXUSD"), 1.0)


def test_nq_ibs_sl_2xatr14_causal_and_stop_out() -> None:
    """Verify shifted daily ATR(14) * 2.0 stop placement and stop-out trigger."""
    # 25 calendar days starting Monday 2025-01-06 -> >= 17 weekdays
    df = make_synthetic_m1("2025-01-06 05:00:00", n_bars=25 * 1440, base_price=20000.0)
    arrays0, _ = prepare_sim_inputs(df)
    ny = utc_ns_to_server_components(arrays0["timestamps_ns"], tz_name="America/New_York")
    # Remove weekends
    df = df.loc[ny.weekday < 5].reset_index(drop=True)
    arrays0, _ = prepare_sim_inputs(df)
    ny = utc_ns_to_server_components(arrays0["timestamps_ns"], tz_name="America/New_York")

    u_days = np.unique(ny.server_date_id)
    # Give every day [0..14] exact True Range = 100.0 (high=20050, low=19950, open=close=20000)
    for d in u_days[:15]:
        md = ny.server_date_id == d
        df.loc[md, ["open", "high", "low", "close"]] = [20000.0, 20050.0, 19950.0, 20000.0]

    # Day 15: wide range [19800, 20200], close=19810 -> IBS=0.025 -> LONG at 15:56 NY with open=19820
    # Prior 14 completed days (days 1..14) each have TR=100 -> ATR(14)=100 -> SL = 19820 - 200 = 19620
    m15 = ny.server_date_id == u_days[15]
    df.loc[m15, ["open", "high", "low", "close"]] = [19820.0, 20200.0, 19800.0, 19810.0]
    exec_mask = m15 & (ny.minute_of_day == 15 * 60 + 56)
    df.loc[exec_mask, ["open", "high", "low", "close"]] = [19820.0, 19825.0, 19815.0, 19820.0]

    # Next day morning: crash below 19620 to trigger SL
    m16 = ny.server_date_id == u_days[16]
    df.loc[m16, ["open", "high", "low", "close"]] = [19600.0, 19610.0, 19550.0, 19580.0]

    arrays, st_athens = prepare_sim_inputs(df)
    sig = ibs_signals(arrays, sl_atr_mult=2.0, atr_days=14)
    long_idxs = np.flatnonzero(sig.action_type == ACTION_MARKET_LONG)
    assert long_idxs.size == 1
    idx = int(long_idxs[0])
    assert np.isclose(sig.long_sl_price[idx], 19820.0 - 2.0 * 100.0, atol=1e-12)

    res = run_simulation(arrays, st_athens, sig, get_cost_spec("USATECHIDXUSD"), cost_multiplier=0.0, backend="cpp")
    assert len(res.trades) == 1
    assert res.trades[0]["exit_reason"] == EXIT_SL
    _assert_cpp_numba_equal(arrays, st_athens, sig, get_cost_spec("USATECHIDXUSD"), 1.0)


# ── 3. XAU_ATR_BO ───────────────────────────────────────────────────────────

def test_xau_atr_bo_rules_sl_first_prefix_and_parity() -> None:
    """Verify 2.5*ATR(200) breakout, 0.75 close strength, 0.5%/3.5% SL/TP, and SL-first."""
    n_h = 220
    df = make_synthetic_m1("2025-01-06 00:00:00", n_bars=n_h, base_price=2000.0, freq="1h")
    # Hours 0..199: exact TR = 2.0 (high=2001, low=1999, open=close=2000) -> ATR(200) = 2.0
    for i in range(200):
        df.loc[i, ["open", "high", "low", "close"]] = [2000.0, 2001.0, 1999.0, 2000.0]

    # Hour 200: range=4.0 (<= 2.5*2.0=5.0) -> NO signal
    df.loc[200, ["open", "high", "low", "close"]] = [2000.0, 2004.0, 2000.0, 2003.9]
    # Hour 201: range=6.0 (> 5.0), weak close (2003.5-2000)/6 = 0.583 < 0.75 -> NO signal
    df.loc[201, ["open", "high", "low", "close"]] = [2000.0, 2006.0, 2000.0, 2003.5]
    # Hour 202: strong bullish breakout (range=6.0 > 5.04, close_str=(2005.2-2000)/6 = 0.867 >= 0.75) -> LONG at 203
    df.loc[202, ["open", "high", "low", "close"]] = [2000.0, 2006.0, 2000.0, 2005.2]
    # Hour 203: entry at 2005.0; touches BOTH SL (1994.975) and TP (2075.175) -> SL FIRST!
    df.loc[203, ["open", "high", "low", "close"]] = [2005.0, 2080.0, 1990.0, 2070.0]
    # Hour 208: strong bearish breakout (range=200? Let's make huge range=30.0 so > 2.5*ATR) -> SHORT at 209
    df.loc[208, ["open", "high", "low", "close"]] = [2030.0, 2030.0, 2000.0, 2004.0]
    df.loc[209, ["open", "high", "low", "close"]] = [2004.0, 2005.0, 2000.0, 2002.0]

    arrays, st = prepare_sim_inputs(df)
    sig = atr_bo_signals(arrays)
    long_idxs = np.flatnonzero(sig.action_type == ACTION_MARKET_LONG).tolist()
    short_idxs = np.flatnonzero(sig.action_type == ACTION_MARKET_SHORT).tolist()
    assert long_idxs == [203, 204]
    assert short_idxs == [209]

    assert np.isclose(sig.long_sl_price[203], 2005.0 * (1.0 - 0.005), atol=1e-12)
    assert np.isclose(sig.long_tp_price[203], 2005.0 * (1.0 + 0.035), atol=1e-12)
    assert np.isclose(sig.short_sl_price[209], 2004.0 * (1.0 + 0.005), atol=1e-12)
    assert np.isclose(sig.short_tp_price[209], 2004.0 * (1.0 - 0.035), atol=1e-12)

    res = run_simulation(arrays, st, sig, get_cost_spec("XAUUSD"), cost_multiplier=0.0, backend="cpp")
    assert res.trades[0]["exit_reason"] == EXIT_SL

    # Prefix invariance
    sig_pert = atr_bo_signals(prepare_sim_inputs(_perturb_future_inplace(df, 204))[0])
    _assert_signals_prefix_equal(sig, sig_pert, 204)

    # C++20 vs Numba equivalence
    _assert_cpp_numba_equal(arrays, st, sig, get_cost_spec("XAUUSD"), 1.0)


# ── 4. NQ_MOM12 / SP500_MOM12 ───────────────────────────────────────────────

def test_momentum_12m_warmup_continuous_hold_exit_prefix_and_parity() -> None:
    """16-month series across year-end: warmup, seamless hold, exit on <=0 mom, C++ parity."""
    # One bar per day on 2024-01-15 .. 2025-05-15 (17 distinct NY months: 0..16)
    month_dates = pd.date_range("2024-01-15 16:00:00", periods=17, freq="MS", tz="UTC") + pd.Timedelta(days=14)
    # Monthly closes:
    # m0..m12 = [100, 102, ..., 124], except m13 drops sharply so m14 vs m2 is negative
    m_closes = [100.0 + 2.0 * i for i in range(13)] + [130.0, 132.0, 90.0, 88.0]
    # Note:
    #   m=13 checks m_close[12]=124 > m_close[0]=100  -> LONG at m=13
    #   m=14 checks m_close[13]=130 > m_close[1]=102  -> LONG signal (stays open seamlessly!)
    #   m=15 checks m_close[14]=132 > m_close[2]=104  -> LONG signal (stays open seamlessly!)
    #   m=16 checks m_close[15]=90  > m_close[3]=106  -> FALSE -> force_exit at m=16!
    rows = []
    for dt, px in zip(month_dates, m_closes):
        rows.append({"timestamp": dt, "open": px, "high": px + 1.0, "low": px - 1.0, "close": px, "volume": 1.0})
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("ns")

    arrays, st = prepare_sim_inputs(df)
    sig = mom12_signals(arrays)
    long_idxs = np.flatnonzero(sig.action_type == ACTION_MARKET_LONG).tolist()
    exit_idxs = np.flatnonzero(sig.force_exit == 1).tolist()
    assert long_idxs == [13, 14, 15]
    assert exit_idxs == [16]

    res = run_simulation(arrays, st, sig, get_cost_spec("USA500IDXUSD"), cost_multiplier=0.0, backend="cpp")
    # Seamless continuous hold across months 13, 14, 15 -> strictly 1 trade!
    assert len(res.trades) == 1
    assert res.trades[0]["entry_idx"] == 13
    assert res.trades[0]["exit_idx"] == 16
    assert res.trades[0]["exit_reason"] == EXIT_TIME

    # Prefix invariance
    sig_pert = mom12_signals(prepare_sim_inputs(_perturb_future_inplace(df, 14))[0])
    _assert_signals_prefix_equal(sig, sig_pert, 14)

    # C++20 vs Numba equivalence (with real swaps on!)
    _assert_cpp_numba_equal(arrays, st, sig, get_cost_spec("USA500IDXUSD"), 1.0)


# ── 5. SP500_4H_FBR ─────────────────────────────────────────────────────────

def test_sp500_4h_fbr_winter_summer_rules_prefix_and_parity() -> None:
    """Verify ET box [02-06), sweep+retest [10-14), same-bar reject, 1/day cap, C++ parity."""
    for start_utc in [
        "2025-01-05 05:00:00",  # Winter EST
        "2025-07-06 04:00:00",  # Summer EDT
    ]:
        # 3 days: Day 0 warmup (gives >= 14 H1 bars for H1 ATR(14)), Day 1 Bearish FBR, Day 2 Bullish FBR
        df = make_synthetic_m1(start_utc, n_bars=3 * 1440, base_price=5000.0)
        arrays0, _ = prepare_sim_inputs(df)
        ny = utc_ns_to_server_components(arrays0["timestamps_ns"], tz_name="America/New_York")
        # Give constant base volatility so H1 ATR(14) = 10.0 across all bars
        df["high"] = 5005.0
        df["low"] = 4995.0
        df["open"] = 5000.0
        df["close"] = 5000.0

        # Ensure Day 1 and Day 2 are weekdays (Mon/Tue)
        weekdays = [d for d in np.unique(ny.server_date_id) if int(ny.weekday[ny.server_date_id == d][0]) < 5]
        d_bear, d_bull = weekdays[0], weekdays[1]

        # Day Bearish FBR:
        #   Box [02:00, 06:00) ET: [4990, 5010]
        mb = ny.server_date_id == d_bear
        mb_box = mb & (ny.minute_of_day >= 120) & (ny.minute_of_day < 360)
        df.loc[mb_box, ["open", "high", "low", "close"]] = [5000.0, 5010.0, 4990.0, 5000.0]
        #   07:00-07:14 ET: sweep above 5010 (high=5015), close inside (5005 < 5010) -> activates bear FBR
        mb_swp = mb & (ny.minute_of_day >= 420) & (ny.minute_of_day < 435)
        df.loc[mb_swp, ["open", "high", "low", "close"]] = [5005.0, 5015.0, 5000.0, 5005.0]
        #   09:00-09:14 ET: retest BEFORE 10:00 ET -> MUST NOT ENTER
        mb_early = mb & (ny.minute_of_day >= 540) & (ny.minute_of_day < 555)
        df.loc[mb_early, ["open", "high", "low", "close"]] = [5005.0, 5011.0, 5000.0, 5004.0]
        #   10:15-10:29 ET: valid retest (high=5010.5 >= 5010, close=5004 < 5010) -> SHORT at 10:30 ET
        mb_ret = mb & (ny.minute_of_day >= 615) & (ny.minute_of_day < 630)
        df.loc[mb_ret, ["open", "high", "low", "close"]] = [5005.0, 5010.5, 5000.0, 5004.0]
        #   11:15-11:29 ET: second retest -> MUST NOT ENTER (max 1 trade/day)
        mb_ret2 = mb & (ny.minute_of_day >= 675) & (ny.minute_of_day < 690)
        df.loc[mb_ret2, ["open", "high", "low", "close"]] = [5005.0, 5011.0, 5000.0, 5004.0]

        # Day Bullish FBR (also test same-bar sweep+retest rejection at 10:00-10:14 ET):
        mu = ny.server_date_id == d_bull
        mu_box = mu & (ny.minute_of_day >= 120) & (ny.minute_of_day < 360)
        df.loc[mu_box, ["open", "high", "low", "close"]] = [5000.0, 5010.0, 4990.0, 5000.0]
        #   10:00-10:14 ET: sweeps below 4990 and closes inside -> ONLY activates, MUST NOT enter same bar!
        mu_swp = mu & (ny.minute_of_day >= 600) & (ny.minute_of_day < 615)
        df.loc[mu_swp, ["open", "high", "low", "close"]] = [4995.0, 5000.0, 4985.0, 4995.0]
        #   10:30-10:44 ET: retests <= 4990 and closes > 4990 -> LONG at 10:45 ET
        mu_ret = mu & (ny.minute_of_day >= 630) & (ny.minute_of_day < 645)
        df.loc[mu_ret, ["open", "high", "low", "close"]] = [4995.0, 5000.0, 4989.5, 4996.0]

        arrays, st_athens = prepare_sim_inputs(df)
        sig = fbr_signals(arrays)
        short_idxs = np.flatnonzero(sig.action_type == ACTION_MARKET_SHORT)
        long_idxs = np.flatnonzero(sig.action_type == ACTION_MARKET_LONG)
        assert short_idxs.size == 1
        assert long_idxs.size == 1

        s_idx = int(short_idxs[0])
        l_idx = int(long_idxs[0])
        assert int(ny.minute_of_day[s_idx]) == 10 * 60 + 30
        assert int(ny.minute_of_day[l_idx]) == 10 * 60 + 45

        # SL = 4*ATR, TP = 2*ATR -> exact 2:1 SL:TP ratio ("target half")
        s_sl_d = sig.short_sl_price[s_idx] - arrays["open"][s_idx]
        s_tp_d = arrays["open"][s_idx] - sig.short_tp_price[s_idx]
        assert np.isclose(s_sl_d / s_tp_d, 2.0, atol=1e-12)
        l_sl_d = arrays["open"][l_idx] - sig.long_sl_price[l_idx]
        l_tp_d = sig.long_tp_price[l_idx] - arrays["open"][l_idx]
        assert np.isclose(l_sl_d / l_tp_d, 2.0, atol=1e-12)

        # Prefix invariance
        cut = s_idx + 5
        sig_pert = fbr_signals(prepare_sim_inputs(_perturb_future_inplace(df, cut))[0])
        _assert_signals_prefix_equal(sig, sig_pert, cut)

        # C++20 vs Numba equivalence
        _assert_cpp_numba_equal(arrays, st_athens, sig, get_cost_spec("USA500IDXUSD"), 1.0)
