"""TDD tests for exact Bid/Ask triggering, fills, trailing stops, and zero double-spread."""

from __future__ import annotations

import numpy as np

from engine.costs import InstrumentCostSpec
from engine.simulator import (
    ACTION_BUY_STOP,
    ACTION_MARKET_LONG,
    ACTION_MARKET_SHORT,
    EXIT_SL,
    EXIT_TP,
    EXIT_TRAILING_SL,
    run_simulation,
)
from strategies.base import empty_signals
from tests.conftest import make_synthetic_m1, prepare_sim_inputs


def _zero_cost(symbol: str = "TEST", spread_pts: float = 0.0) -> InstrumentCostSpec:
    return InstrumentCostSpec(
        symbol=symbol,
        point_size=0.01,
        spread_pts=spread_pts,
        slippage_pts=0.0,
        commission=0.0,
        swap_long_daily=0.0,
        swap_short_daily=0.0,
        swap_3x_weekday=2,
    )


def test_short_sl_triggers_on_ask_high_not_bid_high() -> None:
    """Short SL must trigger when Ask high touches SL even if Bid high stays below SL."""
    df = make_synthetic_m1("2025-01-06 10:00:00", n_bars=4, base_price=100.0)
    # Bar 0: enter Short at Bid open = 100.0, SL = 100.50
    df["ask_open"] = df["open"] + 0.10
    df["ask_high"] = df["high"] + 0.10
    df["ask_low"] = df["low"] + 0.10
    df["ask_close"] = df["close"] + 0.10
    # Bar 1: Bid high = 100.40 (< 100.50), Ask high = 100.55 (>= 100.50) -> MUST stop out!
    df.loc[1, ["open", "high", "low", "close"]] = [100.0, 100.40, 99.90, 100.10]
    df.loc[1, ["ask_open", "ask_high", "ask_low", "ask_close"]] = [100.10, 100.55, 100.00, 100.20]

    arrays, st = prepare_sim_inputs(df)
    sig = empty_signals(len(df))
    sig.action_type[0] = ACTION_MARKET_SHORT
    sig.short_sl_price[0] = 100.50

    res = run_simulation(arrays, st, sig, _zero_cost(), cost_multiplier=1.0)
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr["exit_reason"] == EXIT_SL
    assert tr["exit_idx"] == 1
    assert np.isclose(tr["raw_entry_price"], 100.0, atol=1e-12)
    assert np.isclose(tr["raw_exit_price"], 100.50, atol=1e-12)


def test_short_tp_does_not_trigger_on_bid_low_when_ask_low_misses() -> None:
    """Short TP must NOT trigger when only Bid low reaches TP while Ask low misses."""
    df = make_synthetic_m1("2025-01-06 10:00:00", n_bars=4, base_price=100.0)
    df["ask_open"] = df["open"] + 0.30
    df["ask_high"] = df["high"] + 0.30
    df["ask_low"] = df["low"] + 0.30
    df["ask_close"] = df["close"] + 0.30
    # Bar 1: Bid low = 98.90 (<= TP 99.00), Ask low = 99.20 (> TP 99.00) -> MUST NOT TP!
    df.loc[1, ["open", "high", "low", "close"]] = [100.0, 100.0, 98.90, 99.60]
    df.loc[1, ["ask_open", "ask_high", "ask_low", "ask_close"]] = [100.30, 100.30, 99.20, 99.90]
    # Bars 2-3 stay away from TP
    for i in (2, 3):
        df.loc[i, ["open", "high", "low", "close"]] = [99.60, 99.80, 99.50, 99.70]
        df.loc[i, ["ask_open", "ask_high", "ask_low", "ask_close"]] = [99.90, 100.10, 99.80, 100.00]

    arrays, st = prepare_sim_inputs(df)
    sig = empty_signals(len(df))
    sig.action_type[0] = ACTION_MARKET_SHORT
    sig.short_tp_price[0] = 99.00

    res = run_simulation(arrays, st, sig, _zero_cost(), cost_multiplier=1.0)
    assert len(res.trades) == 1
    assert res.trades[0]["exit_reason"] != EXIT_TP
    assert res.trades[0]["exit_idx"] == 3
    # Closes at Ask close on final bar (100.00)
    assert np.isclose(res.trades[0]["raw_exit_price"], 100.00, atol=1e-12)


def test_buy_stop_triggers_on_ask_high_not_bid_high() -> None:
    """Buy Stop must trigger and fill on Ask high even when Bid high stays below."""
    df = make_synthetic_m1("2025-01-06 10:00:00", n_bars=4, base_price=100.0)
    df["ask_open"] = df["open"] + 0.20
    df["ask_high"] = df["high"] + 0.20
    df["ask_low"] = df["low"] + 0.20
    df["ask_close"] = df["close"] + 0.20
    # Bar 1: Bid high = 100.40 (< 100.50), Ask high = 100.60 (>= 100.50) -> MUST fill Buy Stop at 100.50!
    df.loc[1, ["open", "high", "low", "close"]] = [100.0, 100.40, 99.90, 100.20]
    df.loc[1, ["ask_open", "ask_high", "ask_low", "ask_close"]] = [100.20, 100.60, 100.10, 100.40]

    arrays, st = prepare_sim_inputs(df)
    sig = empty_signals(len(df))
    sig.action_type[0] = ACTION_BUY_STOP
    sig.buy_stop_price[0] = 100.50

    res = run_simulation(arrays, st, sig, _zero_cost(), cost_multiplier=1.0)
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr["direction"] == 1
    assert tr["entry_idx"] == 1
    assert np.isclose(tr["raw_entry_price"], 100.50, atol=1e-12)
    assert np.isclose(tr["entry_price"], 100.50, atol=1e-12)


def test_flat_price_spread_paid_exactly_once_long_and_short() -> None:
    """On a flat market, spread S must be paid exactly ONCE for both Long and Short (no double-count)."""
    # 1. Explicit Ask = Bid + 0.20, plus crossed quote on bar 1 (Ask < Bid -> clamped to 0)
    df = make_synthetic_m1("2025-01-06 10:00:00", n_bars=4, base_price=100.0)
    df["ask_open"] = df["open"] + 0.20
    df["ask_high"] = df["high"] + 0.20
    df["ask_low"] = df["low"] + 0.20
    df["ask_close"] = df["close"] + 0.20
    # Bar 2 has a crossed quote: Ask = 99.80 < Bid = 100.00 -> must clamp Ask_m = Bid = 100.00
    df.loc[2, ["ask_open", "ask_high", "ask_low", "ask_close"]] = 99.80

    arrays, st = prepare_sim_inputs(df)
    spec = _zero_cost(spread_pts=20.0)  # 0.20 fallback spread

    # Long (explicit Ask): enters at 100.20, exits at Bid 100.00 -> PnL = -0.20 / 100.20
    sig_l = empty_signals(len(df))
    sig_l.action_type[0] = ACTION_MARKET_LONG
    sig_l.force_exit[1] = 1
    res_l = run_simulation(arrays, st, sig_l, spec, cost_multiplier=1.0)
    assert np.isclose(res_l.trades[0]["entry_price"], 100.20, atol=1e-12)
    assert np.isclose(res_l.trades[0]["exit_price"], 100.00, atol=1e-12)
    assert np.isclose(res_l.trades[0]["net_return"], -0.20 / 100.20, atol=1e-12)

    # Short (explicit Ask): enters at Bid 100.00, exits at Ask 100.20 -> PnL = -0.20 / 100.00
    sig_s = empty_signals(len(df))
    sig_s.action_type[0] = ACTION_MARKET_SHORT
    sig_s.force_exit[1] = 1
    res_s = run_simulation(arrays, st, sig_s, spec, cost_multiplier=1.0)
    assert np.isclose(res_s.trades[0]["entry_price"], 100.00, atol=1e-12)
    assert np.isclose(res_s.trades[0]["exit_price"], 100.20, atol=1e-12)
    assert np.isclose(res_s.trades[0]["net_return"], -0.20 / 100.00, atol=1e-12)

    # Short exiting on crossed-quote bar 2 must clamp Ask_m >= Bid (0 spread, NOT credit +0.20!)
    sig_c = empty_signals(len(df))
    sig_c.action_type[0] = ACTION_MARKET_SHORT
    sig_c.force_exit[2] = 1
    res_c = run_simulation(arrays, st, sig_c, spec, cost_multiplier=1.0)
    assert np.isclose(res_c.trades[0]["exit_price"], 100.00, atol=1e-12)
    assert np.isclose(res_c.trades[0]["net_return"], 0.0, atol=1e-12)

    # 2. Cost multiplier scaling on explicit Ask: m=2.0 -> Ask_m = 100.00 + 2 * 0.20 = 100.40
    res_l2 = run_simulation(arrays, st, sig_l, spec, cost_multiplier=2.0)
    res_s2 = run_simulation(arrays, st, sig_s, spec, cost_multiplier=2.0)
    assert np.isclose(res_l2.trades[0]["entry_price"], 100.40, atol=1e-12)
    assert np.isclose(res_l2.trades[0]["net_return"], -0.40 / 100.40, atol=1e-12)
    assert np.isclose(res_s2.trades[0]["exit_price"], 100.40, atol=1e-12)
    assert np.isclose(res_s2.trades[0]["net_return"], -0.40 / 100.00, atol=1e-12)

    # 3. Fallback (no ask_* columns): Ask_m = Bid + m * spread_price
    df_bid = make_synthetic_m1("2025-01-06 10:00:00", n_bars=4, base_price=100.0)
    arr_b, st_b = prepare_sim_inputs(df_bid)
    rb_l = run_simulation(arr_b, st_b, sig_l, spec, cost_multiplier=1.0)
    rb_s = run_simulation(arr_b, st_b, sig_s, spec, cost_multiplier=1.0)
    assert np.isclose(rb_l.trades[0]["net_return"], -0.20 / 100.20, atol=1e-12)
    assert np.isclose(rb_s.trades[0]["net_return"], -0.20 / 100.00, atol=1e-12)


def test_short_gap_up_sl_fills_at_ask_open() -> None:
    """Short gap-up SL: when ask_open >= sl while bid_open < sl, exit at ask_open."""
    df = make_synthetic_m1("2025-01-06 10:00:00", n_bars=4, base_price=100.0)
    df["ask_open"] = df["open"] + 0.10
    df["ask_high"] = df["high"] + 0.10
    df["ask_low"] = df["low"] + 0.10
    df["ask_close"] = df["close"] + 0.10
    # Bar 1: bid_open = 100.40 (< SL 100.50), ask_open = 100.75 (>= SL 100.50) -> fill at 100.75!
    df.loc[1, ["open", "high", "low", "close"]] = [100.40, 100.45, 100.30, 100.35]
    df.loc[1, ["ask_open", "ask_high", "ask_low", "ask_close"]] = [100.75, 100.80, 100.65, 100.70]

    arrays, st = prepare_sim_inputs(df)
    sig = empty_signals(len(df))
    sig.action_type[0] = ACTION_MARKET_SHORT
    sig.short_sl_price[0] = 100.50

    res = run_simulation(arrays, st, sig, _zero_cost(), cost_multiplier=1.0)
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr["exit_reason"] == EXIT_SL
    assert tr["exit_idx"] == 1
    assert np.isclose(tr["raw_exit_price"], 100.75, atol=1e-12)
    assert np.isclose(tr["exit_price"], 100.75, atol=1e-12)


def test_short_trailing_tracks_ask_low_and_cpp_numba_parity() -> None:
    """Short trailing trough tracks Ask low (not Bid low) and matches across cpp/numba/python."""
    df = make_synthetic_m1("2025-01-06 10:00:00", n_bars=5, base_price=2000.0)
    # Default spread = 2.0
    df["ask_open"] = df["open"] + 2.0
    df["ask_high"] = df["high"] + 2.0
    df["ask_low"] = df["low"] + 2.0
    df["ask_close"] = df["close"] + 2.0
    # Bar 1: Bid low drops to 1989 (-11, would trigger if using Bid), Ask low = 1991 (-9 < act 10) -> NO trail yet!
    df.loc[1, ["open", "high", "low", "close"]] = [2000.0, 2000.0, 1989.0, 1993.0]
    df.loc[1, ["ask_open", "ask_high", "ask_low", "ask_close"]] = [2002.0, 2002.0, 1991.0, 1995.0]
    # Bar 2: Ask low drops to 1985 (-15 >= act 10) -> activates trailing, SL = 1985 + 10 = 1995
    df.loc[2, ["open", "high", "low", "close"]] = [1993.0, 1993.0, 1983.0, 1986.0]
    df.loc[2, ["ask_open", "ask_high", "ask_low", "ask_close"]] = [1995.0, 1995.0, 1985.0, 1988.0]
    # Bar 3: Ask high rebounds to 1995.5 (>= trail SL 1995) -> exits TRAILING_SL at 1995.0
    df.loc[3, ["open", "high", "low", "close"]] = [1986.0, 1993.5, 1986.0, 1993.0]
    df.loc[3, ["ask_open", "ask_high", "ask_low", "ask_close"]] = [1988.0, 1995.5, 1988.0, 1995.0]

    arrays, st = prepare_sim_inputs(df)
    sig = empty_signals(len(df))
    sig.action_type[0] = ACTION_MARKET_SHORT
    sig.short_sl_price[0] = 2015.0
    sig.short_tp_price[0] = 1970.0
    sig.trail_activation_dist[0] = 10.0
    sig.trail_offset_dist[0] = 10.0

    spec = _zero_cost()
    r_cpp = run_simulation(arrays, st, sig, spec, cost_multiplier=1.0, backend="cpp")
    r_nb = run_simulation(arrays, st, sig, spec, cost_multiplier=1.0, backend="numba")
    r_py = run_simulation(arrays, st, sig, spec, cost_multiplier=1.0, backend="python")

    for res in (r_cpp, r_nb, r_py):
        assert len(res.trades) == 1
        assert res.trades[0]["exit_reason"] == EXIT_TRAILING_SL
        assert np.isclose(res.trades[0]["raw_exit_price"], 1995.0, atol=1e-12)
        assert np.isclose(res.trades[0]["net_return"], 5.0 / 2000.0, atol=1e-12)


def test_merge_bid_ask_day_no_bfill_and_counts_missing_and_crossed() -> None:
    """merge_bid_ask_day must never ffill/bfill and must audit missing & any-OHLC crossed quotes."""
    import pandas as pd

    from data.fetch_dukascopy import merge_bid_ask_day

    bid_df = make_synthetic_m1("2025-01-06 10:00:00", n_bars=5, base_price=100.0)
    bid_df.loc[:, ["open", "high", "low", "close"]] = [
        [100.0, 100.5, 99.5, 100.2],   # bar 0: missing Ask (must NOT bfill from bar 1)
        [100.2, 100.6, 100.0, 100.4],  # bar 1: valid Ask (+0.15)
        [100.4, 100.8, 100.1, 100.5],  # bar 2: missing Ask (must NOT ffill/bfill)
        [100.5, 100.9, 100.2, 100.6],  # bar 3: crossed ONLY on ask_low < low (raw kept)
        [100.6, 101.0, 100.3, 100.7],  # bar 4: missing Ask at end
    ]
    ask_df = pd.DataFrame(
        {
            "timestamp": [bid_df["timestamp"].iloc[1], bid_df["timestamp"].iloc[3]],
            "ask_open": [100.35, 100.65],
            "ask_high": [100.75, 101.05],
            "ask_low": [100.15, 100.10],  # bar 3: 100.10 < bid low 100.20 (crossed!)
            "ask_close": [100.55, 100.75],
        }
    )

    merged, stats = merge_bid_ask_day(bid_df, ask_df, default_spread=0.25)
    assert stats["total_bars"] == 5
    assert stats["missing_ask_bars"] == 3
    assert stats["missing_ask_days"] == 0
    assert stats["crossed_any_bars"] == 1
    assert stats["crossed_low_bars"] == 1
    assert stats["crossed_open_bars"] == 0
    assert stats["crossed_high_bars"] == 0
    assert stats["crossed_close_bars"] == 0

    # Bars 0, 2, 4 must equal Bid + default_spread (0.25)
    for idx in (0, 2, 4):
        assert np.isclose(merged.loc[idx, "ask_open"], bid_df.loc[idx, "open"] + 0.25, atol=1e-12)
        assert np.isclose(merged.loc[idx, "ask_high"], bid_df.loc[idx, "high"] + 0.25, atol=1e-12)
        assert np.isclose(merged.loc[idx, "ask_low"], bid_df.loc[idx, "low"] + 0.25, atol=1e-12)
        assert np.isclose(merged.loc[idx, "ask_close"], bid_df.loc[idx, "close"] + 0.25, atol=1e-12)

    # Bar 3 raw crossed quote is preserved in Parquet (clamping happens at runtime)
    assert np.isclose(merged.loc[3, "ask_low"], 100.10, atol=1e-12)

    # Changing future Ask bar 1 must NOT change imputed bar 0 Ask (strictly causal)
    ask_df_alt = ask_df.copy()
    ask_df_alt.loc[0, ["ask_open", "ask_high", "ask_low", "ask_close"]] = [120.0, 121.0, 119.0, 120.5]
    merged_alt, _ = merge_bid_ask_day(bid_df, ask_df_alt, default_spread=0.25)
    assert np.isclose(merged_alt.loc[0, "ask_open"], merged.loc[0, "ask_open"], atol=1e-12)
    assert np.isclose(merged_alt.loc[0, "ask_close"], merged.loc[0, "ask_close"], atol=1e-12)

    # Single-column crossed ask_high < high is also counted
    ask_df_h = pd.DataFrame(
        {
            "timestamp": [bid_df["timestamp"].iloc[1]],
            "ask_open": [100.35],
            "ask_high": [100.50],  # < bid high 100.60
            "ask_low": [100.15],
            "ask_close": [100.55],
        }
    )
    _, stats_h = merge_bid_ask_day(bid_df, ask_df_h, default_spread=0.25)
    assert stats_h["crossed_any_bars"] == 1
    assert stats_h["crossed_high_bars"] == 1

    # ask_df=None -> all bars missing, missing_ask_days=1, filled with Bid + default_spread
    merged_none, stats_none = merge_bid_ask_day(bid_df, None, default_spread=0.25)
    assert stats_none["missing_ask_bars"] == 5
    assert stats_none["missing_ask_days"] == 1
    assert stats_none["crossed_any_bars"] == 0
    assert np.allclose(merged_none["ask_close"], bid_df["close"] + 0.25, atol=1e-12)
