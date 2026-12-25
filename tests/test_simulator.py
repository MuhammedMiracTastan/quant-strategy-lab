"""Unit tests for the Numba simulation kernel and broker cost model."""

from __future__ import annotations

import numpy as np

from engine.costs import InstrumentCostSpec
from engine.simulator import (
    ACTION_MARKET_LONG,
    ACTION_MARKET_SHORT,
    ACTION_OCO_STOP,
    EXIT_SL,
    EXIT_TP,
    EXIT_TRAILING_SL,
    run_simulation,
)
from strategies.base import empty_signals
from tests.conftest import make_synthetic_m1, prepare_sim_inputs


def _zero_cost(symbol: str = "TEST") -> InstrumentCostSpec:
    return InstrumentCostSpec(
        symbol=symbol,
        point_size=0.01,
        spread_pts=0.0,
        slippage_pts=0.0,
        commission=0.0,
        swap_long_daily=0.0,
        swap_short_daily=0.0,
        swap_3x_weekday=2,
    )


def test_oco_cancellation() -> None:
    """Buy Stop filling must immediately cancel Sell Stop even if price later drops."""
    df = make_synthetic_m1("2025-01-06 06:00:00", n_bars=6, base_price=150.0)
    # Bar 0: stays inside [149, 151]
    df.loc[0, ["open", "high", "low", "close"]] = [150.0, 150.5, 149.5, 150.2]
    # Bar 1: breaks above Buy Stop (151.0), fills Long at 151.0 (cancels Sell Stop at 149.0)
    df.loc[1, ["open", "high", "low", "close"]] = [150.4, 151.3, 150.3, 151.2]
    # Bar 2: crashes through 149.0 (hits Long SL at 149.0 — must NOT open Short!)
    df.loc[2, ["open", "high", "low", "close"]] = [151.0, 151.0, 148.5, 148.7]
    # Bars 3..5: stay low
    for i in range(3, 6):
        df.loc[i, ["open", "high", "low", "close"]] = [148.7, 148.8, 148.0, 148.2]

    arrays, st = prepare_sim_inputs(df)
    sig = empty_signals(len(df))
    sig.action_type[0] = ACTION_OCO_STOP
    sig.buy_stop_price[0] = 151.0
    sig.sell_stop_price[0] = 149.0
    sig.long_sl_price[0] = 149.0
    sig.short_sl_price[0] = 151.0

    res = run_simulation(arrays, st, sig, _zero_cost())
    assert len(res.trades) == 1, "OCO must cancel opposite Sell Stop; only 1 trade allowed."
    tr = res.trades[0]
    assert tr["direction"] == 1
    assert tr["exit_reason"] == EXIT_SL
    assert np.isclose(tr["raw_entry_price"], 151.0)
    assert np.isclose(tr["raw_exit_price"], 149.0)


def test_same_bar_sl_before_tp_long_and_short() -> None:
    """When one M1 bar touches both SL and TP, SL must ALWAYS trigger first."""
    # LONG case
    df_l = make_synthetic_m1("2025-01-06 10:00:00", n_bars=3, base_price=100.0)
    df_l.loc[1, ["open", "high", "low", "close"]] = [100.0, 102.0, 98.0, 101.0]
    arrays_l, st_l = prepare_sim_inputs(df_l)
    sig_l = empty_signals(len(df_l))
    sig_l.action_type[0] = ACTION_MARKET_LONG
    sig_l.long_sl_price[0] = 99.0
    sig_l.long_tp_price[0] = 101.0
    res_l = run_simulation(arrays_l, st_l, sig_l, _zero_cost())
    assert len(res_l.trades) == 1
    assert res_l.trades[0]["exit_reason"] == EXIT_SL
    assert np.isclose(res_l.trades[0]["raw_exit_price"], 99.0)

    # SHORT case
    df_s = make_synthetic_m1("2025-01-06 10:00:00", n_bars=3, base_price=100.0)
    df_s.loc[1, ["open", "high", "low", "close"]] = [100.0, 102.0, 98.0, 99.0]
    arrays_s, st_s = prepare_sim_inputs(df_s)
    sig_s = empty_signals(len(df_s))
    sig_s.action_type[0] = ACTION_MARKET_SHORT
    sig_s.short_sl_price[0] = 101.0
    sig_s.short_tp_price[0] = 99.0
    res_s = run_simulation(arrays_s, st_s, sig_s, _zero_cost())
    assert len(res_s.trades) == 1
    assert res_s.trades[0]["exit_reason"] == EXIT_SL
    assert np.isclose(res_s.trades[0]["raw_exit_price"], 101.0)


def test_trailing_stop_activation_long_and_short() -> None:
    """Trailing stop stays inactive below +0.5%, activates at +0.5%, and ratchets."""
    # LONG: entry 2000, SL 1990 (-0.5%), TP 2020 (+1.0%), trail_act=10 (+0.5%), trail_off=10
    df_l = make_synthetic_m1("2025-01-06 10:00:00", n_bars=5, base_price=2000.0)
    # Bar 1: +0.4% (below activation) -> trailing NOT active yet
    df_l.loc[1, ["open", "high", "low", "close"]] = [2000.0, 2008.0, 2000.0, 2006.0]
    # Bar 2: rallies to 2016 (+0.8%) -> activates trailing, ratchets SL to 2006
    df_l.loc[2, ["open", "high", "low", "close"]] = [2006.0, 2016.0, 2006.0, 2015.0]
    # Bar 3: pulls back to 2005 -> hits ratcheted trailing SL at 2006 (profit!)
    df_l.loc[3, ["open", "high", "low", "close"]] = [2015.0, 2015.0, 2005.0, 2005.5]

    arrays_l, st_l = prepare_sim_inputs(df_l)
    sig_l = empty_signals(len(df_l))
    sig_l.action_type[0] = ACTION_MARKET_LONG
    sig_l.long_sl_price[0] = 1990.0
    sig_l.long_tp_price[0] = 2020.0
    sig_l.trail_activation_dist[0] = 10.0
    sig_l.trail_offset_dist[0] = 10.0

    res_l = run_simulation(arrays_l, st_l, sig_l, _zero_cost())
    assert len(res_l.trades) == 1
    tr_l = res_l.trades[0]
    assert tr_l["exit_reason"] == EXIT_TRAILING_SL
    assert np.isclose(tr_l["raw_exit_price"], 2006.0)
    assert tr_l["net_return"] > 0.0

    # SHORT: mirror test
    df_s = make_synthetic_m1("2025-01-06 10:00:00", n_bars=5, base_price=2000.0)
    df_s.loc[1, ["open", "high", "low", "close"]] = [2000.0, 2000.0, 1992.0, 1994.0]
    df_s.loc[2, ["open", "high", "low", "close"]] = [1994.0, 1994.0, 1984.0, 1985.0]
    df_s.loc[3, ["open", "high", "low", "close"]] = [1985.0, 1995.0, 1985.0, 1994.5]

    arrays_s, st_s = prepare_sim_inputs(df_s)
    sig_s = empty_signals(len(df_s))
    sig_s.action_type[0] = ACTION_MARKET_SHORT
    sig_s.short_sl_price[0] = 2010.0
    sig_s.short_tp_price[0] = 1980.0
    sig_s.trail_activation_dist[0] = 10.0
    sig_s.trail_offset_dist[0] = 10.0

    res_s = run_simulation(arrays_s, st_s, sig_s, _zero_cost())
    assert len(res_s.trades) == 1
    tr_s = res_s.trades[0]
    assert tr_s["exit_reason"] == EXIT_TRAILING_SL
    assert np.isclose(tr_s["raw_exit_price"], 1994.0)
    assert tr_s["net_return"] > 0.0


def test_trailing_does_not_activate_on_tp_skip_or_below_threshold() -> None:
    """Pullback after peak < activation must hit original SL, not TRAILING_SL."""
    df = make_synthetic_m1("2025-01-06 10:00:00", n_bars=4, base_price=1000.0)
    df.loc[1, ["open", "high", "low", "close"]] = [1000.0, 1004.0, 1000.0, 1003.0]  # +0.4%
    df.loc[2, ["open", "high", "low", "close"]] = [1003.0, 1003.0, 994.0, 995.0]  # hits original SL 995

    arrays, st = prepare_sim_inputs(df)
    sig = empty_signals(len(df))
    sig.action_type[0] = ACTION_MARKET_LONG
    sig.long_sl_price[0] = 995.0
    sig.long_tp_price[0] = 1010.0
    sig.trail_activation_dist[0] = 5.0
    sig.trail_offset_dist[0] = 5.0

    res = run_simulation(arrays, st, sig, _zero_cost())
    assert res.trades[0]["exit_reason"] == EXIT_SL
    assert np.isclose(res.trades[0]["raw_exit_price"], 995.0)


def test_cost_multipliers_and_wednesday_3x_swap() -> None:
    """Verify exact 0x/1x/2x cost scaling and 3x Wednesday swap rollover."""
    # Hold from Wednesday 2025-01-08 12:00 UTC to Thursday 2025-01-09 12:00 UTC
    df = make_synthetic_m1("2025-01-08 12:00:00", n_bars=25, base_price=100.0, freq="1h")
    arrays, st = prepare_sim_inputs(df)
    sig = empty_signals(len(df))
    sig.action_type[0] = ACTION_MARKET_LONG
    sig.force_exit[24] = 1

    spec = InstrumentCostSpec(
        symbol="TEST",
        point_size=0.01,
        spread_pts=10.0,      # 0.10 price
        slippage_pts=5.0,     # 0.05 one-way -> 0.10 round-trip
        commission=0.001,     # 0.10 price on 100.0
        swap_long_daily=-0.002,  # -0.20 * 3 (Wed rollover) = 0.60 swap cost
        swap_short_daily=0.0,
        swap_3x_weekday=2,
    )

    r0 = run_simulation(arrays, st, sig, spec, cost_multiplier=0.0)
    r1 = run_simulation(arrays, st, sig, spec, cost_multiplier=1.0)
    r2 = run_simulation(arrays, st, sig, spec, cost_multiplier=2.0)

    # Exact Bid/Ask fill accounting on flat Bid=100.00:
    # 1x: Long enters Ask=100.10, exits Bid=100.00; slip=0.05/side, comm=0.001*100.10, swap=0.002*3*100.10
    # 2x: Long enters Ask=100.20, exits Bid=100.00; slip=0.10/side, comm=0.002*100.20, swap=0.004*3*100.20
    assert np.isclose(r0.trades[0]["net_return"], 0.0, atol=1e-12)
    assert np.isclose(r1.trades[0]["raw_entry_price"], 100.10, atol=1e-12)
    assert np.isclose(r1.trades[0]["swap_cost"], 0.002 * 3.0 * 100.10, atol=1e-12)
    assert np.isclose(r1.trades[0]["net_return"], (-0.10 - 0.10 - 0.001 * 100.10 - 0.002 * 3.0 * 100.10) / 100.10, atol=1e-12)
    assert np.isclose(r2.trades[0]["raw_entry_price"], 100.20, atol=1e-12)
    assert np.isclose(r2.trades[0]["net_return"], (-0.20 - 0.20 - 0.002 * 100.20 - 0.004 * 3.0 * 100.20) / 100.20, atol=1e-12)
