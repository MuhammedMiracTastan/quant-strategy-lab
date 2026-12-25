"""Unit tests for all three systematic anomaly strategies and DST timing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.costs import InstrumentCostSpec
from engine.simulator import ACTION_MARKET_LONG, ACTION_MARKET_SHORT, ACTION_OCO_STOP, run_simulation
from strategies.channel_breakout import generate_signals as cb_signals
from strategies.daily_range_breakout import generate_signals as drb_signals
from strategies.turnaround_tuesday import generate_signals as tt_signals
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


def test_channel_breakout_one_trade_per_breakout() -> None:
    """No second entry while H1 closes stay outside; re-arm after returning inside."""
    # Build 20 H1 bars of M1 data (1 bar per hour via 1h freq is fine because H1 groups by hour)
    n_h = 20
    df = make_synthetic_m1("2025-01-06 00:00:00", n_bars=n_h, base_price=100.0, freq="1h")
    # First 5 hours: channel [99, 101]
    for i in range(5):
        df.loc[i, ["open", "high", "low", "close"]] = [100.0, 101.0, 99.0, 100.0]
    # Hour 5: breakout close=102 > 101 -> triggers Long at bar 6
    df.loc[5, ["open", "high", "low", "close"]] = [100.5, 102.5, 100.0, 102.0]
    # Hours 6, 7: stay ABOVE prior 5h high (keep pushing slightly) -> NO new Long signal!
    df.loc[6, ["open", "high", "low", "close"]] = [102.0, 103.5, 101.8, 103.2]
    df.loc[7, ["open", "high", "low", "close"]] = [103.2, 104.5, 103.0, 104.2]
    # Hour 8: closes back inside prior 5h channel [99, 104.5] -> RESETS breakout state!
    df.loc[8, ["open", "high", "low", "close"]] = [104.2, 104.3, 102.0, 102.5]
    # Hour 9..13: flat inside [101, 104.5] -> channel shrinks to [101, 104.5]
    for i in range(9, 14):
        df.loc[i, ["open", "high", "low", "close"]] = [102.0, 103.0, 101.0, 102.0]
    # Hour 14: new breakout above 103.0 -> triggers 2nd Long at bar 15!
    df.loc[14, ["open", "high", "low", "close"]] = [102.0, 104.0, 102.0, 103.8]
    # Hour 15..19: flat
    for i in range(15, 20):
        df.loc[i, ["open", "high", "low", "close"]] = [103.8, 104.0, 103.5, 103.8]

    arrays, st = prepare_sim_inputs(df)
    sig = cb_signals(arrays, st, lookback_hours=5)

    long_idxs = np.flatnonzero(sig.action_type == ACTION_MARKET_LONG).tolist()
    short_idxs = np.flatnonzero(sig.action_type == ACTION_MARKET_SHORT).tolist()
    assert long_idxs == [6, 15], f"Expected entries at [6, 15], got {long_idxs}"
    assert short_idxs == []


def test_turnaround_tuesday_timing_and_dst() -> None:
    """Verify Monday 09:05 EET/EEST entry & Tuesday 22:55 exit across winter & summer DST."""
    # Test both winter (EET = UTC+2 -> 09:05 server = 07:05 UTC, 22:55 server = 20:55 UTC)
    # and summer (EEST = UTC+3 -> 09:05 server = 06:05 UTC, 22:55 server = 19:55 UTC)
    for start_monday_utc, expected_entry_hour_utc, expected_exit_hour_utc in [
        ("2025-01-06 00:00:00", 7, 20),  # Winter EET (UTC+2)
        ("2025-07-07 00:00:00", 6, 19),  # Summer EEST (UTC+3)
    ]:
        # Create 3 prior days + Mon + Tue at 1-minute resolution -> 5 days = 7200 bars
        start_ts = pd.Timestamp(start_monday_utc, tz="UTC") - pd.Timedelta(days=3)
        df = make_synthetic_m1(str(start_ts), n_bars=5 * 1440, base_price=20000.0)
        arrays, st = prepare_sim_inputs(df)
        # Drop Monday/Tuesday prices below SMA(2) = 20000.0
        mon_mask = (st.weekday == 0)
        df.loc[mon_mask, ["open", "high", "low", "close"]] = 19800.0
        arrays, st = prepare_sim_inputs(df)

        sig = tt_signals(arrays, st, sma_days=2, entry_hour=9, entry_minute=5, exit_hour=22, exit_minute=55)

        entry_hits = np.flatnonzero(sig.action_type == ACTION_MARKET_LONG)
        assert entry_hits.size == 1
        e_ts = df["timestamp"].iloc[int(entry_hits[0])]
        assert e_ts.hour == expected_entry_hour_utc and e_ts.minute == 5

        tue_exit_hits = np.flatnonzero((st.weekday == 1) & (sig.force_exit == 1))
        assert tue_exit_hits.size == 1
        x_ts = df["timestamp"].iloc[int(tue_exit_hits[0])]
        assert x_ts.hour == expected_exit_hour_utc and x_ts.minute == 55


def test_daily_range_breakout_window_and_forced_exit() -> None:
    """Range must use strictly 00:00-05:59 server time, place OCO at 06:00, exit at 21:00."""
    # Monday 2025-01-06 in Europe/Athens (UTC+2): 00:00 server = 2025-01-05 22:00 UTC
    df = make_synthetic_m1("2025-01-05 22:00:00", n_bars=1440, base_price=155.0)
    arrays, st = prepare_sim_inputs(df)

    # Set 00:00-05:59 range to [154.0, 156.0]
    r_mask = st.minute_of_day < 360
    df.loc[r_mask, ["open", "high", "low", "close"]] = [155.0, 156.0, 154.0, 155.0]
    # Set 06:00 bar to break above 156.0 so Buy Stop fills immediately
    p_idx = int(np.flatnonzero(st.minute_of_day == 360)[0])
    df.loc[p_idx, ["open", "high", "low", "close"]] = [155.5, 156.5, 155.4, 156.2]
    # Drift to 157.0 through 21:00
    after_mask = st.minute_of_day > 360
    df.loc[after_mask, ["open", "high", "low", "close"]] = [157.0, 157.2, 156.8, 157.0]

    arrays, st = prepare_sim_inputs(df)
    sig = drb_signals(arrays, st, range_hours=6, exit_hour=21, exit_minute=0)

    oco_idxs = np.flatnonzero(sig.action_type == ACTION_OCO_STOP)
    assert oco_idxs.tolist() == [p_idx]
    assert np.isclose(sig.buy_stop_price[p_idx], 156.0)
    assert np.isclose(sig.sell_stop_price[p_idx], 154.0)
    assert np.isclose(sig.long_sl_price[p_idx], 154.0)
    assert np.isclose(sig.short_sl_price[p_idx], 156.0)

    exit_idx = int(np.flatnonzero(st.minute_of_day == 21 * 60)[0])
    assert sig.force_exit[exit_idx] == 1
    assert sig.cancel_pending[exit_idx] == 1

    res = run_simulation(arrays, st, sig, _zero_cost())
    assert len(res.trades) == 1
    assert res.trades[0]["direction"] == 1
    assert res.trades[0]["exit_idx"] == exit_idx
    assert np.isclose(res.trades[0]["raw_entry_price"], 156.0)
    assert np.isclose(res.trades[0]["raw_exit_price"], 157.0)
