"""Zero look-ahead bias invariance tests across all three strategies.

For every strategy and multiple cutoff indices ``t``:
Perturbing ``high[t]``, ``low[t]``, ``close[t]`` (while keeping ``open[t]`` fixed)
AND perturbing ALL bars strictly after ``t`` must produce bit-for-bit identical
signal arrays on ``[0..t]``.
"""

from __future__ import annotations

import numpy as np

from strategies.base import SignalArrays
from strategies.channel_breakout import generate_signals as cb_signals
from strategies.daily_range_breakout import generate_signals as drb_signals
from strategies.turnaround_tuesday import generate_signals as tt_signals
from tests.conftest import make_synthetic_m1, prepare_sim_inputs


def _assert_signals_equal_up_to(s1: SignalArrays, s2: SignalArrays, t: int) -> None:
    end = t + 1
    for field_name in (
        "action_type",
        "buy_stop_price",
        "sell_stop_price",
        "long_sl_price",
        "long_tp_price",
        "short_sl_price",
        "short_tp_price",
        "trail_activation_dist",
        "trail_offset_dist",
        "force_exit",
        "cancel_pending",
    ):
        a = getattr(s1, field_name)[:end]
        b = getattr(s2, field_name)[:end]
        np.testing.assert_array_equal(a, b, err_msg=f"Look-ahead leak in {field_name} up to bar {t}")


def _perturb_future(df, t: int, shock: float = 50.0):
    pert = df.copy()
    # Perturb intra-bar high/low/close at bar t while keeping open[t] observable
    pert.loc[t, "high"] = float(pert.loc[t, "high"]) + shock
    pert.loc[t, "low"] = max(0.01, float(pert.loc[t, "low"]) - shock)
    pert.loc[t, "close"] = float(pert.loc[t, "open"]) + shock * 0.5
    # Wildly perturb all future bars > t
    if t + 1 < len(pert):
        pert.loc[t + 1 :, ["open", "high", "low", "close"]] = pert.loc[t + 1 :, ["open", "high", "low", "close"]] * 1.45
    return pert


def test_zero_lookahead_turnaround_tuesday() -> None:
    rng = np.random.default_rng(7)
    n = 6 * 24 * 12  # 6 days at 5-min steps
    df = make_synthetic_m1("2025-01-03 00:00:00", n_bars=n, base_price=20000.0, freq="5min")
    steps = rng.normal(0, 15, size=n).cumsum()
    c = 20000.0 + steps
    df["open"] = np.roll(c, 1)
    df.loc[0, "open"] = 20000.0
    df["close"] = c
    df["high"] = np.maximum(df["open"], df["close"]) + 5.0
    df["low"] = np.minimum(df["open"], df["close"]) - 5.0

    arrays_orig, st_orig = prepare_sim_inputs(df)
    sig_orig = tt_signals(arrays_orig, st_orig, sma_days=2)

    for t in [100, 500, 900, 1200]:
        pert = _perturb_future(df, t, shock=200.0)
        arrays_p, st_p = prepare_sim_inputs(pert)
        sig_p = tt_signals(arrays_p, st_p, sma_days=2)
        _assert_signals_equal_up_to(sig_orig, sig_p, t)


def test_zero_lookahead_channel_breakout() -> None:
    rng = np.random.default_rng(13)
    n = 120  # 120 H1 bars
    df = make_synthetic_m1("2025-01-06 00:00:00", n_bars=n, base_price=2650.0, freq="1h")
    c = 2650.0 + rng.normal(0, 3.0, size=n).cumsum()
    df["open"] = np.roll(c, 1)
    df.loc[0, "open"] = 2650.0
    df["close"] = c
    df["high"] = np.maximum(df["open"], df["close"]) + 1.5
    df["low"] = np.minimum(df["open"], df["close"]) - 1.5

    arrays_orig, st_orig = prepare_sim_inputs(df)
    sig_orig = cb_signals(arrays_orig, st_orig, lookback_hours=15)

    for t in [20, 45, 70, 100]:
        pert = _perturb_future(df, t, shock=80.0)
        arrays_p, st_p = prepare_sim_inputs(pert)
        sig_p = cb_signals(arrays_p, st_p, lookback_hours=15)
        _assert_signals_equal_up_to(sig_orig, sig_p, t)


def test_zero_lookahead_daily_range_breakout() -> None:
    rng = np.random.default_rng(19)
    n = 2880  # 2 days of M1
    df = make_synthetic_m1("2025-01-05 22:00:00", n_bars=n, base_price=156.0, freq="1min")
    c = 156.0 + rng.normal(0, 0.03, size=n).cumsum()
    df["open"] = np.roll(c, 1)
    df.loc[0, "open"] = 156.0
    df["close"] = c
    df["high"] = np.maximum(df["open"], df["close"]) + 0.02
    df["low"] = np.minimum(df["open"], df["close"]) - 0.02

    arrays_orig, st_orig = prepare_sim_inputs(df)
    sig_orig = drb_signals(arrays_orig, st_orig, range_hours=6)

    for t in [100, 359, 360, 800, 1800]:
        pert = _perturb_future(df, t, shock=2.0)
        arrays_p, st_p = prepare_sim_inputs(pert)
        sig_p = drb_signals(arrays_p, st_p, range_hours=6)
        _assert_signals_equal_up_to(sig_orig, sig_p, t)
