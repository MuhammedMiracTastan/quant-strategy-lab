"""Turtle System 2 Long+Short Donchian 50/20 Trend strategy (CTA Crisis Alpha).

Pre-registered rules (timezone: Europe/Athens, DST-aware, zero look-ahead)
--------------------------------------------------------------------------
- Daily OHLC bars are constructed strictly from **Bid** M1 candles grouped by
  ``Europe/Athens`` calendar day.
- For evaluation on day ``t`` (using only completed days ``<= t - 1``):
    - ``entry_high = daily_high.shift(2).rolling(50).max()``
    - ``entry_low  = daily_low.shift(2).rolling(50).min()``
    - ``exit_low   = daily_low.shift(2).rolling(20).min()``
    - ``exit_high  = daily_high.shift(2).rolling(20).max()``
    - ``prev_close = daily_close.shift(1)``
- State machine (decision on day ``t`` from ``prev_close``):
    - Flat  -> Long if ``prev_close > entry_high``; Short if ``prev_close < entry_low``.
    - Long  -> Reverse to Short if ``prev_close < entry_low``; else Exit to Flat if ``prev_close < exit_low``.
    - Short -> Reverse to Long if ``prev_close > entry_high``; else Exit to Flat if ``prev_close > exit_high``.
- Execution clock: ``16:00 Europe/Athens`` (rollover spread protection); if the
  exact minute is absent, uses the first valid M1 bar ``>= 16:00`` on day ``t``.
  Days with no bar ``>= 16:00`` are skipped safely with zero ``ffill``/``bfill``.
- No SL/TP (pure channel exit / reversal).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.simulator import ACTION_MARKET_LONG, ACTION_MARKET_SHORT
from engine.timezone import (
    DEFAULT_SERVER_TZ,
    ServerTimeArrays,
    utc_ns_to_server_components,
)
from strategies.base import SignalArrays, empty_signals


def compute_donchian_daily_channels(
    arrays: dict[str, np.ndarray],
    athens_time: ServerTimeArrays,
    entry_window: int = 50,
    exit_window: int = 20,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute strictly causal shifted daily Bid Donchian channels.

    Returns ``(day_starts, day_ends, entry_high, entry_low, exit_low, exit_high, prev_close)``.
    """
    high = arrays["high"]
    low = arrays["low"]
    close = arrays["close"]
    date_id = athens_time.server_date_id
    n = close.shape[0]
    if n == 0:
        ei = np.empty(0, dtype=np.int64)
        ef = np.empty(0, dtype=np.float64)
        return ei, ei, ef, ef, ef, ef, ef

    day_change = np.empty(n, dtype=np.bool_)
    day_change[0] = True
    if n > 1:
        day_change[1:] = date_id[1:] != date_id[:-1]

    d_starts = np.flatnonzero(day_change)
    d_ends = np.empty_like(d_starts)
    d_ends[:-1] = d_starts[1:] - 1
    d_ends[-1] = n - 1

    d_high = np.maximum.reduceat(high, d_starts)
    d_low = np.minimum.reduceat(low, d_starts)
    d_close = close[d_ends]

    s_high = pd.Series(d_high, dtype=np.float64)
    s_low = pd.Series(d_low, dtype=np.float64)
    s_close = pd.Series(d_close, dtype=np.float64)

    entry_high = s_high.shift(2).rolling(entry_window, min_periods=entry_window).max().to_numpy(dtype=np.float64)
    entry_low = s_low.shift(2).rolling(entry_window, min_periods=entry_window).min().to_numpy(dtype=np.float64)
    exit_low = s_low.shift(2).rolling(exit_window, min_periods=exit_window).min().to_numpy(dtype=np.float64)
    exit_high = s_high.shift(2).rolling(exit_window, min_periods=exit_window).max().to_numpy(dtype=np.float64)
    prev_close = s_close.shift(1).to_numpy(dtype=np.float64)

    return d_starts, d_ends, entry_high, entry_low, exit_low, exit_high, prev_close


def generate_signals(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays | None = None,
    entry_window: int = 50,
    exit_window: int = 20,
    exec_hour: int = 16,
    exec_minute: int = 0,
    tz_name: str = DEFAULT_SERVER_TZ,
) -> SignalArrays:
    """Generate flat NumPy signal arrays for Turtle System 2 Donchian 50/20 L+S."""
    if entry_window < 1 or exit_window < 1:
        raise ValueError(f"entry_window and exit_window must be >= 1, got {entry_window}, {exit_window}.")
    if not (0 <= exec_hour <= 23 and 0 <= exec_minute <= 59):
        raise ValueError(f"exec_hour/exec_minute out of range: {exec_hour}:{exec_minute}.")

    ts_ns = arrays["timestamps_ns"]
    n = ts_ns.shape[0]
    signals = empty_signals(n)
    if n == 0:
        return signals

    athens_time = (
        server_time
        if (server_time is not None and server_time.tz_name == tz_name)
        else utc_ns_to_server_components(ts_ns, tz_name=tz_name)
    )
    d_starts, d_ends, entry_high, entry_low, exit_low, exit_high, prev_close = (
        compute_donchian_daily_channels(
            arrays, athens_time, entry_window=entry_window, exit_window=exit_window
        )
    )

    mod = athens_time.minute_of_day
    exec_mod = np.int16(exec_hour * 60 + exec_minute)
    state = 0  # 0 = flat, 1 = long, -1 = short

    for d in range(d_starts.shape[0]):
        e_hi = float(entry_high[d])
        e_lo = float(entry_low[d])
        x_lo = float(exit_low[d])
        x_hi = float(exit_high[d])
        pc = float(prev_close[d])
        if not (
            np.isfinite(e_hi)
            and np.isfinite(e_lo)
            and np.isfinite(x_lo)
            and np.isfinite(x_hi)
            and np.isfinite(pc)
        ):
            continue

        s_idx = int(d_starts[d])
        e_idx = int(d_ends[d])
        hits = np.flatnonzero(mod[s_idx : e_idx + 1] >= exec_mod)
        if hits.size == 0:
            # No bar >= exec_time on day t: skip safely with zero ffill/bfill
            continue

        exec_idx = s_idx + int(hits[0])
        if state == 0:
            if pc > e_hi:
                signals.action_type[exec_idx] = ACTION_MARKET_LONG
                state = 1
            elif pc < e_lo:
                signals.action_type[exec_idx] = ACTION_MARKET_SHORT
                state = -1
        elif state == 1:
            if pc < e_lo:
                signals.force_exit[exec_idx] = 1
                signals.action_type[exec_idx] = ACTION_MARKET_SHORT
                state = -1
            elif pc < x_lo:
                signals.force_exit[exec_idx] = 1
                state = 0
        else:  # state == -1
            if pc > e_hi:
                signals.force_exit[exec_idx] = 1
                signals.action_type[exec_idx] = ACTION_MARKET_LONG
                state = 1
            elif pc > x_hi:
                signals.force_exit[exec_idx] = 1
                state = 0

    return signals
