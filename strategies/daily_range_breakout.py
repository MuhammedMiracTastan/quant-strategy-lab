"""Daily Range Breakout OCO strategy (USD/JPY).

Rules (broker server time: Europe/Athens, EET/EEST DST-aware)
-------------------------------------------------------------
- Measure the Asian/overnight session range strictly over completed bars from
  ``00:00`` through ``range_hours - 1:59`` (default ``00:00–05:59``).
- At ``06:00`` (first bar in ``[range_hours:00, exit_hour:exit_minute)``), place:
    - Buy Stop at ``range_high`` with SL at ``range_low``
    - Sell Stop at ``range_low`` with SL at ``range_high``
    - OCO: the first side filled immediately cancels the opposite pending leg.
- At ``21:00`` server time, force-close any open position and cancel any
  unfilled pending stop orders (with first-bar-of-next-day fallback).
"""

from __future__ import annotations

import numpy as np

from engine.simulator import ACTION_OCO_STOP
from engine.timezone import ServerTimeArrays
from strategies.base import SignalArrays, empty_signals


def generate_signals(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays,
    range_hours: int = 6,
    exit_hour: int = 21,
    exit_minute: int = 0,
    weekdays_only: bool = True,
) -> SignalArrays:
    """Generate flat NumPy signal arrays for USD/JPY Daily Range Breakout."""
    if range_hours < 1 or range_hours >= exit_hour:
        raise ValueError(
            f"range_hours must satisfy 1 <= range_hours < exit_hour ({exit_hour}), "
            f"got {range_hours}."
        )

    high = arrays["high"]
    low = arrays["low"]
    n = high.shape[0]
    signals = empty_signals(n)
    if n == 0:
        return signals

    date_id = server_time.server_date_id
    weekday = server_time.weekday
    mod = server_time.minute_of_day

    range_end_mod = np.int16(range_hours * 60)
    exit_mod = np.int16(exit_hour * 60 + exit_minute)

    day_change = np.empty(n, dtype=np.bool_)
    day_change[0] = True
    if n > 1:
        day_change[1:] = date_id[1:] != date_id[:-1]
    day_starts = np.flatnonzero(day_change)
    day_ends = np.empty_like(day_starts)
    day_ends[:-1] = day_starts[1:] - 1
    day_ends[-1] = n - 1

    for d in range(day_starts.shape[0]):
        s_idx = int(day_starts[d])
        e_idx = int(day_ends[d])

        # Safety fallback: clear any carry-over position/pending at day start
        if d > 0:
            signals.force_exit[s_idx] = 1
            signals.cancel_pending[s_idx] = 1

        day_mod = mod[s_idx : e_idx + 1]

        # Forced exit & pending cancellation at exit_hour:exit_minute (21:00)
        exit_hits = np.flatnonzero(day_mod >= exit_mod)
        if exit_hits.size > 0:
            ex_i = s_idx + int(exit_hits[0])
            signals.force_exit[ex_i] = 1
            signals.cancel_pending[ex_i] = 1

        if weekdays_only and int(weekday[s_idx]) >= 5:
            continue

        # Strictly prior completed range window [00:00, range_hours:00)
        range_mask = day_mod < range_end_mod
        if not np.any(range_mask):
            continue

        range_high = float(high[s_idx : e_idx + 1][range_mask].max())
        range_low = float(low[s_idx : e_idx + 1][range_mask].min())
        if not (range_high > range_low):
            continue

        # First bar in [range_hours:00, exit_hour:exit_minute) places OCO bracket
        place_mask = (day_mod >= range_end_mod) & (day_mod < exit_mod)
        place_hits = np.flatnonzero(place_mask)
        if place_hits.size == 0:
            continue

        p_idx = s_idx + int(place_hits[0])
        signals.action_type[p_idx] = ACTION_OCO_STOP
        signals.buy_stop_price[p_idx] = range_high
        signals.sell_stop_price[p_idx] = range_low
        signals.long_sl_price[p_idx] = range_low
        signals.short_sl_price[p_idx] = range_high

    return signals
