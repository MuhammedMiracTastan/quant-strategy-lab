"""Turnaround Tuesday anomaly strategy (DAX 40 / DEUIDXEUR).

Rules (broker server time: Europe/Athens, EET/EEST DST-aware)
-------------------------------------------------------------
- Daily SMA uses strictly COMPLETED past trading days (``shift(1)``).
- Starting Monday 09:05 server time, on the first bar where price is below
  the prior-day 40-day SMA (zero look-ahead: observable at bar open via
  ``open[i] < sma[i]`` or prior same-Monday completed bar ``close[i-1] < sma[i]``),
  open a Market Long position (max 1 entry per Monday).
- Close unconditionally on Tuesday 22:55 server time (or first bar of a later
  weekday if Tuesday 22:55 is absent due to holiday/early close).
- No SL/TP (tail risk and intra-trade max drawdown are measured directly).
"""

from __future__ import annotations

import numpy as np

from engine.simulator import ACTION_MARKET_LONG
from engine.timezone import ServerTimeArrays
from strategies.base import SignalArrays, empty_signals


def generate_signals(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays,
    sma_days: int = 40,
    entry_hour: int = 9,
    entry_minute: int = 5,
    exit_hour: int = 22,
    exit_minute: int = 55,
) -> SignalArrays:
    """Generate flat NumPy signal arrays for Turnaround Tuesday."""
    if sma_days < 1:
        raise ValueError(f"sma_days must be >= 1, got {sma_days}.")

    open_ = arrays["open"]
    close = arrays["close"]
    n = open_.shape[0]
    signals = empty_signals(n)
    if n == 0:
        return signals

    date_id = server_time.server_date_id
    weekday = server_time.weekday
    mod = server_time.minute_of_day

    entry_mod = np.int16(entry_hour * 60 + entry_minute)
    exit_mod = np.int16(exit_hour * 60 + exit_minute)

    # Identify unique server dates and each day's completed close
    day_change = np.empty(n, dtype=np.bool_)
    day_change[0] = True
    if n > 1:
        day_change[1:] = date_id[1:] != date_id[:-1]
    day_starts = np.flatnonzero(day_change)
    day_ends = np.empty_like(day_starts)
    day_ends[:-1] = day_starts[1:] - 1
    day_ends[-1] = n - 1

    day_closes = close[day_ends]
    n_days = day_closes.shape[0]

    # Completed past SMA: for day index d, mean of day_closes[d - sma_days : d]
    # Strictly shift(1) — day d's own close never enters its own SMA.
    day_sma = np.full(n_days, np.nan, dtype=np.float64)
    if n_days > sma_days:
        csum = np.empty(n_days + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(day_closes, out=csum[1:])
        for d in range(sma_days, n_days):
            day_sma[d] = (csum[d] - csum[d - sma_days]) / float(sma_days)

    # Iterate day-by-day over M1 bars (fast NumPy slicing)
    for d in range(n_days):
        s_idx = int(day_starts[d])
        e_idx = int(day_ends[d])
        wd = int(weekday[s_idx])

        # Exit logic: Tuesday >= 22:55 (or first bar of Wed..Sun as holiday fallback)
        if wd == 1:
            day_mod = mod[s_idx : e_idx + 1]
            exit_hits = np.flatnonzero(day_mod >= exit_mod)
            if exit_hits.size > 0:
                signals.force_exit[s_idx + int(exit_hits[0])] = 1
        elif wd >= 2:
            signals.force_exit[s_idx] = 1

        # Entry logic: Monday >= 09:05 when price dips below completed 40-day SMA
        if wd == 0:
            sma_val = day_sma[d]
            if not np.isnan(sma_val):
                for i in range(s_idx, e_idx + 1):
                    if mod[i] < entry_mod:
                        continue
                    cond_open = open_[i] < sma_val
                    cond_prev = (
                        i > s_idx
                        and mod[i - 1] >= entry_mod
                        and close[i - 1] < sma_val
                    )
                    if cond_open or cond_prev:
                        signals.action_type[i] = ACTION_MARKET_LONG
                        break  # Max 1 entry per Monday

    return signals
