"""Internal Bar Strength (IBS) daily mean-reversion strategy (NQ / USATECHIDXUSD).

Pre-registered rules (timezone: America/New_York, DST-aware)
------------------------------------------------------------
- On each NY weekday, evaluate completed Bid M1 bars in ``[00:00, 15:55] NY``
  using the last bar in ``[check_mod - 5, check_mod]`` (skip half-days/Sundays
  where no bar falls inside that window).
- ``IBS = (Close - DayLow) / (DayHigh - DayLow)`` (strictly Bid bars up to
  ``check_idx``).
- Entry: if ``IBS < 0.10`` -> Market Long at NEXT M1 bar open (``check_idx + 1``,
  filled on Ask in simulator).
- Exit: if ``IBS > 0.50`` -> force exit at NEXT M1 bar open (filled on Bid).
- Optional tail-risk variant: ``sl_atr_mult=2.0`` places SL at
  ``entry_open - 2.0 * daily_ATR(14)`` using strictly completed prior NY daily
  Bid bars (``shift(1)``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.simulator import ACTION_MARKET_LONG
from engine.timezone import ServerTimeArrays, utc_ns_to_server_components
from strategies.base import SignalArrays, empty_signals


def compute_causal_daily_atr_ny(
    arrays: dict[str, np.ndarray],
    ny_time: ServerTimeArrays,
    atr_days: int = 14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly shifted completed daily SMA-ATR on NY Bid bars.

    Returns ``(day_starts, day_ends, day_atr_shifted, weekday_of_day)``.
    """
    high = arrays["high"]
    low = arrays["low"]
    close = arrays["close"]
    date_id = ny_time.server_date_id
    weekday = ny_time.weekday
    n = close.shape[0]
    if n == 0:
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int8)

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

    tr = np.empty_like(d_high)
    tr[0] = d_high[0] - d_low[0]
    if d_high.shape[0] > 1:
        prev_c = d_close[:-1]
        tr[1:] = np.maximum(
            d_high[1:] - d_low[1:],
            np.maximum(np.abs(d_high[1:] - prev_c), np.abs(d_low[1:] - prev_c)),
        )

    day_atr = (
        pd.Series(tr)
        .rolling(atr_days, min_periods=atr_days)
        .mean()
        .shift(1)
        .to_numpy(dtype=np.float64)
    )
    return d_starts, d_ends, day_atr, weekday[d_starts]


def generate_signals(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays | None = None,
    entry_ibs_threshold: float = 0.10,
    exit_ibs_threshold: float = 0.50,
    check_hour: int = 15,
    check_minute: int = 55,
    sl_atr_mult: float | None = None,
    atr_days: int = 14,
    tz_name: str = "America/New_York",
) -> SignalArrays:
    """Generate flat NumPy signal arrays for NQ IBS Mean Reversion."""
    if atr_days < 1:
        raise ValueError(f"atr_days must be >= 1, got {atr_days}.")
    if not (0.0 <= entry_ibs_threshold < exit_ibs_threshold <= 1.0):
        raise ValueError(
            f"Expected 0 <= entry_ibs_threshold < exit_ibs_threshold <= 1, "
            f"got {entry_ibs_threshold}, {exit_ibs_threshold}."
        )

    ts_ns = arrays["timestamps_ns"]
    open_ = arrays["open"]
    high = arrays["high"]
    low = arrays["low"]
    close = arrays["close"]
    n = ts_ns.shape[0]
    signals = empty_signals(n)
    if n == 0:
        return signals

    ny_time = (
        server_time
        if (server_time is not None and server_time.tz_name == tz_name)
        else utc_ns_to_server_components(ts_ns, tz_name=tz_name)
    )
    d_starts, d_ends, day_atr, d_wd = compute_causal_daily_atr_ny(
        arrays, ny_time, atr_days=atr_days
    )
    mod = ny_time.minute_of_day
    check_mod = np.int16(check_hour * 60 + check_minute)
    win_start_mod = np.int16(check_mod - 5)

    for d in range(d_starts.shape[0]):
        if int(d_wd[d]) >= 5:
            continue
        s_idx = int(d_starts[d])
        e_idx = int(d_ends[d])
        day_mod = mod[s_idx : e_idx + 1]
        hits = np.flatnonzero((day_mod >= win_start_mod) & (day_mod <= check_mod))
        if hits.size == 0:
            continue

        check_idx = s_idx + int(hits[-1])
        exec_idx = check_idx + 1
        if exec_idx >= n:
            continue

        day_high = float(high[s_idx : check_idx + 1].max())
        day_low = float(low[s_idx : check_idx + 1].min())
        rng = day_high - day_low
        if rng <= 0.0:
            continue

        ibs = (float(close[check_idx]) - day_low) / rng
        if ibs < entry_ibs_threshold:
            if sl_atr_mult is None:
                signals.action_type[exec_idx] = ACTION_MARKET_LONG
            else:
                atr_val = float(day_atr[d])
                if np.isfinite(atr_val) and atr_val > 0.0:
                    signals.action_type[exec_idx] = ACTION_MARKET_LONG
                    signals.long_sl_price[exec_idx] = float(open_[exec_idx]) - sl_atr_mult * atr_val
        elif ibs > exit_ibs_threshold:
            signals.force_exit[exec_idx] = 1

    return signals
