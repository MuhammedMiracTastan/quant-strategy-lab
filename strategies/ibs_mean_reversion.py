"""Internal Bar Strength (IBS) daily mean-reversion strategy (session-parameterized).

Pre-registered rules (default: America/New_York 15:55; DST-aware)
-----------------------------------------------------------------
- On each session weekday, evaluate completed Bid M1 bars in
  ``[00:00, close_time]`` using the last bar in ``[check_mod - 5, check_mod]``
  (skip half-days/holidays/Sundays where no bar falls inside that window).
- ``IBS = (Close - DayLow) / (DayHigh - DayLow)`` (strictly Bid bars up to
  ``check_idx``).
- Entry: if ``IBS < 0.10`` -> Market Long at NEXT M1 bar open (``check_idx + 1``,
  filled on Ask in simulator).
- Exit: if ``IBS > 0.50`` -> force exit at NEXT M1 bar open (filled on Bid).
- Optional tail-risk variant: ``sl_atr_mult=2.0`` places SL at
  ``entry_open - 2.0 * daily_ATR(14)`` using strictly completed prior session
  daily Bid bars (``shift(1)``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.simulator import ACTION_MARKET_LONG
from engine.timezone import ServerTimeArrays, utc_ns_to_server_components
from strategies.base import SignalArrays, empty_signals


def _parse_close_time(close_time: str | tuple[int, int]) -> tuple[int, int]:
    """Parse ``"HH:MM"`` string or ``(hour, minute)`` tuple with range validation."""
    if isinstance(close_time, str):
        parts = close_time.strip().split(":")
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            raise ValueError(f"close_time must be 'HH:MM' or (hour, minute), got {close_time!r}.")
        hour, minute = int(parts[0]), int(parts[1])
    elif isinstance(close_time, tuple) and len(close_time) == 2:
        hour, minute = int(close_time[0]), int(close_time[1])
    else:
        raise ValueError(f"close_time must be 'HH:MM' or (hour, minute), got {close_time!r}.")
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"close_time out of range: hour={hour}, minute={minute}.")
    return hour, minute


def compute_causal_daily_atr(
    arrays: dict[str, np.ndarray],
    session_time: ServerTimeArrays,
    atr_days: int = 14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly shifted completed daily SMA-ATR on session Bid bars.

    Returns ``(day_starts, day_ends, day_atr_shifted, weekday_of_day)``.
    """
    high = arrays["high"]
    low = arrays["low"]
    close = arrays["close"]
    date_id = session_time.server_date_id
    weekday = session_time.weekday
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


# Backward-compatible alias used by existing research scripts.
compute_causal_daily_atr_ny = compute_causal_daily_atr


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
    session_tz: str | None = None,
    close_time: str | tuple[int, int] | None = None,
) -> SignalArrays:
    """Generate flat NumPy signal arrays for IBS Mean Reversion."""
    if atr_days < 1:
        raise ValueError(f"atr_days must be >= 1, got {atr_days}.")
    if not (0.0 <= entry_ibs_threshold < exit_ibs_threshold <= 1.0):
        raise ValueError(
            f"Expected 0 <= entry_ibs_threshold < exit_ibs_threshold <= 1, "
            f"got {entry_ibs_threshold}, {exit_ibs_threshold}."
        )

    effective_tz = session_tz if session_tz is not None else tz_name
    eff_hour, eff_min = (
        _parse_close_time(close_time) if close_time is not None else (check_hour, check_minute)
    )
    if not (0 <= eff_hour <= 23 and 0 <= eff_min <= 59):
        raise ValueError(f"check_hour/check_minute out of range: {eff_hour}:{eff_min}.")

    ts_ns = arrays["timestamps_ns"]
    open_ = arrays["open"]
    high = arrays["high"]
    low = arrays["low"]
    close = arrays["close"]
    n = ts_ns.shape[0]
    signals = empty_signals(n)
    if n == 0:
        return signals

    session_time = (
        server_time
        if (server_time is not None and server_time.tz_name == effective_tz)
        else utc_ns_to_server_components(ts_ns, tz_name=effective_tz)
    )
    d_starts, d_ends, day_atr, d_wd = compute_causal_daily_atr(
        arrays, session_time, atr_days=atr_days
    )
    mod = session_time.minute_of_day
    check_mod = np.int16(eff_hour * 60 + eff_min)
    win_start_mod = np.int16(max(0, int(check_mod) - 5))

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
