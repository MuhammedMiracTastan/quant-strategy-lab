"""ATR Candle Breakout strategy (Gold / XAUUSD).

Pre-registered rules (zero look-ahead, Bid H1 bars)
----------------------------------------------------
- Aggregate M1 Bid bars into UTC H1 bars.
- For each completed H1 bar ``k``, ``ATR(200)`` is strictly the mean True Range
  of the prior 200 completed H1 bars ``[k - 200, k)`` (current bar excluded).
- Trigger condition: ``Range = High - Low > 2.5 * ATR(200)``.
- Strong close filter (pre-registered):
    - Bullish: ``(Close - Low) / Range >= 0.75`` -> Long Market at NEXT M1 open.
    - Bearish: ``(High - Close) / Range >= 0.75`` -> Short Market at NEXT M1 open.
- Risk parameters: ``SL = 0.5%``, ``TP = 3.5%`` (same-bar SL-before-TP).
"""

from __future__ import annotations

import numpy as np

from engine.simulator import ACTION_MARKET_LONG, ACTION_MARKET_SHORT
from engine.timezone import ServerTimeArrays
from strategies.base import SignalArrays, empty_signals

_NS_PER_HOUR = np.int64(3_600_000_000_000)


def generate_signals(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays | None = None,
    atr_hours: int = 200,
    range_atr_mult: float = 2.5,
    close_strength: float = 0.75,
    sl_pct: float = 0.005,
    tp_pct: float = 0.035,
) -> SignalArrays:
    """Generate flat NumPy signal arrays for Gold H1 ATR Candle Breakout."""
    if atr_hours < 1:
        raise ValueError(f"atr_hours must be >= 1, got {atr_hours}.")
    if range_atr_mult <= 0.0:
        raise ValueError(f"range_atr_mult must be > 0, got {range_atr_mult}.")
    if not (0.5 < close_strength <= 1.0):
        raise ValueError(f"close_strength must be in (0.5, 1.0], got {close_strength}.")

    ts_ns = arrays["timestamps_ns"]
    open_ = arrays["open"]
    high = arrays["high"]
    low = arrays["low"]
    close = arrays["close"]
    n = ts_ns.shape[0]
    signals = empty_signals(n)
    if n == 0:
        return signals

    # Group M1 bars into UTC H1 buckets
    hour_id = ts_ns // _NS_PER_HOUR
    h_change = np.empty(n, dtype=np.bool_)
    h_change[0] = True
    if n > 1:
        h_change[1:] = hour_id[1:] != hour_id[:-1]

    h_starts = np.flatnonzero(h_change)
    h_ends = np.empty_like(h_starts)
    h_ends[:-1] = h_starts[1:] - 1
    h_ends[-1] = n - 1

    h1_high = np.maximum.reduceat(high, h_starts)
    h1_low = np.minimum.reduceat(low, h_starts)
    h1_close = close[h_ends]
    n_hours = h_starts.shape[0]
    if n_hours <= atr_hours:
        return signals

    tr = np.empty(n_hours, dtype=np.float64)
    tr[0] = h1_high[0] - h1_low[0]
    prev_c = h1_close[:-1]
    tr[1:] = np.maximum(
        h1_high[1:] - h1_low[1:],
        np.maximum(np.abs(h1_high[1:] - prev_c), np.abs(h1_low[1:] - prev_c)),
    )

    csum = np.empty(n_hours + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(tr, out=csum[1:])

    inv_atr_hours = 1.0 / float(atr_hours)
    for k in range(atr_hours, n_hours):
        entry_idx = int(h_ends[k]) + 1
        if entry_idx >= n:
            break

        # Strictly prior completed H1 bars: [k - atr_hours, k)
        atr_val = float(csum[k] - csum[k - atr_hours]) * inv_atr_hours
        rng = float(h1_high[k] - h1_low[k])
        if rng <= 0.0 or atr_val <= 0.0 or rng <= range_atr_mult * atr_val:
            continue

        bull_str = (float(h1_close[k]) - float(h1_low[k])) / rng
        bear_str = (float(h1_high[k]) - float(h1_close[k])) / rng
        if bull_str >= close_strength:
            px = float(open_[entry_idx])
            signals.action_type[entry_idx] = ACTION_MARKET_LONG
            signals.long_sl_price[entry_idx] = px * (1.0 - sl_pct)
            signals.long_tp_price[entry_idx] = px * (1.0 + tp_pct)
        elif bear_str >= close_strength:
            px = float(open_[entry_idx])
            signals.action_type[entry_idx] = ACTION_MARKET_SHORT
            signals.short_sl_price[entry_idx] = px * (1.0 + sl_pct)
            signals.short_tp_price[entry_idx] = px * (1.0 - tp_pct)

    return signals
