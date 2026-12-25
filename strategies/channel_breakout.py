"""H1 Channel Breakout strategy (Gold / XAUUSD).

Rules
-----
- Aggregate M1 bars into UTC H1 bars.
- For each completed H1 bar ``k``, the channel is strictly the prior
  ``lookback_hours`` completed H1 bars (``shift(1)``):
    - ``ch_high[k] = max(h1_high[k - lookback_hours : k])``
    - ``ch_low[k]  = min(h1_low[k - lookback_hours : k])``
- If completed H1 close > ``ch_high[k]`` -> Market Long at the NEXT M1 bar open.
- If completed H1 close < ``ch_low[k]``  -> Market Short at the NEXT M1 bar open.
- One trade per breakout: price must close back inside ``[ch_low, ch_high]``
  on a completed H1 bar before another breakout in the same direction can trigger.
- Risk parameters: 0.5% SL, 1.0% TP, trailing stop activates at +0.5% profit.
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
    lookback_hours: int = 175,
    sl_pct: float = 0.005,
    tp_pct: float = 0.010,
    trail_activation_pct: float = 0.005,
    trail_offset_pct: float = 0.005,
) -> SignalArrays:
    """Generate flat NumPy signal arrays for Gold H1 Channel Breakout."""
    if lookback_hours < 1:
        raise ValueError(f"lookback_hours must be >= 1, got {lookback_hours}.")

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

    if n_hours <= lookback_hours:
        return signals

    # State machine over completed H1 bars (strictly prior lookback window)
    # 0 = inside/reset, +1 = bullish breakout active, -1 = bearish breakout active
    breakout_state = 0

    for k in range(lookback_hours, n_hours):
        entry_idx = int(h_ends[k]) + 1
        if entry_idx >= n:
            break  # Last H1 bar has no subsequent M1 bar to enter on

        # Strictly prior completed H1 bars: [k - lookback_hours, k)
        ch_high = float(h1_high[k - lookback_hours : k].max())
        ch_low = float(h1_low[k - lookback_hours : k].min())
        c = float(h1_close[k])

        if c > ch_high:
            if breakout_state != 1:
                px = float(open_[entry_idx])
                signals.action_type[entry_idx] = ACTION_MARKET_LONG
                signals.long_sl_price[entry_idx] = px * (1.0 - sl_pct)
                signals.long_tp_price[entry_idx] = px * (1.0 + tp_pct)
                signals.trail_activation_dist[entry_idx] = px * trail_activation_pct
                signals.trail_offset_dist[entry_idx] = px * trail_offset_pct
                breakout_state = 1
        elif c < ch_low:
            if breakout_state != -1:
                px = float(open_[entry_idx])
                signals.action_type[entry_idx] = ACTION_MARKET_SHORT
                signals.short_sl_price[entry_idx] = px * (1.0 + sl_pct)
                signals.short_tp_price[entry_idx] = px * (1.0 - tp_pct)
                signals.trail_activation_dist[entry_idx] = px * trail_activation_pct
                signals.trail_offset_dist[entry_idx] = px * trail_offset_pct
                breakout_state = -1
        else:
            # Closed back inside the channel: reset to allow next breakout
            breakout_state = 0

    return signals
