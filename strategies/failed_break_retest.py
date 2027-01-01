"""4H Failed-Break Retest strategy (S&P 500 / USA500IDXUSD).

Pre-registered rules (timezone: America/New_York, zero look-ahead)
------------------------------------------------------------------
- Reference box on each NY weekday: completed Bid M1 bars in ``[02:00, 06:00) ET``
  define ``BoxHigh`` and ``BoxLow`` (require ``BoxHigh > BoxLow``).
- During ``[06:00, 14:00) ET``, evaluate completed M15 Bid bars:
    - Bearish Failed Break activates when ``High > BoxHigh`` and ``Close < BoxHigh``.
    - Bullish Failed Break activates when ``Low < BoxLow`` and ``Close > BoxLow``.
- Retest entry window ``[10:00, 14:00) ET`` (strictly on a SUBSEQUENT M15 bar
  after activation, max 1 trade per NY weekday):
    - Bearish retest: ``High >= BoxHigh`` and ``Close < BoxHigh`` -> Short Market
      at NEXT M1 open.
    - Bullish retest: ``Low <= BoxLow`` and ``Close > BoxLow`` -> Long Market
      at NEXT M1 open.
    - Simultaneous both-side retest on the same M15 bar is skipped as ambiguous.
- Risk sizing from strictly completed prior UTC ``H1 ATR(14)`` (``[t-1]``):
    ``SL = 4.0 * ATR(14)``, ``TP = 2.0 * ATR(14)`` ("target half").
"""

from __future__ import annotations

import numpy as np

from engine.simulator import ACTION_MARKET_LONG, ACTION_MARKET_SHORT
from engine.timezone import ServerTimeArrays, utc_ns_to_server_components
from strategies.base import SignalArrays, empty_signals

_NS_PER_HOUR = np.int64(3_600_000_000_000)


def compute_causal_h1_atr(
    arrays: dict[str, np.ndarray],
    atr_hours: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly shifted completed UTC H1 SMA-ATR.

    Returns ``(bar_h1_idx, h1_atr_shifted)`` where ``h1_atr_shifted[h]`` is the
    mean True Range over completed H1 bars ``[h - atr_hours, h)`` (current bar excluded).
    """
    ts_ns = arrays["timestamps_ns"]
    high = arrays["high"]
    low = arrays["low"]
    close = arrays["close"]
    n = ts_ns.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    hour_id = ts_ns // _NS_PER_HOUR
    h_change = np.empty(n, dtype=np.bool_)
    h_change[0] = True
    if n > 1:
        h_change[1:] = hour_id[1:] != hour_id[:-1]

    bar_h1_idx = np.cumsum(h_change, dtype=np.int64) - 1
    h_starts = np.flatnonzero(h_change)
    h_ends = np.empty_like(h_starts)
    h_ends[:-1] = h_starts[1:] - 1
    h_ends[-1] = n - 1

    h1_high = np.maximum.reduceat(high, h_starts)
    h1_low = np.minimum.reduceat(low, h_starts)
    h1_close = close[h_ends]
    n_hours = h_starts.shape[0]

    tr = np.empty(n_hours, dtype=np.float64)
    tr[0] = h1_high[0] - h1_low[0]
    if n_hours > 1:
        prev_c = h1_close[:-1]
        tr[1:] = np.maximum(
            h1_high[1:] - h1_low[1:],
            np.maximum(np.abs(h1_high[1:] - prev_c), np.abs(h1_low[1:] - prev_c)),
        )

    h1_atr = np.full(n_hours, np.nan, dtype=np.float64)
    if n_hours > atr_hours:
        csum = np.empty(n_hours + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(tr, out=csum[1:])
        inv = 1.0 / float(atr_hours)
        h1_atr[atr_hours:] = (csum[atr_hours:n_hours] - csum[: n_hours - atr_hours]) * inv

    return bar_h1_idx, h1_atr


def generate_signals(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays | None = None,
    box_start_hour: int = 2,
    box_end_hour: int = 6,
    sweep_start_hour: int = 6,
    retest_start_hour: int = 10,
    window_end_hour: int = 14,
    atr_hours: int = 14,
    sl_atr_mult: float = 4.0,
    tp_atr_mult: float = 2.0,
    tz_name: str = "America/New_York",
) -> SignalArrays:
    """Generate flat NumPy signal arrays for SP500 4H Failed-Break Retest."""
    if atr_hours < 1:
        raise ValueError(f"atr_hours must be >= 1, got {atr_hours}.")
    if sl_atr_mult <= 0.0 or tp_atr_mult <= 0.0:
        raise ValueError("sl_atr_mult and tp_atr_mult must be > 0.")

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
    bar_h1_idx, h1_atr = compute_causal_h1_atr(arrays, atr_hours=atr_hours)

    date_id = ny_time.server_date_id
    weekday = ny_time.weekday
    mod = ny_time.minute_of_day

    box_s = np.int16(box_start_hour * 60)
    box_e = np.int16(box_end_hour * 60)
    swp_s = np.int16(sweep_start_hour * 60)
    ret_s = np.int16(retest_start_hour * 60)
    win_e = np.int16(window_end_hour * 60)

    day_change = np.empty(n, dtype=np.bool_)
    day_change[0] = True
    if n > 1:
        day_change[1:] = date_id[1:] != date_id[:-1]
    d_starts = np.flatnonzero(day_change)
    d_ends = np.empty_like(d_starts)
    d_ends[:-1] = d_starts[1:] - 1
    d_ends[-1] = n - 1

    for d in range(d_starts.shape[0]):
        s_idx = int(d_starts[d])
        e_idx = int(d_ends[d])
        if int(weekday[s_idx]) >= 5:
            continue

        day_mod = mod[s_idx : e_idx + 1]
        box_rel = np.flatnonzero((day_mod >= box_s) & (day_mod < box_e))
        if box_rel.size == 0:
            continue

        box_h = float(high[s_idx + box_rel].max())
        box_l = float(low[s_idx + box_rel].min())
        if not (box_h > box_l):
            continue

        win_rel = np.flatnonzero((day_mod >= swp_s) & (day_mod < win_e))
        if win_rel.size == 0:
            continue

        win_abs = s_idx + win_rel
        win_m15_bucket = mod[win_abs] // np.int16(15)
        b_change = np.empty(win_abs.shape[0], dtype=np.bool_)
        b_change[0] = True
        if win_abs.shape[0] > 1:
            b_change[1:] = win_m15_bucket[1:] != win_m15_bucket[:-1]

        b_starts = np.flatnonzero(b_change)
        b_ends = np.empty_like(b_starts)
        b_ends[:-1] = b_starts[1:] - 1
        b_ends[-1] = win_abs.shape[0] - 1

        bear_fbr_active = False
        bull_fbr_active = False

        for b in range(b_starts.shape[0]):
            abs_slice = win_abs[int(b_starts[b]) : int(b_ends[b]) + 1]
            m15_mod = int(mod[int(abs_slice[0])] // 15) * 15
            m15_h = float(high[abs_slice].max())
            m15_l = float(low[abs_slice].min())
            m15_c = float(close[int(abs_slice[-1])])
            entry_idx = int(abs_slice[-1]) + 1

            # 1. Check retest entry first (strictly after activation on an earlier M15 bar)
            if int(ret_s) <= m15_mod < int(win_e) and entry_idx < n:
                bear_hit = bear_fbr_active and (m15_h >= box_h) and (m15_c < box_h)
                bull_hit = bull_fbr_active and (m15_l <= box_l) and (m15_c > box_l)
                if bear_hit != bull_hit:
                    atr_val = float(h1_atr[bar_h1_idx[entry_idx]])
                    if np.isfinite(atr_val) and atr_val > 0.0:
                        px = float(open_[entry_idx])
                        if bear_hit:
                            signals.action_type[entry_idx] = ACTION_MARKET_SHORT
                            signals.short_sl_price[entry_idx] = px + sl_atr_mult * atr_val
                            signals.short_tp_price[entry_idx] = px - tp_atr_mult * atr_val
                        else:
                            signals.action_type[entry_idx] = ACTION_MARKET_LONG
                            signals.long_sl_price[entry_idx] = px - sl_atr_mult * atr_val
                            signals.long_tp_price[entry_idx] = px + tp_atr_mult * atr_val
                        break  # Max 1 trade per NY weekday

            # 2. Update failed-break activation for subsequent M15 bars
            if (m15_h > box_h) and (m15_c < box_h):
                bear_fbr_active = True
            if (m15_l < box_l) and (m15_c > box_l):
                bull_fbr_active = True

    return signals
