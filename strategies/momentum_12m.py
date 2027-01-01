"""12-Month Time-Series Momentum strategy (NQ / SP500).

Pre-registered rules (timezone: America/New_York, DST-aware)
------------------------------------------------------------
- On the first trading bar of each NY calendar month ``m``, compare the prior
  completed month's Bid close ``Close[m - 1]`` against the completed month
  close 12 months earlier ``Close[m - 13]``.
- If ``Close[m - 1] > Close[m - 13]`` -> hold Long for the month (emit
  ``ACTION_MARKET_LONG`` on first bar; simulator ignores it if already Long so
  positions roll seamlessly with zero artificial turnover).
- Otherwise -> stay flat (emit ``force_exit = 1`` on first bar).
- No SL/TP.
"""

from __future__ import annotations

import numpy as np

from engine.simulator import ACTION_MARKET_LONG
from engine.timezone import ServerTimeArrays, utc_ns_to_server_components
from strategies.base import SignalArrays, empty_signals


def generate_signals(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays | None = None,
    lookback_months: int = 12,
    tz_name: str = "America/New_York",
) -> SignalArrays:
    """Generate flat NumPy signal arrays for 12-Month Momentum."""
    if lookback_months < 1:
        raise ValueError(f"lookback_months must be >= 1, got {lookback_months}.")

    ts_ns = arrays["timestamps_ns"]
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
    ny_ym = ny_time.server_date_id // np.int32(100)

    m_change = np.empty(n, dtype=np.bool_)
    m_change[0] = True
    if n > 1:
        m_change[1:] = ny_ym[1:] != ny_ym[:-1]

    m_starts = np.flatnonzero(m_change)
    m_ends = np.empty_like(m_starts)
    m_ends[:-1] = m_starts[1:] - 1
    m_ends[-1] = n - 1

    m_close = close[m_ends]
    n_months = m_starts.shape[0]
    if n_months <= lookback_months + 1:
        return signals

    for m in range(lookback_months + 1, n_months):
        entry_idx = int(m_starts[m])
        if float(m_close[m - 1]) > float(m_close[m - 1 - lookback_months]):
            signals.action_type[entry_idx] = ACTION_MARKET_LONG
        else:
            signals.force_exit[entry_idx] = 1

    return signals
