"""Systematic market anomaly strategies (zero look-ahead signal generators)."""

from strategies.turnaround_tuesday import generate_signals as turnaround_tuesday_signals
from strategies.channel_breakout import generate_signals as channel_breakout_signals
from strategies.daily_range_breakout import generate_signals as daily_range_breakout_signals

__all__ = [
    "turnaround_tuesday_signals",
    "channel_breakout_signals",
    "daily_range_breakout_signals",
]
