"""Strategy signal container definitions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SignalArrays:
    """Flat contiguous NumPy signal arrays consumed by ``engine.simulator``.

    Every array has shape ``(N,)`` aligned 1-to-1 with the M1 bar arrays.
    """

    action_type: np.ndarray
    buy_stop_price: np.ndarray
    sell_stop_price: np.ndarray
    long_sl_price: np.ndarray
    long_tp_price: np.ndarray
    short_sl_price: np.ndarray
    short_tp_price: np.ndarray
    trail_activation_dist: np.ndarray
    trail_offset_dist: np.ndarray
    force_exit: np.ndarray
    cancel_pending: np.ndarray

    def __len__(self) -> int:
        return int(self.action_type.shape[0])


def empty_signals(n: int) -> SignalArrays:
    """Allocate zeroed/NaN contiguous signal arrays of length ``n``."""
    nan_arr = lambda: np.full(n, np.nan, dtype=np.float64)
    return SignalArrays(
        action_type=np.zeros(n, dtype=np.int8),
        buy_stop_price=nan_arr(),
        sell_stop_price=nan_arr(),
        long_sl_price=nan_arr(),
        long_tp_price=nan_arr(),
        short_sl_price=nan_arr(),
        short_tp_price=nan_arr(),
        trail_activation_dist=nan_arr(),
        trail_offset_dist=nan_arr(),
        force_exit=np.zeros(n, dtype=np.int8),
        cancel_pending=np.zeros(n, dtype=np.int8),
    )
