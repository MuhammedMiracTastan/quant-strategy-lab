"""Synthetic M1 data builders shared across pytest modules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.loader import dataframe_to_arrays
from engine.timezone import DEFAULT_SERVER_TZ, ServerTimeArrays, utc_ns_to_server_components


def make_synthetic_m1(
    start_utc: str,
    n_bars: int,
    base_price: float = 100.0,
    freq: str = "1min",
) -> pd.DataFrame:
    """Create a valid flat UTC M1 DataFrame starting at ``start_utc``."""
    ts = pd.date_range(start=start_utc, periods=n_bars, freq=freq, tz="UTC").as_unit("ns")
    prices = np.full(n_bars, float(base_price), dtype=np.float64)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": prices.copy(),
            "high": prices.copy(),
            "low": prices.copy(),
            "close": prices.copy(),
            "volume": np.ones(n_bars, dtype=np.float64),
        }
    )


def prepare_sim_inputs(
    df: pd.DataFrame, tz_name: str = DEFAULT_SERVER_TZ
) -> tuple[dict[str, np.ndarray], ServerTimeArrays]:
    """Convert a synthetic M1 DataFrame to flat NumPy arrays + server time."""
    arrays = dataframe_to_arrays(df)
    server_time = utc_ns_to_server_components(arrays["timestamps_ns"], tz_name=tz_name)
    return arrays, server_time
