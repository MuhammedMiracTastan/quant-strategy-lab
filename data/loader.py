"""M1 Parquet reader/writer with strict UTC schema validation.

All historical M1 bars are stored in UTC with nanosecond int64 timestamps
so downstream NumPy/Numba kernels (and Phase 2 C++20/pybind11 replacements)
receive contiguous, normalized arrays with zero timezone ambiguity.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REQUIRED_COLUMNS: tuple[str, ...] = ("timestamp", "open", "high", "low", "close", "volume")
OPTIONAL_ASK_COLUMNS: tuple[str, ...] = ("ask_open", "ask_high", "ask_low", "ask_close")
PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")


def _normalize_utc_timestamp_series(series: pd.Series) -> pd.Series:
    """Validate that timestamps are timezone-aware and convert to UTC ns."""
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        return series.dt.tz_convert("UTC").dt.as_unit("ns")

    if pd.api.types.is_datetime64_any_dtype(series):
        raise ValueError(
            "Timestamp column must be timezone-aware UTC; received timezone-naive datetime."
        )

    # For object/string columns, reject any naive values explicitly
    parsed = pd.to_datetime(series, errors="raise", utc=False)
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert("UTC").dt.as_unit("ns")

    # Mixed offsets can remain object dtype; validate every element has tzinfo
    if parsed.dtype == object:
        checked = []
        for val in series:
            ts = pd.Timestamp(val)
            if ts.tzinfo is None:
                raise ValueError(
                    f"Timestamp value {val!r} is timezone-naive; UTC timezone is required."
                )
            checked.append(ts.tz_convert("UTC"))
        return pd.Series(checked, index=series.index).dt.as_unit("ns")

    raise ValueError(
        "Timestamp column must be timezone-aware UTC; received timezone-naive values."
    )


def validate_m1_dataframe(
    df: pd.DataFrame,
    strict_ohlc: bool = True,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Validate and normalize an M1 OHLCV DataFrame to the canonical UTC schema.

    Raises
    ------
    ValueError
        If required columns are missing, timestamps are timezone-naive,
        numeric values are non-finite, or OHLC consistency fails.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required M1 columns: {missing}")

    out = df.copy()
    out["timestamp"] = _normalize_utc_timestamp_series(out["timestamp"])

    if out["timestamp"].isna().any():
        raise ValueError("Timestamp column contains NaT values.")

    for col in (*PRICE_COLUMNS, "volume"):
        out[col] = pd.to_numeric(out[col], errors="raise").astype(np.float64)

    for col in OPTIONAL_ASK_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="raise").astype(np.float64)

    # Sort chronologically and optionally drop duplicate timestamps
    out = out.sort_values("timestamp", kind="mergesort")
    if deduplicate:
        out = out.drop_duplicates(subset=["timestamp"], keep="last")
    elif out["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps detected in M1 DataFrame.")

    out = out.reset_index(drop=True)

    # Keep canonical column order (+ optional ask columns + any extras)
    keep_cols = list(REQUIRED_COLUMNS) + [c for c in OPTIONAL_ASK_COLUMNS if c in out.columns]
    extra_cols = [c for c in out.columns if c not in keep_cols]
    out = out[keep_cols + extra_cols]

    if len(out) == 0:
        return out

    # Validate finite numbers
    for col in (*PRICE_COLUMNS, "volume"):
        if not np.isfinite(out[col].to_numpy()).all():
            raise ValueError(f"Column '{col}' contains NaN or infinite values.")

    for col in OPTIONAL_ASK_COLUMNS:
        if col in out.columns and not np.isfinite(out[col].to_numpy()).all():
            raise ValueError(f"Column '{col}' contains NaN or infinite values.")

    if (out["volume"].to_numpy() < 0.0).any():
        raise ValueError("Column 'volume' contains negative values.")

    if strict_ohlc:
        o = out["open"].to_numpy()
        h = out["high"].to_numpy()
        l = out["low"].to_numpy()
        c = out["close"].to_numpy()
        eps = 1e-12
        if (h + eps < l).any():
            bad_idx = int(np.argmax(h + eps < l))
            raise ValueError(
                f"OHLC violation at row {bad_idx} ({out['timestamp'].iloc[bad_idx]}): "
                f"high={h[bad_idx]} < low={l[bad_idx]}"
            )
        if (o > h + eps).any() or (o < l - eps).any():
            bad_idx = int(np.argmax((o > h + eps) | (o < l - eps)))
            raise ValueError(
                f"OHLC violation at row {bad_idx} ({out['timestamp'].iloc[bad_idx]}): "
                f"open={o[bad_idx]} outside [low={l[bad_idx]}, high={h[bad_idx]}]"
            )
        if (c > h + eps).any() or (c < l - eps).any():
            bad_idx = int(np.argmax((c > h + eps) | (c < l - eps)))
            raise ValueError(
                f"OHLC violation at row {bad_idx} ({out['timestamp'].iloc[bad_idx]}): "
                f"close={c[bad_idx]} outside [low={l[bad_idx]}, high={h[bad_idx]}]"
            )

    return out


def save_m1_parquet(
    df: pd.DataFrame,
    path: str | os.PathLike[str],
    compression: str = "zstd",
    strict_ohlc: bool = True,
) -> Path:
    """Validate and atomically write an M1 DataFrame to Parquet (UTC ns)."""
    validated = validate_m1_dataframe(df, strict_ohlc=strict_ohlc)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    table = pa.Table.from_pandas(validated, preserve_index=False)
    pq.write_table(table, tmp_path, compression=compression)
    os.replace(tmp_path, target)
    return target


def load_m1_parquet(
    path: str | os.PathLike[str],
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    strict_ohlc: bool = True,
) -> pd.DataFrame:
    """Load, optionally UTC-slice, and validate an M1 Parquet file."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"M1 Parquet file not found: {target}")

    table = pq.read_table(target)
    df = table.to_pandas()
    df = validate_m1_dataframe(df, strict_ohlc=strict_ohlc)

    if start is not None:
        start_ts = pd.Timestamp(start)
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize("UTC")
        else:
            start_ts = start_ts.tz_convert("UTC")
        df = df[df["timestamp"] >= start_ts]

    if end is not None:
        end_ts = pd.Timestamp(end)
        if end_ts.tzinfo is None:
            end_ts = end_ts.tz_localize("UTC")
        else:
            end_ts = end_ts.tz_convert("UTC")
        df = df[df["timestamp"] <= end_ts]

    return df.reset_index(drop=True)


def dataframe_to_arrays(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Convert a validated UTC M1 DataFrame into contiguous NumPy arrays.

    This is the canonical input format shared by Numba kernels today and
    Phase 2 C++20/pybind11 extensions later.
    """
    if "timestamp" not in df.columns:
        raise ValueError("DataFrame must contain 'timestamp' column.")
    ts = _normalize_utc_timestamp_series(df["timestamp"])
    # Explicit UTC epoch nanoseconds int64
    ts_ns = ts.astype("int64").to_numpy(copy=True)

    arrays: dict[str, np.ndarray] = {
        "timestamps_ns": np.ascontiguousarray(ts_ns, dtype=np.int64),
        "open": np.ascontiguousarray(df["open"].to_numpy(dtype=np.float64)),
        "high": np.ascontiguousarray(df["high"].to_numpy(dtype=np.float64)),
        "low": np.ascontiguousarray(df["low"].to_numpy(dtype=np.float64)),
        "close": np.ascontiguousarray(df["close"].to_numpy(dtype=np.float64)),
        "volume": np.ascontiguousarray(df["volume"].to_numpy(dtype=np.float64)),
    }
    for col in OPTIONAL_ASK_COLUMNS:
        if col in df.columns:
            arrays[col] = np.ascontiguousarray(df[col].to_numpy(dtype=np.float64))
    return arrays


def inspect_parquet_summary(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Return quick metadata summary for a Parquet M1 file."""
    df = load_m1_parquet(path)
    if df.empty:
        return {"rows": 0, "start_utc": None, "end_utc": None}
    return {
        "rows": int(len(df)),
        "start_utc": str(df["timestamp"].iloc[0]),
        "end_utc": str(df["timestamp"].iloc[-1]),
        "min_low": float(df["low"].min()),
        "max_high": float(df["high"].max()),
        "columns": list(df.columns),
    }
