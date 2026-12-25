"""UTC <-> broker server time (Europe/Athens, EET/EEST DST-aware) utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_SERVER_TZ = "Europe/Athens"


@dataclass(frozen=True)
class ServerTimeArrays:
    """Flat contiguous NumPy arrays of DST-aware broker server time fields.

    Attributes
    ----------
    weekday : np.ndarray (int8)
        ISO-style 0=Monday .. 6=Sunday in broker server timezone.
    hour : np.ndarray (int8)
        Hour of day (0..23).
    minute : np.ndarray (int8)
        Minute of hour (0..59).
    minute_of_day : np.ndarray (int16)
        Minutes since local midnight (0..1439).
    server_date_id : np.ndarray (int32)
        Compact integer date YYYYMMDD in broker server timezone.
    tz_name : str
        IANA timezone name used for conversion.
    """

    weekday: np.ndarray
    hour: np.ndarray
    minute: np.ndarray
    minute_of_day: np.ndarray
    server_date_id: np.ndarray
    tz_name: str = DEFAULT_SERVER_TZ

    def __len__(self) -> int:
        return int(self.weekday.shape[0])


def utc_ns_to_server_components(
    timestamps_ns: np.ndarray,
    tz_name: str = DEFAULT_SERVER_TZ,
) -> ServerTimeArrays:
    """Convert UTC epoch nanosecond timestamps to broker server time arrays.

    Uses IANA timezone database via ``tzdata`` / ``zoneinfo`` through pandas
    so EET (UTC+2) and EEST (UTC+3) DST transitions are handled accurately.
    """
    ts_ns = np.ascontiguousarray(timestamps_ns, dtype=np.int64)
    if ts_ns.size == 0:
        return ServerTimeArrays(
            weekday=np.empty(0, dtype=np.int8),
            hour=np.empty(0, dtype=np.int8),
            minute=np.empty(0, dtype=np.int8),
            minute_of_day=np.empty(0, dtype=np.int16),
            server_date_id=np.empty(0, dtype=np.int32),
            tz_name=tz_name,
        )

    dt_utc = pd.DatetimeIndex(pd.to_datetime(ts_ns, unit="ns", utc=True))
    dt_local = dt_utc.tz_convert(tz_name)

    weekday = np.ascontiguousarray(dt_local.day_of_week.to_numpy(dtype=np.int8))
    hour = np.ascontiguousarray(dt_local.hour.to_numpy(dtype=np.int8))
    minute = np.ascontiguousarray(dt_local.minute.to_numpy(dtype=np.int8))
    minute_of_day = np.ascontiguousarray(
        (hour.astype(np.int16) * np.int16(60) + minute.astype(np.int16)),
        dtype=np.int16,
    )
    server_date_id = np.ascontiguousarray(
        dt_local.year.to_numpy(dtype=np.int32) * np.int32(10000)
        + dt_local.month.to_numpy(dtype=np.int32) * np.int32(100)
        + dt_local.day.to_numpy(dtype=np.int32),
        dtype=np.int32,
    )
    return ServerTimeArrays(
        weekday=weekday,
        hour=hour,
        minute=minute,
        minute_of_day=minute_of_day,
        server_date_id=server_date_id,
        tz_name=tz_name,
    )
