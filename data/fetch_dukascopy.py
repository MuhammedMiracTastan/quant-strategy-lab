"""Resumable Dukascopy historical M1 candle downloader (UTC Parquet).

Uses Dukascopy's current M1 candle endpoint (`jetta.dukascopy.com`), which
serves delta-encoded JSON M1 OHLCV bars directly without downloading raw ticks.
(Legacy `datafeed.dukascopy.com` `.bi5` endpoints frequently return HTTP 429/503.)

Features
--------
- Supports ``XAUUSD``, ``USDJPY``, ``DEUIDXEUR`` (plus aliases ``GOLD``, ``DE40``, ``DAX``).
- Fetches BID M1 candles by default; optional ``--include-ask`` merges ASK OHLC.
- Resumable per year/month under ``data/raw_monthly/<SYMBOL>/<YYYY>-<MM>.parquet``.
  If interrupted, re-running the exact same command skips completed months.
- Polite delay between requests and exponential backoff with jitter on 429/5xx.
- Merges all cached monthly files for each symbol into
  ``data/parquet/<SYMBOL>_M1.parquet`` validated to strict UTC nanosecond schema.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

# Allow running directly as `python data/fetch_dukascopy.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loader import save_m1_parquet
from engine.costs import canonical_symbol

JETTA_BASE_URL = "https://jetta.dukascopy.com/v1/candles/minute"

JETTA_SYMBOL_MAP: dict[str, str] = {
    "XAUUSD": "XAU-USD",
    "USDJPY": "USD-JPY",
    "DEUIDXEUR": "DEU.IDX-EUR",
}

DEFAULT_HEADERS: dict[str, str] = {
    "Origin": "https://www.dukascopy.com",
    "Referer": "https://www.dukascopy.com/",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

EMPTY_COLS = ["timestamp", "open", "high", "low", "close", "volume"]


def _parse_year_month(value: str) -> tuple[int, int]:
    parts = value.strip().split("-")
    if len(parts) != 2:
        raise ValueError(f"Expected YYYY-MM format, got {value!r}")
    year, month = int(parts[0]), int(parts[1])
    if not (1 <= month <= 12):
        raise ValueError(f"Month must be 1..12, got {month}")
    return year, month


def _iter_months(start_ym: tuple[int, int], end_ym: tuple[int, int]) -> list[tuple[int, int]]:
    sy, sm = start_ym
    ey, em = end_ym
    if (sy, sm) > (ey, em):
        raise ValueError(f"Start month {start_ym} is after end month {end_ym}.")
    out: list[tuple[int, int]] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append((y, m))
        if m == 12:
            y += 1
            m = 1
        else:
            m += 1
    return out


def decode_jetta_candles(payload: dict[str, Any]) -> pd.DataFrame:
    """Decode one day's delta-encoded JSON candle response into a UTC DataFrame."""
    times = payload.get("times")
    if not times:
        return pd.DataFrame(columns=EMPTY_COLS)

    base_ts_ms = int(payload["timestamp"])
    shift_ms = int(payload["shift"])
    mult = float(payload["multiplier"])

    t_delta = np.asarray(times, dtype=np.int64)
    ts_ms = base_ts_ms + np.cumsum(t_delta, dtype=np.int64) * shift_ms
    ts_utc = pd.to_datetime(ts_ms, unit="ms", utc=True).as_unit("ns")

    o = np.round(float(payload["open"]) + np.cumsum(np.asarray(payload["opens"], dtype=np.int64)) * mult, 6)
    h = np.round(float(payload["high"]) + np.cumsum(np.asarray(payload["highs"], dtype=np.int64)) * mult, 6)
    l = np.round(float(payload["low"]) + np.cumsum(np.asarray(payload["lows"], dtype=np.int64)) * mult, 6)
    c = np.round(float(payload["close"]) + np.cumsum(np.asarray(payload["closes"], dtype=np.int64)) * mult, 6)
    v = np.maximum(np.asarray(payload["volumes"], dtype=np.float64), 0.0)

    # Guard rare floating-point rounding drift at 6th decimal
    h = np.maximum(h, np.maximum(o, c))
    l = np.minimum(l, np.minimum(o, c))

    return pd.DataFrame(
        {
            "timestamp": ts_utc,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
        }
    )


def _fetch_day_json(
    session: requests.Session,
    jetta_code: str,
    side: str,
    day: dt.date,
    timeout: float = 20.0,
    max_retries: int = 5,
    base_backoff: float = 1.5,
) -> dict[str, Any] | None:
    """Fetch one day of M1 candles with retry + exponential backoff + jitter."""
    url = f"{JETTA_BASE_URL}/{jetta_code}/{side}/{day.year}/{day.month}/{day.day}"

    for attempt in range(max_retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
        except requests.RequestException as exc:
            if attempt >= max_retries:
                raise RuntimeError(f"Network error fetching {url}: {exc}") from exc
            sleep_s = base_backoff * (2**attempt) + random.uniform(0.1, 0.7)
            print(f"  [retry {attempt + 1}/{max_retries}] {url} network error ({exc}); sleeping {sleep_s:.1f}s")
            time.sleep(sleep_s)
            continue

        if resp.status_code == 200:
            if not resp.content:
                return None
            return resp.json()

        if resp.status_code == 404:
            # No trading data / holiday / future date
            return None

        if resp.status_code in (429, 500, 502, 503, 504):
            if attempt >= max_retries:
                raise RuntimeError(f"HTTP {resp.status_code} persisted for {url}")
            retry_after = resp.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                sleep_s = float(retry_after) + random.uniform(0.2, 0.8)
            else:
                sleep_s = base_backoff * (2**attempt) + random.uniform(0.2, 0.9)
            print(f"  [retry {attempt + 1}/{max_retries}] {url} HTTP {resp.status_code}; sleeping {sleep_s:.1f}s")
            time.sleep(sleep_s)
            continue

        raise RuntimeError(f"Unexpected HTTP {resp.status_code} for {url}: {resp.text[:200]}")

    return None


def _fetch_month(
    session: requests.Session,
    canon_sym: str,
    year: int,
    month: int,
    include_ask: bool,
    delay: float,
    timeout: float,
    max_retries: int,
) -> pd.DataFrame:
    """Download all trading days of ``(year, month)`` for one symbol."""
    jetta_code = JETTA_SYMBOL_MAP[canon_sym]
    _, last_day = calendar.monthrange(year, month)
    today_utc = dt.datetime.now(dt.timezone.utc).date()

    day_frames: list[pd.DataFrame] = []

    for dom in range(1, last_day + 1):
        day = dt.date(year, month, dom)
        if day > today_utc:
            break
        # Skip Saturdays (markets closed globally; Sundays kept for late-UTC open)
        if day.weekday() == 5:
            continue

        bid_json = _fetch_day_json(
            session, jetta_code, "BID", day, timeout=timeout, max_retries=max_retries
        )
        if delay > 0.0:
            time.sleep(delay + random.uniform(0.0, delay * 0.35))

        if bid_json is None:
            continue
        bid_df = decode_jetta_candles(bid_json)
        if bid_df.empty:
            continue

        if include_ask:
            ask_json = _fetch_day_json(
                session, jetta_code, "ASK", day, timeout=timeout, max_retries=max_retries
            )
            if delay > 0.0:
                time.sleep(delay + random.uniform(0.0, delay * 0.35))
            if ask_json is not None:
                ask_df = decode_jetta_candles(ask_json)
                if not ask_df.empty:
                    ask_df = ask_df.rename(
                        columns={
                            "open": "ask_open",
                            "high": "ask_high",
                            "low": "ask_low",
                            "close": "ask_close",
                        }
                    )[["timestamp", "ask_open", "ask_high", "ask_low", "ask_close"]]
                    bid_df = bid_df.merge(ask_df, on="timestamp", how="left")
                    for col in ("ask_open", "ask_high", "ask_low", "ask_close"):
                        bid_df[col] = bid_df[col].ffill().bfill()

        day_frames.append(bid_df)

    if not day_frames:
        return pd.DataFrame(columns=EMPTY_COLS)
    return pd.concat(day_frames, ignore_index=True)


def _merge_monthly_parquets(canon_sym: str, raw_sym_dir: Path, out_path: Path) -> int:
    """Merge all cached monthly Parquet files for ``canon_sym`` into one UTC file."""
    month_files = sorted(raw_sym_dir.glob("*.parquet"))
    if not month_files:
        print(f"[{canon_sym}] No monthly files found to merge.")
        return 0

    frames = []
    for mf in month_files:
        part = pd.read_parquet(mf)
        if not part.empty:
            frames.append(part)

    if not frames:
        merged = pd.DataFrame(columns=EMPTY_COLS)
    else:
        merged = pd.concat(frames, ignore_index=True)

    save_m1_parquet(merged, out_path, compression="zstd", strict_ohlc=True)
    return int(len(merged))


def fetch_symbol(
    symbol: str,
    start_ym: tuple[int, int],
    end_ym: tuple[int, int],
    data_dir: Path,
    include_ask: bool = False,
    delay: float = 0.12,
    timeout: float = 20.0,
    max_retries: int = 5,
    force: bool = False,
) -> Path:
    """Download missing months and update consolidated M1 Parquet for ``symbol``."""
    canon = canonical_symbol(symbol)
    if canon not in JETTA_SYMBOL_MAP:
        raise ValueError(
            f"Unsupported symbol {symbol!r} (canonical={canon!r}). "
            f"Supported: {sorted(JETTA_SYMBOL_MAP)}"
        )

    raw_sym_dir = data_dir / "raw_monthly" / canon
    raw_sym_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / "parquet" / f"{canon}_M1.parquet"

    months = _iter_months(start_ym, end_ym)
    today_utc = dt.datetime.now(dt.timezone.utc).date()

    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)

    downloaded = 0
    skipped = 0
    try:
        for year, month in months:
            if (year, month) > (today_utc.year, today_utc.month):
                continue

            month_file = raw_sym_dir / f"{year:04d}-{month:02d}.parquet"
            # Avoid permanently caching an incomplete current month unless forced/absent
            is_current_month = (year, month) == (today_utc.year, today_utc.month)

            if month_file.exists() and not force and not is_current_month:
                skipped += 1
                print(f"[{canon}] {year:04d}-{month:02d} cached (skipping)")
                continue

            print(f"[{canon}] Downloading {year:04d}-{month:02d} ...", flush=True)
            month_df = _fetch_month(
                session=session,
                canon_sym=canon,
                year=year,
                month=month,
                include_ask=include_ask,
                delay=delay,
                timeout=timeout,
                max_retries=max_retries,
            )
            save_m1_parquet(month_df, month_file, compression="zstd", strict_ohlc=True)
            downloaded += 1
            print(f"[{canon}] {year:04d}-{month:02d} saved ({len(month_df):,} M1 bars)", flush=True)
    finally:
        session.close()

    total_rows = _merge_monthly_parquets(canon, raw_sym_dir, out_path)
    print(
        f"[{canon}] Complete: downloaded={downloaded}, skipped={skipped}, "
        f"merged_rows={total_rows:,} -> {out_path}"
    )
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumable Dukascopy M1 historical candle downloader (UTC Parquet)."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["XAUUSD", "USDJPY", "DEUIDXEUR"],
        help="Symbols to download (e.g. XAUUSD USDJPY DEUIDXEUR).",
    )
    parser.add_argument("--start", required=True, help="Start month inclusive (YYYY-MM).")
    parser.add_argument("--end", required=True, help="End month inclusive (YYYY-MM).")
    parser.add_argument(
        "--include-ask",
        action="store_true",
        help="Also fetch ASK M1 candles and merge ask_open/high/low/close columns.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.12,
        help="Polite base delay in seconds between HTTP requests (default: 0.12).",
    )
    parser.add_argument("--timeout", type=float, default=20.0, help="HTTP request timeout seconds.")
    parser.add_argument("--max-retries", type=int, default=5, help="Max retries per day on error.")
    parser.add_argument("--force", action="store_true", help="Re-download existing monthly caches.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Root data directory (default: data).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_ym = _parse_year_month(args.start)
    end_ym = _parse_year_month(args.end)
    for sym in args.symbols:
        fetch_symbol(
            symbol=sym,
            start_ym=start_ym,
            end_ym=end_ym,
            data_dir=args.data_dir,
            include_ask=args.include_ask,
            delay=args.delay,
            timeout=args.timeout,
            max_retries=args.max_retries,
            force=args.force,
        )


if __name__ == "__main__":
    main()
