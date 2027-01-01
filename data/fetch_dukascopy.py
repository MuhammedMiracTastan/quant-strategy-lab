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
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

# Allow running directly as `python data/fetch_dukascopy.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loader import OPTIONAL_ASK_COLUMNS, save_m1_parquet
from engine.costs import canonical_symbol, get_cost_spec

JETTA_BASE_URL = "https://jetta.dukascopy.com/v1/candles/minute"

JETTA_SYMBOL_MAP: dict[str, str] = {
    "XAUUSD": "XAU-USD",
    "USDJPY": "USD-JPY",
    "DEUIDXEUR": "DEU.IDX-EUR",
    "USATECHIDXUSD": "USATECH.IDX-USD",
    "USA500IDXUSD": "USA500.IDX-USD",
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
ASK_STAT_KEYS = (
    "total_bars",
    "missing_ask_bars",
    "missing_ask_days",
    "crossed_any_bars",
    "crossed_open_bars",
    "crossed_high_bars",
    "crossed_low_bars",
    "crossed_close_bars",
)


def _empty_ask_stats() -> dict[str, int]:
    return {k: 0 for k in ASK_STAT_KEYS}


def merge_bid_ask_day(
    bid_df: pd.DataFrame,
    ask_df: pd.DataFrame | None,
    default_spread: float,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Merge one day of Bid and Ask M1 candles strictly causally (no ffill/bfill).

    Missing Ask bars are filled with ``Bid + default_spread``. Crossed quotes
    (``ask < bid`` on any OHLC column) are counted prior to filling and kept
    unclamped in the returned DataFrame so raw data remains auditable; runtime
    clamping is applied inside ``engine.simulator.build_effective_ask_arrays``.
    """
    stats = _empty_ask_stats()
    stats["total_bars"] = int(len(bid_df))
    if bid_df.empty:
        return bid_df.copy(), stats

    if ask_df is None or ask_df.empty:
        merged = bid_df.copy()
        stats["missing_ask_days"] = 1
        for col in OPTIONAL_ASK_COLUMNS:
            merged[col] = np.nan
    else:
        ask_cols = ask_df[["timestamp", "ask_open", "ask_high", "ask_low", "ask_close"]]
        merged = bid_df.merge(ask_cols, on="timestamp", how="left")

    missing_mask = (
        merged["ask_open"].isna()
        | merged["ask_high"].isna()
        | merged["ask_low"].isna()
        | merged["ask_close"].isna()
    )
    stats["missing_ask_bars"] = int(missing_mask.sum())

    present = ~missing_mask
    if bool(present.any()):
        c_open = present & (merged["ask_open"] < merged["open"])
        c_high = present & (merged["ask_high"] < merged["high"])
        c_low = present & (merged["ask_low"] < merged["low"])
        c_close = present & (merged["ask_close"] < merged["close"])
        stats["crossed_open_bars"] = int(c_open.sum())
        stats["crossed_high_bars"] = int(c_high.sum())
        stats["crossed_low_bars"] = int(c_low.sum())
        stats["crossed_close_bars"] = int(c_close.sum())
        stats["crossed_any_bars"] = int((c_open | c_high | c_low | c_close).sum())

    spread = float(default_spread)
    for bid_col, ask_col in (
        ("open", "ask_open"),
        ("high", "ask_high"),
        ("low", "ask_low"),
        ("close", "ask_close"),
    ):
        nan_mask = merged[ask_col].isna()
        if bool(nan_mask.any()):
            merged.loc[nan_mask, ask_col] = merged.loc[nan_mask, bid_col] + spread

    if bool(missing_mask.any()):
        m = missing_mask
        merged.loc[m, "ask_high"] = np.maximum(
            merged.loc[m, "ask_high"].to_numpy(dtype=np.float64),
            np.maximum(
                merged.loc[m, "ask_open"].to_numpy(dtype=np.float64),
                merged.loc[m, "ask_close"].to_numpy(dtype=np.float64),
            ),
        )
        merged.loc[m, "ask_low"] = np.minimum(
            merged.loc[m, "ask_low"].to_numpy(dtype=np.float64),
            np.minimum(
                merged.loc[m, "ask_open"].to_numpy(dtype=np.float64),
                merged.loc[m, "ask_close"].to_numpy(dtype=np.float64),
            ),
        )

    return merged, stats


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
    session: requests.Session | None,
    canon_sym: str,
    year: int,
    month: int,
    include_ask: bool,
    delay: float,
    timeout: float,
    max_retries: int,
    workers: int = 1,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Download all trading days of ``(year, month)`` for one symbol."""
    jetta_code = JETTA_SYMBOL_MAP[canon_sym]
    cost_spec = get_cost_spec(canon_sym)
    default_spread = float(cost_spec.spread_pts * cost_spec.point_size)
    _, last_day = calendar.monthrange(year, month)
    today_utc = dt.datetime.now(dt.timezone.utc).date()

    days: list[dt.date] = []
    for dom in range(1, last_day + 1):
        day = dt.date(year, month, dom)
        if day > today_utc:
            break
        # Skip Saturdays (markets closed globally; Sundays kept for late-UTC open)
        if day.weekday() == 5:
            continue
        days.append(day)

    def _fetch_one_day(
        sess: requests.Session, day: dt.date
    ) -> tuple[pd.DataFrame | None, dict[str, int]]:
        bid_json = _fetch_day_json(
            sess, jetta_code, "BID", day, timeout=timeout, max_retries=max_retries
        )
        if delay > 0.0:
            time.sleep(delay + random.uniform(0.0, delay * 0.35))

        if bid_json is None:
            return None, _empty_ask_stats()
        bid_df = decode_jetta_candles(bid_json)
        if bid_df.empty:
            return None, _empty_ask_stats()

        if not include_ask:
            st = _empty_ask_stats()
            st["total_bars"] = int(len(bid_df))
            return bid_df, st

        ask_json = _fetch_day_json(
            sess, jetta_code, "ASK", day, timeout=timeout, max_retries=max_retries
        )
        if delay > 0.0:
            time.sleep(delay + random.uniform(0.0, delay * 0.35))

        ask_df: pd.DataFrame | None = None
        if ask_json is not None:
            raw_ask = decode_jetta_candles(ask_json)
            if not raw_ask.empty:
                ask_df = raw_ask.rename(
                    columns={
                        "open": "ask_open",
                        "high": "ask_high",
                        "low": "ask_low",
                        "close": "ask_close",
                    }
                )[["timestamp", "ask_open", "ask_high", "ask_low", "ask_close"]]

        return merge_bid_ask_day(bid_df, ask_df, default_spread)

    day_frames: list[pd.DataFrame] = []
    month_stats = _empty_ask_stats()

    if workers <= 1 or len(days) <= 1:
        own_session = session is None
        sess = requests.Session() if own_session else session
        if own_session:
            sess.headers.update(DEFAULT_HEADERS)
        try:
            results = [_fetch_one_day(sess, day) for day in days]
        finally:
            if own_session:
                sess.close()
    else:
        tls = threading.local()
        sessions: list[requests.Session] = []
        sessions_lock = threading.Lock()

        def _get_session() -> requests.Session:
            s = getattr(tls, "session", None)
            if s is None:
                s = requests.Session()
                s.headers.update(DEFAULT_HEADERS)
                tls.session = s
                with sessions_lock:
                    sessions.append(s)
            return s

        def _worker(day: dt.date) -> tuple[pd.DataFrame | None, dict[str, int]]:
            return _fetch_one_day(_get_session(), day)

        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_worker, days))
        finally:
            for s in sessions:
                s.close()

    for frame, st in results:
        if frame is not None and not frame.empty:
            day_frames.append(frame)
        for k in ASK_STAT_KEYS:
            month_stats[k] += int(st[k])

    if not day_frames:
        cols = EMPTY_COLS + (list(OPTIONAL_ASK_COLUMNS) if include_ask else [])
        return pd.DataFrame(columns=cols), month_stats

    month_df = pd.concat(day_frames, ignore_index=True)
    month_df = month_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    return month_df, month_stats


def _merge_monthly_parquets(
    canon_sym: str,
    raw_sym_dir: Path,
    out_path: Path,
    include_ask: bool = False,
) -> int:
    """Merge all cached monthly Parquet files for ``canon_sym`` into one UTC file."""
    month_files = sorted(raw_sym_dir.glob("*.parquet"))
    if not month_files:
        print(f"[{canon_sym}] No monthly files found to merge.")
        return 0

    frames = []
    agg_stats = _empty_ask_stats()
    missing_ask_files: list[str] = []
    for mf in month_files:
        part = pd.read_parquet(mf)
        if not part.empty:
            if include_ask and not set(OPTIONAL_ASK_COLUMNS).issubset(part.columns):
                missing_ask_files.append(mf.name)
            frames.append(part)
        if include_ask:
            meta_file = mf.with_name(mf.stem + ".meta.json")
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                for k in ASK_STAT_KEYS:
                    agg_stats[k] += int(meta.get(k, 0))

    if include_ask and missing_ask_files:
        print(
            f"[{canon_sym}] Skipping consolidated merge: {len(missing_ask_files)} cached month(s) "
            f"lack Ask columns (e.g. {missing_ask_files[:3]}). Finish --include-ask download to merge.",
            flush=True,
        )
        return 0

    if not frames:
        merged = pd.DataFrame(columns=EMPTY_COLS)
    else:
        merged = pd.concat(frames, ignore_index=True)

    save_m1_parquet(merged, out_path, compression="zstd", strict_ohlc=True)
    merged_rows = int(len(merged))

    if include_ask and not merged.empty and set(OPTIONAL_ASK_COLUMNS).issubset(merged.columns):
        # Cross-check crossed-quote counts directly on deduplicated merged dataset
        dedup = merged.sort_values("timestamp", kind="mergesort").drop_duplicates(
            subset=["timestamp"], keep="last"
        )
        c_open = dedup["ask_open"] < dedup["open"]
        c_high = dedup["ask_high"] < dedup["high"]
        c_low = dedup["ask_low"] < dedup["low"]
        c_close = dedup["ask_close"] < dedup["close"]
        spec = get_cost_spec(canon_sym)
        audit = {
            "symbol": canon_sym,
            "default_spread_pts": float(spec.spread_pts),
            "default_spread_price": float(spec.spread_pts * spec.point_size),
            "merged_rows": int(len(dedup)),
            "sum_monthly_rows": int(agg_stats["total_bars"]),
            "missing_ask_bars": int(agg_stats["missing_ask_bars"]),
            "missing_ask_days": int(agg_stats["missing_ask_days"]),
            "crossed_any_bars": int((c_open | c_high | c_low | c_close).sum()),
            "crossed_open_bars": int(c_open.sum()),
            "crossed_high_bars": int(c_high.sum()),
            "crossed_low_bars": int(c_low.sum()),
            "crossed_close_bars": int(c_close.sum()),
        }
        audit_path = out_path.parent / f"{canon_sym}_ask_audit.json"
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(
            f"[{canon_sym}] Ask audit saved -> {audit_path} "
            f"(missing={audit['missing_ask_bars']:,} bars / {audit['missing_ask_days']} days, "
            f"crossed_any={audit['crossed_any_bars']:,} bars)",
            flush=True,
        )
        merged_rows = int(len(dedup))

    return merged_rows


def _month_has_ask_cache(month_file: Path, meta_file: Path) -> bool:
    if not (month_file.exists() and meta_file.exists()):
        return False
    try:
        names = set(pq.read_schema(month_file).names)
    except Exception:
        return False
    return set(OPTIONAL_ASK_COLUMNS).issubset(names)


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
    workers: int = 1,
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
            meta_file = raw_sym_dir / f"{year:04d}-{month:02d}.meta.json"
            # Avoid permanently caching an incomplete current month unless forced/absent
            is_current_month = (year, month) == (today_utc.year, today_utc.month)

            can_skip = month_file.exists() and (
                _month_has_ask_cache(month_file, meta_file) if include_ask else True
            )
            if can_skip and not force and not is_current_month:
                skipped += 1
                print(f"[{canon}] {year:04d}-{month:02d} cached (skipping)")
                continue

            print(f"[{canon}] Downloading {year:04d}-{month:02d} ...", flush=True)
            month_df, month_stats = _fetch_month(
                session=session,
                canon_sym=canon,
                year=year,
                month=month,
                include_ask=include_ask,
                delay=delay,
                timeout=timeout,
                max_retries=max_retries,
                workers=workers,
            )
            save_m1_parquet(month_df, month_file, compression="zstd", strict_ohlc=True)
            if include_ask:
                meta_file.write_text(json.dumps(month_stats, indent=2), encoding="utf-8")
            downloaded += 1
            extra = (
                f", miss_ask={month_stats['missing_ask_bars']}, crossed={month_stats['crossed_any_bars']}"
                if include_ask
                else ""
            )
            print(
                f"[{canon}] {year:04d}-{month:02d} saved ({len(month_df):,} M1 bars{extra})",
                flush=True,
            )
    finally:
        session.close()

    total_rows = _merge_monthly_parquets(canon, raw_sym_dir, out_path, include_ask=include_ask)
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
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent daily fetch workers within each month (default: 1).",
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
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
