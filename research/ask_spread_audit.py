"""Audit real Dukascopy Ask data quality and yearly median spreads.

Generates ``reports/ask_spread_audit.md`` containing:
1. Ask integrity & data quality table per symbol (missing Ask bars/days,
   crossed-quote counts on ANY OHLC column plus per-column breakdown).
2. Yearly median spread tables (2016–2026 + ALL) in both points and bps,
   split into all hours (incl. rollover), excluding rollover
   (Europe/Athens 23:45–01:15 inclusive), and rollover-only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loader import OPTIONAL_ASK_COLUMNS, load_m1_parquet
from engine.costs import get_cost_spec
from engine.timezone import DEFAULT_SERVER_TZ, utc_ns_to_server_components

SYMBOLS: tuple[str, ...] = ("DEUIDXEUR", "XAUUSD", "USDJPY")
_DATA_DIR = Path("data/parquet")
_REPORTS_DIR = Path("reports")

# Europe/Athens rollover window: 23:45–01:15 inclusive
_ROLLOVER_START_MIN = 23 * 60 + 45  # 1425
_ROLLOVER_END_MIN = 1 * 60 + 15     # 75


def _fmt_pct(num: int, denom: int) -> str:
    if denom <= 0:
        return "0.0000%"
    return f"{(num / denom) * 100.0:.4f}%"


def _median_or_nan(arr: np.ndarray) -> float:
    if arr.size == 0:
        return float("nan")
    return float(np.median(arr))


def _fmt_num(val: float, decimals: int = 2) -> str:
    if not np.isfinite(val):
        return "-"
    return f"{val:.{decimals}f}"


def _audit_symbol(symbol: str) -> tuple[dict[str, object], pd.DataFrame]:
    pq_path = _DATA_DIR / f"{symbol}_M1.parquet"
    audit_path = _DATA_DIR / f"{symbol}_ask_audit.json"
    cost_spec = get_cost_spec(symbol)

    df = load_m1_parquet(pq_path)
    missing_cols = [c for c in OPTIONAL_ASK_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{pq_path} is missing Ask columns: {missing_cols}")

    ts_ns = df["timestamp"].astype("int64").to_numpy()
    st = utc_ns_to_server_components(ts_ns, DEFAULT_SERVER_TZ)
    years = df["timestamp"].dt.year.to_numpy(dtype=np.int32)

    bid_o = df["open"].to_numpy(dtype=np.float64)
    bid_h = df["high"].to_numpy(dtype=np.float64)
    bid_l = df["low"].to_numpy(dtype=np.float64)
    bid_c = df["close"].to_numpy(dtype=np.float64)
    ask_o = df["ask_open"].to_numpy(dtype=np.float64)
    ask_h = df["ask_high"].to_numpy(dtype=np.float64)
    ask_l = df["ask_low"].to_numpy(dtype=np.float64)
    ask_c = df["ask_close"].to_numpy(dtype=np.float64)

    c_open = ask_o < bid_o
    c_high = ask_h < bid_h
    c_low = ask_l < bid_l
    c_close = ask_c < bid_c
    c_any = c_open | c_high | c_low | c_close

    meta: dict[str, object] = {}
    if audit_path.exists():
        meta = json.loads(audit_path.read_text(encoding="utf-8"))

    n_rows = int(len(df))
    miss_bars = int(meta.get("missing_ask_bars", 0))
    miss_days = int(meta.get("missing_ask_days", 0))
    sum_monthly = int(meta.get("sum_monthly_rows", n_rows))

    quality_row: dict[str, object] = {
        "Symbol": symbol,
        "Total_Bars": n_rows,
        "Sum_Monthly_Rows": sum_monthly,
        "Missing_Ask_Bars": miss_bars,
        "Missing_Ask_Pct": _fmt_pct(miss_bars, n_rows),
        "Missing_Ask_Days": miss_days,
        "Crossed_Any_Bars": int(c_any.sum()),
        "Crossed_Any_Pct": _fmt_pct(int(c_any.sum()), n_rows),
        "Crossed_Open": int(c_open.sum()),
        "Crossed_High": int(c_high.sum()),
        "Crossed_Low": int(c_low.sum()),
        "Crossed_Close": int(c_close.sum()),
        "Default_Spread_Pts": float(cost_spec.spread_pts),
        "Default_Spread_Price": float(cost_spec.spread_pts * cost_spec.point_size),
        "Point_Size": float(cost_spec.point_size),
    }

    # Spread measured at bar close (raw Ask close - Bid close; clamped only? Keep raw for honest audit)
    # Also compute clamped spread check for reference if crossed quotes exist.
    sp_price = ask_c - bid_c
    sp_pts = sp_price / float(cost_spec.point_size)
    with np.errstate(divide="ignore", invalid="ignore"):
        sp_bps = np.where(bid_c > 0.0, (sp_price / bid_c) * 10_000.0, np.nan)

    is_rollover = (st.minute_of_day >= _ROLLOVER_START_MIN) | (st.minute_of_day <= _ROLLOVER_END_MIN)
    is_regular = ~is_rollover

    rows: list[dict[str, object]] = []
    unique_years = sorted(int(y) for y in np.unique(years))
    for label, ymask in [(str(y), years == y) for y in unique_years] + [("ALL", np.ones(n_rows, dtype=bool))]:
        reg_m = ymask & is_regular
        rol_m = ymask & is_rollover
        rows.append(
            {
                "Year": label,
                "Bars": int(ymask.sum()),
                "Rollover_Bars": int(rol_m.sum()),
                "All_Med_Pts": _median_or_nan(sp_pts[ymask]),
                "All_Med_bps": _median_or_nan(sp_bps[ymask]),
                "ExclRoll_Med_Pts": _median_or_nan(sp_pts[reg_m]),
                "ExclRoll_Med_bps": _median_or_nan(sp_bps[reg_m]),
                "Rollover_Med_Pts": _median_or_nan(sp_pts[rol_m]),
                "Rollover_Med_bps": _median_or_nan(sp_bps[rol_m]),
                "Default_Pts": float(cost_spec.spread_pts),
            }
        )

    return quality_row, pd.DataFrame(rows)


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for rec in df.to_dict(orient="records"):
        cells = []
        for c in cols:
            v = rec[c]
            if isinstance(v, (int, np.integer)):
                cells.append(f"{int(v):,}")
            elif isinstance(v, (float, np.floating)):
                dec = 1 if c.endswith("_Pts") else 2
                cells.append(_fmt_num(float(v), dec))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    quality_rows: list[dict[str, object]] = []
    spread_tables: dict[str, pd.DataFrame] = {}

    for sym in SYMBOLS:
        print(f"Auditing {sym} ...", flush=True)
        qrow, sdf = _audit_symbol(sym)
        quality_rows.append(qrow)
        spread_tables[sym] = sdf
        print(
            f"  bars={qrow['Total_Bars']:,} | miss_ask={qrow['Missing_Ask_Bars']:,} "
            f"({qrow['Missing_Ask_Pct']}, {qrow['Missing_Ask_Days']} days) | "
            f"crossed_any={qrow['Crossed_Any_Bars']:,} ({qrow['Crossed_Any_Pct']}) "
            f"[O={qrow['Crossed_Open']:,} H={qrow['Crossed_High']:,} "
            f"L={qrow['Crossed_Low']:,} C={qrow['Crossed_Close']:,}]",
            flush=True,
        )

    q_df = pd.DataFrame(quality_rows)
    md_lines = [
        "# Real Dukascopy Ask Data Integrity & Yearly Median Spread Audit",
        "",
        "- **Source:** Dukascopy M1 `BID` + `ASK` candles (`jetta.dukascopy.com`), merged strictly causally (no `ffill`/`bfill`).",
        "- **Missing Ask Imputation:** `Bid + default_spread` (instrument default from `engine/costs.py`).",
        "- **Crossed Quote Definition:** Any bar with `ask_open < open`, `ask_high < high`, `ask_low < low`, or `ask_close < close`. Raw values preserved in Parquet; runtime clamps `Ask_m = Bid + m * max(Ask - Bid, 0)`.",
        "- **Rollover Window:** `Europe/Athens` `23:45–01:15` inclusive (EET/EEST, DST-aware).",
        "- **Spread Metric:** Close-of-bar spread `ask_close - close`, reported in both instrument points (`sp_price / point_size`) and bps (`sp_price / close * 10,000`). Years grouped by UTC year.",
        "",
        "## 1. Ask Integrity & Crossed-Quote Summary",
        "",
        _df_to_md(
            q_df[
                [
                    "Symbol",
                    "Total_Bars",
                    "Missing_Ask_Bars",
                    "Missing_Ask_Pct",
                    "Missing_Ask_Days",
                    "Crossed_Any_Bars",
                    "Crossed_Any_Pct",
                    "Crossed_Open",
                    "Crossed_High",
                    "Crossed_Low",
                    "Crossed_Close",
                    "Default_Spread_Pts",
                    "Default_Spread_Price",
                ]
            ]
        ),
        "",
    ]

    for sym in SYMBOLS:
        spec = get_cost_spec(sym)
        md_lines.extend(
            [
                f"## 2. {sym} Yearly Median Spread (`point_size={spec.point_size}`, `default={spec.spread_pts} pts`)",
                "",
                _df_to_md(spread_tables[sym]),
                "",
            ]
        )

    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _REPORTS_DIR / "ask_spread_audit.md"
    out_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Audit report saved -> {out_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
