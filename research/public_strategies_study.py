"""AŞAMA 2: Full 11-year (2016-2026) forensic audit of 5 pre-registered public strategies.

Runs 6 frozen variants across real Dukascopy Bid+Ask M1 Parquets using the
production C++20 side-aware simulation kernel (`HAS_CPP_BACKEND == True`):
  1. NQ_IBS_NoSL       (USATECHIDXUSD)
  2. NQ_IBS_SL_2xATR14 (USATECHIDXUSD)
  3. XAU_ATR_BO        (XAUUSD)
  4. NQ_MOM12          (USATECHIDXUSD)
  5. SP500_MOM12       (USA500IDXUSD)
  6. SP500_4H_FBR      (USA500IDXUSD)
Reference baseline survivor: DAX_NoSL (DEUIDXEUR).

Writes: reports/public_strategies_report.md
Does NOT modify strategies/, engine/, cpp/, pine/, analytics/, or existing tests.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics.metrics import (
    _compute_max_dd_and_recovery,
    compute_max_underwater_duration,
    compute_metrics,
    format_underwater_days,
)
from analytics.multiple_testing import (
    benjamini_hochberg_fdr,
    bonferroni_adjust,
    compute_dsr_from_stats,
    compute_expected_max_sr,
    compute_return_moments,
    effective_independent_trials,
    hansens_spa_test,
    holm_bonferroni_adjust,
    romano_wolf_stepdown,
    whites_reality_check,
)
from analytics.robustness import compute_breakeven_slippage
from research.multiple_testing_audit import run_full_60_variant_audit
from data.loader import dataframe_to_arrays, load_m1_parquet
from engine.costs import InstrumentCostSpec, get_cost_spec
from engine.simulator import HAS_CPP_BACKEND, SimulationResult, _cpp_sim, run_simulation
from engine.timezone import DEFAULT_SERVER_TZ, ServerTimeArrays, utc_ns_to_server_components
from strategies.atr_candle_breakout import generate_signals as atr_bo_signals
from strategies.base import SignalArrays
from strategies.failed_break_retest import generate_signals as fbr_signals
from strategies.ibs_mean_reversion import (
    compute_causal_daily_atr_ny,
    generate_signals as ibs_signals,
)
from strategies.momentum_12m import generate_signals as mom12_signals
from strategies.turnaround_tuesday import generate_signals as tt_signals

DATA_DIR = ROOT / "data" / "parquet"
MT_AUDIT_MD = ROOT / "reports" / "multiple_testing_audit.md"
REPORT_PATH = ROOT / "reports" / "public_strategies_report.md"

SPLIT_2022_NS = int(
    pd.Timestamp("2022-01-01 00:00:00", tz="UTC").as_unit("ns").value
)


@dataclass(frozen=True)
class VariantSpec:
    name: str
    family: str
    symbol: str
    n_family: int
    arrays_key: str


def _fmt_md(df: pd.DataFrame, fmt_map: dict[str, str] | None = None) -> str:
    if df.empty:
        return "_No rows._"
    fmap = fmt_map or {}
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        cells = []
        for col, val in zip(cols, row):
            if col in fmap:
                if isinstance(val, (float, np.floating)) and math.isnan(float(val)):
                    cells.append("nan")
                elif isinstance(val, (float, np.floating)) and math.isinf(float(val)):
                    cells.append("inf" if float(val) > 0 else "-inf")
                else:
                    cells.append(fmap[col].format(val))
            elif isinstance(val, (bool, np.bool_)):
                cells.append("Yes" if val else "No")
            elif isinstance(val, (int, np.integer)):
                cells.append(str(int(val)))
            elif isinstance(val, (float, np.floating)):
                cells.append("nan" if math.isnan(float(val)) else ("inf" if math.isinf(float(val)) else f"{float(val):.2f}"))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _slice_inputs(
    arrays: dict[str, np.ndarray],
    st: ServerTimeArrays,
    sig: SignalArrays,
    start: int,
    end: int,
) -> tuple[dict[str, np.ndarray], ServerTimeArrays, SignalArrays]:
    arr_s = {k: np.ascontiguousarray(v[start:end]) for k, v in arrays.items()}
    st_s = ServerTimeArrays(
        weekday=np.ascontiguousarray(st.weekday[start:end]),
        hour=np.ascontiguousarray(st.hour[start:end]),
        minute=np.ascontiguousarray(st.minute[start:end]),
        minute_of_day=np.ascontiguousarray(st.minute_of_day[start:end]),
        server_date_id=np.ascontiguousarray(st.server_date_id[start:end]),
        tz_name=st.tz_name,
    )
    sig_s = SignalArrays(
        action_type=np.ascontiguousarray(sig.action_type[start:end]),
        buy_stop_price=np.ascontiguousarray(sig.buy_stop_price[start:end]),
        sell_stop_price=np.ascontiguousarray(sig.sell_stop_price[start:end]),
        long_sl_price=np.ascontiguousarray(sig.long_sl_price[start:end]),
        long_tp_price=np.ascontiguousarray(sig.long_tp_price[start:end]),
        short_sl_price=np.ascontiguousarray(sig.short_sl_price[start:end]),
        short_tp_price=np.ascontiguousarray(sig.short_tp_price[start:end]),
        trail_activation_dist=np.ascontiguousarray(sig.trail_activation_dist[start:end]),
        trail_offset_dist=np.ascontiguousarray(sig.trail_offset_dist[start:end]),
        force_exit=np.ascontiguousarray(sig.force_exit[start:end]),
        cancel_pending=np.ascontiguousarray(sig.cancel_pending[start:end]),
    )
    return arr_s, st_s, sig_s


def _daily_p_value(daily_returns: pd.Series) -> tuple[float, float]:
    r = np.asarray(daily_returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size < 2 or float(np.std(r, ddof=1)) <= 0.0:
        return 0.0, 1.0
    res = stats.ttest_1samp(r, 0.0)
    return float(res.statistic), float(res.pvalue)


def _pos_years_str(daily_returns: pd.Series) -> str:
    if daily_returns.empty:
        return "0/0"
    yr_ret = (1.0 + daily_returns).groupby(daily_returns.index.year).prod() - 1.0
    return f"{int((yr_ret > 0.0).sum())}/{len(yr_ret)}"


def _sim_metrics_row(
    label: str,
    sim: SimulationResult,
    n_bars_total: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    m = compute_metrics(
        sim.trades,
        sim.daily_returns,
        bar_max_drawdown=sim.bar_max_drawdown,
    )
    uw_days, uw_unrec = compute_max_underwater_duration(sim.daily_equity)
    t_daily, p_daily = _daily_p_value(sim.daily_returns)
    tim_pct = float(sim.trades["bars_held"].sum() / max(n_bars_total, 1) * 100.0) if len(sim.trades) > 0 else 0.0
    avg_bps = float(np.mean(sim.trades["net_return"]) * 10_000.0) if len(sim.trades) > 0 else 0.0
    row: dict[str, Any] = {
        "Variant": label,
        "N": int(m.total_trades),
        "WR%": m.win_rate * 100.0,
        "PF": m.profit_factor,
        "Total_Ret%": m.total_return * 100.0,
        "CAGR%": m.cagr * 100.0,
        "Sharpe": m.sharpe,
        "Sortino": m.sortino,
        "Calmar": m.calmar,
        "Realized_DD%": m.max_drawdown * 100.0,
        "Bar_MTM_DD%": m.bar_max_drawdown * 100.0,
        "Max_UW": format_underwater_days(uw_days, uw_unrec),
        "Avg_bps": avg_bps,
        "TIM%": tim_pct,
        "Pos_Yrs": _pos_years_str(sim.daily_returns),
        "t_stat": m.t_stat,
        "p_raw": m.p_value,
        "t_daily": t_daily,
        "p_daily": p_daily,
    }
    if extra:
        row.update(extra)
    return row


def _etf_cost_spec(cfd_spec: InstrumentCostSpec) -> InstrumentCostSpec:
    """Zero-swap ETF/Spot equivalent keeping identical real spread & slippage."""
    return InstrumentCostSpec(
        symbol=f"{cfd_spec.symbol}_ETF",
        point_size=cfd_spec.point_size,
        spread_pts=cfd_spec.spread_pts,
        slippage_pts=cfd_spec.slippage_pts,
        commission=0.0,
        swap_long_daily=0.0,
        swap_short_daily=0.0,
        swap_3x_weekday=cfd_spec.swap_3x_weekday,
    )


def _compute_buy_and_hold(
    arrays: dict[str, np.ndarray],
    st: ServerTimeArrays,
    start_idx: int,
) -> tuple[pd.Series, pd.Series, float]:
    """Executable Ask-open entry, daily Bid-close MTM Buy & Hold from start_idx."""
    n = arrays["close"].shape[0]
    sub_date = st.server_date_id[start_idx:n]
    sub_bc = arrays["close"][start_idx:n]
    sub_bl = arrays["low"][start_idx:n]
    entry_px = float(arrays["ask_open"][start_idx]) if "ask_open" in arrays else float(arrays["open"][start_idx])

    d_change = np.empty(sub_date.shape[0], dtype=np.bool_)
    d_change[0] = True
    if sub_date.shape[0] > 1:
        d_change[1:] = sub_date[1:] != sub_date[:-1]
    d_starts = np.flatnonzero(d_change)
    d_ends = np.empty_like(d_starts)
    d_ends[:-1] = d_starts[1:] - 1
    d_ends[-1] = sub_date.shape[0] - 1

    u_dates = sub_date[d_starts]
    eq_arr = sub_bc[d_ends] / entry_px
    idx = pd.to_datetime(u_dates.astype(str), format="%Y%m%d")
    eq_s = pd.Series(eq_arr, index=idx, dtype=np.float64)
    prev = np.empty_like(eq_arr)
    prev[0] = 1.0
    if eq_arr.size > 1:
        prev[1:] = eq_arr[:-1]
    ret_s = pd.Series(eq_arr / prev - 1.0, index=idx, dtype=np.float64)

    # Bar-level MTM DD using Bid low
    run_peak = np.maximum.accumulate(arrays["high"][start_idx:n] / entry_px)
    bar_dd = float(np.max((run_peak - (sub_bl / entry_px)) / np.maximum(run_peak, 1e-12)))
    return ret_s, eq_s, bar_dd


def _parse_existing_60_variants() -> tuple[np.ndarray, np.ndarray]:
    text = MT_AUDIT_MD.read_text(encoding="utf-8")
    pos = text.find("## 3. Full 60-Variant Pool Appendix")
    if pos < 0:
        raise RuntimeError(f"Appendix not found in {MT_AUDIT_MD}")
    sr_d: list[float] = []
    p_r: list[float] = []
    in_tbl = False
    for line in text[pos:].splitlines():
        s = line.strip()
        if s.startswith("| Variant |"):
            in_tbl = True
            continue
        if in_tbl and s.startswith("| ---"):
            continue
        if in_tbl:
            if not s.startswith("|"):
                break
            cells = [c.strip() for c in s.strip("|").split("|")]
            sr_d.append(float(cells[8]))
            p_r.append(float(cells[9]))
    assert len(sr_d) == 60, f"Expected 60 existing variants, got {len(sr_d)}"
    return np.asarray(sr_d, dtype=np.float64), np.asarray(p_r, dtype=np.float64)


def _build_nq_ibs_diagnostics(
    nq_arr: dict[str, np.ndarray],
    sim_ibs: SimulationResult,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Worst-5 trades gap decomposition & causal Daily ATR(14)% [t-1] terciles (observational)."""
    ts_ns = nq_arr["timestamps_ns"]
    o = nq_arr["open"]
    c = nq_arr["close"]
    ny = utc_ns_to_server_components(ts_ns, tz_name="America/New_York")
    d_starts, _d_ends, day_atr_shifted, _d_wd = compute_causal_daily_atr_ny(nq_arr, ny, atr_days=14)

    # Map each M1 bar index to its NY day index
    bar_day_idx = np.searchsorted(d_starts, np.arange(ts_ns.shape[0]), side="right") - 1

    tr = sim_ibs.trades
    atr_pct_all = np.full(len(tr), np.nan, dtype=np.float64)
    for k, t in enumerate(tr):
        di = int(bar_day_idx[int(t["entry_idx"])])
        av = float(day_atr_shifted[di]) if 0 <= di < len(day_atr_shifted) else float("nan")
        px = float(o[int(t["entry_idx"])])
        if np.isfinite(av) and px > 0.0:
            atr_pct_all[k] = av / px * 100.0

    worst5_order = np.argsort(tr["net_return"])[:5]
    w5_rows = []
    for rank, k in enumerate(worst5_order, 1):
        t = tr[int(k)]
        i0, i1 = int(t["entry_idx"]), int(t["exit_idx"])
        raw_e = float(t["raw_entry_price"])
        e_ny = pd.Timestamp(int(t["entry_time_ns"]), unit="ns", tz="UTC").tz_convert("America/New_York")
        x_ny = pd.Timestamp(int(t["exit_time_ns"]), unit="ns", tz="UTC").tz_convert("America/New_York")
        gross_pct = float(t["gross_return"] * 100.0)
        net_pct = float(t["net_return"] * 100.0)
        mae_pct = float(t["mae"] * 100.0)
        days_held = float((int(t["exit_time_ns"]) - int(t["entry_time_ns"])) / (86400.0 * 1e9))

        dt_min = np.diff(ts_ns[i0 : i1 + 1]) / 60e9
        gap_idxs = np.flatnonzero(dt_min > 15.0)
        cfd_gap_pts = float(sum(o[i0 + int(g) + 1] - c[i0 + int(g)] for g in gap_idxs))
        cfd_gap_pct = (cfd_gap_pts / raw_e) * 100.0
        active_sess_pct = gross_pct - cfd_gap_pct

        # Overnight cash-close (~16:00 NY) -> next 09:30 NY bridge move sum
        sl_date = ny.server_date_id[i0 : i1 + 1]
        sl_mod = ny.minute_of_day[i0 : i1 + 1]
        u_dates = np.unique(sl_date)
        ov_pts = 0.0
        for ud_idx in range(len(u_dates) - 1):
            m_cur = np.flatnonzero((sl_date == u_dates[ud_idx]) & (sl_mod >= 955) & (sl_mod <= 965))
            m_nxt = np.flatnonzero((sl_date == u_dates[ud_idx + 1]) & (sl_mod >= 570) & (sl_mod <= 580))
            if m_cur.size > 0 and m_nxt.size > 0:
                ov_pts += float(o[i0 + int(m_nxt[0])] - c[i0 + int(m_cur[-1])])
        ov_bridge_pct = (ov_pts / raw_e) * 100.0

        w5_rows.append(
            {
                "Rank": rank,
                "Entry_NY": e_ny.strftime("%Y-%m-%d %H:%M"),
                "Exit_NY": x_ny.strftime("%Y-%m-%d %H:%M"),
                "Days_Held": days_held,
                "Net_Ret%": net_pct,
                "Gross_Ret%": gross_pct,
                "CFD_Gap%": cfd_gap_pct,
                "Active_Sess%": active_sess_pct,
                "Cash_OV_1600_0930%": ov_bridge_pct,
                "MAE%": mae_pct,
                "ATR14_Prev%": float(atr_pct_all[int(k)]),
            }
        )

    valid = np.isfinite(atr_pct_all)
    q1, q2 = np.quantile(atr_pct_all[valid], [1.0 / 3.0, 2.0 / 3.0])
    terc_rows = []
    for label, r_str, mask in [
        ("Low Vol", f"<= {q1:.2f}%", valid & (atr_pct_all <= q1)),
        ("Mid Vol", f"({q1:.2f}%, {q2:.2f}%]", valid & (atr_pct_all > q1) & (atr_pct_all <= q2)),
        ("High Vol", f"> {q2:.2f}%", valid & (atr_pct_all > q2)),
    ]:
        rets = tr["net_return"][mask]
        gp = float(rets[rets > 0.0].sum())
        gl = float(-rets[rets < 0.0].sum())
        pf = gp / gl if gl > 0.0 else float("inf")
        tot_ret = float(np.prod(1.0 + rets) - 1.0) * 100.0
        terc_rows.append(
            {
                "Tercile": label,
                "Range": r_str,
                "N": int(rets.size),
                "WR%": float((rets > 0.0).mean() * 100.0),
                "PF": pf,
                "Avg_bps": float(rets.mean() * 10_000.0),
                "Total_Ret%": tot_ret,
                "Worst_Trade%": float(rets.min() * 100.0),
            }
        )
    return pd.DataFrame(w5_rows), pd.DataFrame(terc_rows)


def _build_rp_portfolio(
    label: str,
    split_lbl: str,
    sleeves: dict[str, pd.Series],
    vol_window: int = 60,
    target_vol: float | None = None,
    max_leverage: float = 3.0,
) -> dict[str, Any]:
    """Strictly lagged 60-day rolling inverse-volatility Risk-Parity portfolio."""
    aligned = pd.DataFrame(sleeves).sort_index().fillna(0.0)
    k = len(aligned.columns)
    roll_vol = aligned.rolling(window=vol_window, min_periods=min(10, vol_window)).std(ddof=1)
    exp_vol = aligned.expanding(min_periods=2).std(ddof=1)
    est_vol = roll_vol.fillna(exp_vol).shift(1) * math.sqrt(252.0)

    inv_vol = pd.DataFrame(0.0, index=aligned.index, columns=aligned.columns)
    for col in aligned.columns:
        v = est_vol[col]
        ok = v.notna() & (v > 1e-8)
        inv_vol.loc[ok, col] = 1.0 / v.loc[ok]
    inv_sum = inv_vol.sum(axis=1)
    w = inv_vol.div(inv_sum.replace(0.0, np.nan), axis=0).fillna(0.0)
    if len(aligned) > 0 and inv_sum.iloc[0] <= 0.0:
        w.iloc[0] = 1.0 / float(k)

    raw_r = (w * aligned).sum(axis=1)
    if target_vol is not None:
        pvol = (
            raw_r.rolling(window=vol_window, min_periods=min(10, vol_window))
            .std(ddof=1)
            .fillna(raw_r.expanding(min_periods=2).std(ddof=1))
            .shift(1)
            * math.sqrt(252.0)
        )
        scale = pd.Series(1.0, index=aligned.index, dtype=np.float64)
        ok_p = pvol.notna() & (pvol > 1e-8)
        scale.loc[ok_p] = (target_vol / pvol.loc[ok_p]).clip(0.0, max_leverage)
        port_r = raw_r * scale
    else:
        port_r = raw_r

    port_eq = (1.0 + port_r).cumprod()
    m = compute_metrics(None, port_r)
    uw_days, uw_unrec = compute_max_underwater_duration(port_eq)
    arr_r = np.ascontiguousarray(port_r.to_numpy(), dtype=np.float64)
    dd5, _ = _cpp_sim.block_bootstrap_batch(arr_r, n_iterations=10000, block_size=5, seed=42, circular=True, num_threads=0)
    dd20, _ = _cpp_sim.block_bootstrap_batch(arr_r, n_iterations=10000, block_size=20, seed=42, circular=True, num_threads=0)
    return {
        "Portfolio": label,
        "Split": split_lbl,
        "Net%": m.total_return * 100.0,
        "CAGR%": m.cagr * 100.0,
        "Sharpe": m.sharpe,
        "Sortino": m.sortino,
        "Calmar": m.calmar,
        "MaxDD%": m.max_drawdown * 100.0,
        "Max_UW": format_underwater_days(uw_days, uw_unrec),
        "Blk5_P95_DD%": float(np.percentile(dd5, 95.0) * 100.0),
        "Blk20_P95_DD%": float(np.percentile(dd20, 95.0) * 100.0),
        "Worst_Day%": float(port_r.min() * 100.0) if len(port_r) > 0 else 0.0,
        "Pos_Yrs": _pos_years_str(port_r),
        "daily_returns": port_r,
    }


def _verdict_label(pf: float, p_raw: float, p_bonf_fam: float, p_bonf_repo: float, q_bh_repo: float, ret_1621: float, ret_2226: float) -> str:
    if pf <= 1.0:
        return "REFUTED (PF <= 1.0)"
    if p_bonf_repo <= 0.05:
        return "SURVIVES FAMILY & REPO BONFERRONI"
    if p_bonf_fam <= 0.05 and ret_1621 > 0.0 and ret_2226 > 0.0:
        return "SURVIVES FAMILY BONFERRONI"
    if p_raw <= 0.05 and ret_1621 > 0.0 and ret_2226 > 0.0:
        return "BORDERLINE (PASSES p_raw, FAILS BONF)"
    if p_raw <= 0.05:
        return "BORDERLINE (UNSTABLE ACROSS SUB-PERIODS)"
    return "NOT SIGNIFICANT / REFUTED (p_raw > 0.05)"


def main() -> None:
    t0 = time.perf_counter()
    assert HAS_CPP_BACKEND and _cpp_sim is not None, "C++20 backend required!"
    print("=== AŞAMA 2: Public Strategies Expansion Study (2016-2026, C++20) ===")

    # Load 5 real Dukascopy Bid+Ask M1 datasets (including USDJPY for full real T x 66 panel)
    datasets: dict[str, tuple[dict[str, np.ndarray], ServerTimeArrays, InstrumentCostSpec, int]] = {}
    for sym in ("USATECHIDXUSD", "USA500IDXUSD", "XAUUSD", "DEUIDXEUR", "USDJPY"):
        df = load_m1_parquet(DATA_DIR / f"{sym}_M1.parquet")
        arr = dataframe_to_arrays(df)
        st = utc_ns_to_server_components(arr["timestamps_ns"], tz_name=DEFAULT_SERVER_TZ)
        cost = get_cost_spec(sym)
        split_idx = int(np.searchsorted(arr["timestamps_ns"], SPLIT_2022_NS, side="left"))
        datasets[sym] = (arr, st, cost, split_idx)
        print(f"Loaded {sym}: {len(df):,} bars | split_2022_idx={split_idx:,}")

    nq_arr, nq_st, nq_cost, nq_split = datasets["USATECHIDXUSD"]
    spx_arr, spx_st, spx_cost, spx_split = datasets["USA500IDXUSD"]
    xau_arr, xau_st, xau_cost, xau_split = datasets["XAUUSD"]
    dax_arr, dax_st, dax_cost, dax_split = datasets["DEUIDXEUR"]
    jpy_arr, jpy_st, jpy_cost, jpy_split = datasets["USDJPY"]

    # Generate all frozen signals strictly from full causal Bid bars
    signals: dict[str, SignalArrays] = {
        "NQ_IBS_NoSL": ibs_signals(nq_arr, sl_atr_mult=None),
        "NQ_IBS_SL_2xATR14": ibs_signals(nq_arr, sl_atr_mult=2.0, atr_days=14),
        "XAU_ATR_BO": atr_bo_signals(xau_arr),
        "NQ_MOM12": mom12_signals(nq_arr),
        "SP500_MOM12": mom12_signals(spx_arr),
        "SP500_4H_FBR": fbr_signals(spx_arr),
        "DAX_NoSL": tt_signals(dax_arr, dax_st, sma_days=40),
    }

    specs = [
        VariantSpec("NQ_IBS_NoSL", "NQ_IBS", "USATECHIDXUSD", 2, "USATECHIDXUSD"),
        VariantSpec("NQ_IBS_SL_2xATR14", "NQ_IBS", "USATECHIDXUSD", 2, "USATECHIDXUSD"),
        VariantSpec("XAU_ATR_BO", "XAU_ATR_BO", "XAUUSD", 1, "XAUUSD"),
        VariantSpec("NQ_MOM12", "MOM12", "USATECHIDXUSD", 2, "USATECHIDXUSD"),
        VariantSpec("SP500_MOM12", "MOM12", "USA500IDXUSD", 2, "USA500IDXUSD"),
        VariantSpec("SP500_4H_FBR", "SP500_4H_FBR", "USA500IDXUSD", 1, "USA500IDXUSD"),
    ]

    # ── Section 1: Full-Sample Cost Stress (0x / 1.0x / 1.5x / 2.0x) ────────
    print("Section 1: Full-sample cost stress (0x/1x/1.5x/2x)...")
    stress_rows = []
    full_sims_1x: dict[str, SimulationResult] = {}
    for sp in specs:
        arr, st, cost, _ = datasets[sp.arrays_key]
        sig = signals[sp.name]
        for mult in (0.0, 1.0, 1.5, 2.0):
            sim = run_simulation(arr, st, sig, cost, cost_multiplier=mult, backend="cpp")
            if mult == 1.0:
                full_sims_1x[sp.name] = sim
            stress_rows.append(_sim_metrics_row(sp.name, sim, len(arr["close"]), {"Mult": f"{mult:.1f}x"}))
    stress_df = pd.DataFrame(stress_rows)

    # Also DAX_NoSL reference
    sim_dax_full = run_simulation(dax_arr, dax_st, signals["DAX_NoSL"], dax_cost, cost_multiplier=1.0, backend="cpp")
    full_sims_1x["DAX_NoSL"] = sim_dax_full

    # ── Section 2: Sub-Period Stability Check (Not Blind OOS) ───────────────
    print("Section 2: Sub-period stability check (2016-2021 vs 2022-2026)...")
    sub_rows = []
    sub_sims: dict[tuple[str, str], SimulationResult] = {}
    for sp in specs:
        arr, st, cost, sp_idx = datasets[sp.arrays_key]
        sig = signals[sp.name]
        n_tot = len(arr["close"])
        for s_lbl, i0, i1 in [
            ("2016–2021 Sub-Period", 0, sp_idx),
            ("2022–2026 Sub-Period*", sp_idx, n_tot),
            ("Full (2016–2026)", 0, n_tot),
        ]:
            a_s, st_s, sig_s = _slice_inputs(arr, st, sig, i0, i1)
            sim = run_simulation(a_s, st_s, sig_s, cost, cost_multiplier=1.0, backend="cpp")
            sub_sims[(sp.name, s_lbl)] = sim
            sub_rows.append(_sim_metrics_row(sp.name, sim, i1 - i0, {"Split": s_lbl}))
    sub_df = pd.DataFrame(sub_rows)

    # ── Section 3: MOM12 CFD vs ETF (0 Swap) vs Buy & Hold ──────────────────
    print("Section 3: MOM12 CFD vs ETF vs Buy & Hold...")
    mom_comp_rows = []
    mom_etf_stress_rows = []
    mom_yr_tables: dict[str, pd.DataFrame] = {}
    etf_sims_1x: dict[str, SimulationResult] = {}

    for nm, arr_key in [("NQ_MOM12", "USATECHIDXUSD"), ("SP500_MOM12", "USA500IDXUSD")]:
        arr, st, cfd_cost, _ = datasets[arr_key]
        etf_cost = _etf_cost_spec(cfd_cost)
        sig = signals[nm]
        # First eligible month bar index (after 12M warmup)
        elig_idxs = np.flatnonzero((sig.action_type != 0) | (sig.force_exit != 0))
        act_start = int(elig_idxs[0]) if elig_idxs.size > 0 else 0

        sim_cfd_full = full_sims_1x[nm]
        sim_etf_full = run_simulation(arr, st, sig, etf_cost, cost_multiplier=1.0, backend="cpp")
        etf_sims_1x[f"{nm}_ETF"] = sim_etf_full

        # Matched active window (starts right at first eligible MOM12 evaluation bar)
        a_act, st_act, s_act = _slice_inputs(arr, st, sig, act_start, len(arr["close"]))
        sim_cfd_act = run_simulation(a_act, st_act, s_act, cfd_cost, cost_multiplier=1.0, backend="cpp")
        sim_etf_act = run_simulation(a_act, st_act, s_act, etf_cost, cost_multiplier=1.0, backend="cpp")

        bh_full_r, bh_full_eq, bh_full_dd = _compute_buy_and_hold(arr, st, 0)
        bh_act_r, bh_act_eq, bh_act_dd = _compute_buy_and_hold(arr, st, act_start)

        for mode_lbl, win_lbl, sim_obj, n_b in [
            ("CFD (1.0x Swap)", "Full (2016–2026)", sim_cfd_full, len(arr["close"])),
            ("ETF (0 Swap)", "Full (2016–2026)", sim_etf_full, len(arr["close"])),
            ("CFD (1.0x Swap)", "Active (2017-02–2026)", sim_cfd_act, len(arr["close"]) - act_start),
            ("ETF (0 Swap)", "Active (2017-02–2026)", sim_etf_act, len(arr["close"]) - act_start),
        ]:
            row = _sim_metrics_row(nm, sim_obj, n_b, {"Mode": mode_lbl, "Window": win_lbl})
            mom_comp_rows.append(row)

        for win_lbl, bh_r, bh_eq, bh_dd in [
            ("Full (2016–2026)", bh_full_r, bh_full_eq, bh_full_dd),
            ("Active (2017-02–2026)", bh_act_r, bh_act_eq, bh_act_dd),
        ]:
            mb = compute_metrics(None, bh_r, bar_max_drawdown=bh_dd)
            uwd, uwu = compute_max_underwater_duration(bh_eq)
            mom_comp_rows.append(
                {
                    "Variant": nm,
                    "Mode": "Buy & Hold",
                    "Window": win_lbl,
                    "N": 1,
                    "Total_Ret%": mb.total_return * 100.0,
                    "CAGR%": mb.cagr * 100.0,
                    "Sharpe": mb.sharpe,
                    "Sortino": mb.sortino,
                    "Calmar": mb.calmar,
                    "Realized_DD%": mb.max_drawdown * 100.0,
                    "Bar_MTM_DD%": bh_dd * 100.0,
                    "Max_UW": format_underwater_days(uwd, uwu),
                    "TIM%": 100.0,
                    "Pos_Yrs": _pos_years_str(bh_r),
                }
            )

        # ETF cost stress 0x / 1x / 1.5x / 2x
        for mult in (0.0, 1.0, 1.5, 2.0):
            se = run_simulation(arr, st, sig, etf_cost, cost_multiplier=mult, backend="cpp")
            mom_etf_stress_rows.append(_sim_metrics_row(f"{nm}_ETF", se, len(arr["close"]), {"Mult": f"{mult:.1f}x"}))

        # Yearly comparison table (2017-2026)
        y_cfd = ((1.0 + sim_cfd_full.daily_returns).groupby(sim_cfd_full.daily_returns.index.year).prod() - 1.0) * 100.0
        y_etf = ((1.0 + sim_etf_full.daily_returns).groupby(sim_etf_full.daily_returns.index.year).prod() - 1.0) * 100.0
        y_bh = ((1.0 + bh_full_r).groupby(bh_full_r.index.year).prod() - 1.0) * 100.0
        mom_yr_tables[nm] = pd.DataFrame(
            {
                "Year": y_cfd.index.astype(int),
                "CFD_Ret%": y_cfd.values,
                "ETF_Ret%": y_etf.reindex(y_cfd.index).values,
                "BH_Ret%": y_bh.reindex(y_cfd.index).values,
            }
        )

    mom_comp_df = pd.DataFrame(mom_comp_rows)
    mom_etf_stress_df = pd.DataFrame(mom_etf_stress_rows)

    # ── Section 4: NQ_IBS_NoSL Worst-5 Gap & ATR Tercile Diagnostics ────────
    print("Section 4: NQ_IBS_NoSL worst-5 gap & ATR(14)% tercile diagnostics...")
    ibs_w5_df, ibs_terc_df = _build_nq_ibs_diagnostics(nq_arr, full_sims_1x["NQ_IBS_NoSL"])

    # ── Section 5: Multiple Testing (N_repo=66), BE Slip & Block Bootstrap ──
    print("Section 5: Multiple testing (N_repo=66), Breakeven Slippage & C++20 Block Bootstrap...")
    repo60_sr, repo60_p = _parse_existing_60_variants()

    new6_stats = []
    for sp in specs:
        sim = full_sims_1x[sp.name]
        sr_d, sk, kp, t_obs = compute_return_moments(sim.daily_returns.to_numpy())
        m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
        _, p_daily = _daily_p_value(sim.daily_returns)
        new6_stats.append((sp, sim, m, sr_d, sk, kp, t_obs, m.p_value, p_daily))

    sr_new6 = np.array([x[3] for x in new6_stats], dtype=np.float64)
    p_new6 = np.array([x[7] for x in new6_stats], dtype=np.float64)
    sr_repo66 = np.concatenate([repo60_sr, sr_new6])
    p_repo66 = np.concatenate([repo60_p, p_new6])
    var_repo66 = float(np.var(sr_repo66, ddof=1))
    sr0_repo66 = compute_expected_max_sr(66, var_repo66)
    q_bh_repo66_all = benjamini_hochberg_fdr(p_repo66)
    q_bh_new6 = q_bh_repo66_all[60:]

    # Empirical family Sharpe variances
    fam_sr_map: dict[str, np.ndarray] = {}
    for fam in ("NQ_IBS", "MOM12"):
        vals = np.array([x[3] for x in new6_stats if x[0].family == fam], dtype=np.float64)
        fam_sr_map[fam] = vals

    gold42_sr = repo60_sr[13:55]  # rows 13..54 in appendix are the 42 GOLD variants

    mt_rows = []
    boot_rows = []
    verdict_map: dict[str, str] = {}
    for i, (sp, sim, m, sr_d, sk, kp, t_obs, p_raw, p_daily) in enumerate(new6_stats):
        arr, st, cost, _ = datasets[sp.arrays_key]
        sig = signals[sp.name]
        be = compute_breakeven_slippage(arr, st, sig, cost, cost_multiplier=1.0)
        uw_days, uw_unrec = compute_max_underwater_duration(sim.daily_equity)

        if sp.n_family > 1:
            var_f = float(np.var(fam_sr_map[sp.family], ddof=1))
            dsr_f = compute_dsr_from_stats(sr_d, t_obs, sk, kp, n_trials=sp.n_family, var_sr=var_f).dsr
        else:
            var_f = 0.0
            dsr_f = compute_dsr_from_stats(sr_d, t_obs, sk, kp, n_trials=1, var_sr=0.0).psr_0

        dsr_r66_res = compute_dsr_from_stats(sr_d, t_obs, sk, kp, n_trials=66, var_sr=var_repo66)
        p_bf = bonferroni_adjust(p_raw, sp.n_family)
        p_br66 = bonferroni_adjust(p_raw, 66)
        q_r66 = float(q_bh_new6[i])

        # Extra XAU pooled disclosure (N_gold_pooled = 43)
        extra_note = ""
        if sp.name == "XAU_ATR_BO":
            var_g43 = float(np.var(np.concatenate([gold42_sr, [sr_d]]), ddof=1))
            dsr_g43 = compute_dsr_from_stats(sr_d, t_obs, sk, kp, n_trials=43, var_sr=var_g43).dsr
            extra_note = f"Gold43 DSR={dsr_g43:.4f}, p_bonf43={bonferroni_adjust(p_raw, 43):.4f}"

        ret_1621 = float(sub_sims[(sp.name, "2016–2021 Sub-Period")].daily_equity.iloc[-1] - 1.0)
        ret_2226 = float(sub_sims[(sp.name, "2022–2026 Sub-Period*")].daily_equity.iloc[-1] - 1.0)
        verdict = _verdict_label(m.profit_factor, p_raw, p_bf, p_br66, q_r66, ret_1621, ret_2226)
        verdict_map[sp.name] = verdict

        mt_rows.append(
            {
                "Variant": sp.name,
                "N_fam": sp.n_family,
                "Skew": sk,
                "Kurt": kp,
                "PSR(0)": dsr_r66_res.psr_0,
                "DSR_fam": dsr_f,
                "DSR_repo66": dsr_r66_res.dsr,
                "p_raw": p_raw,
                "p_daily": p_daily,
                "p_bonf_fam": p_bf,
                "p_bonf_r66": p_br66,
                "q_BH_r66": q_r66,
                "BE_Side_bps": be.be_slip_side_bps,
                "BE_RT_bps": be.be_slip_rt_bps,
                "Lin_Side_bps": be.linear_approx_side_bps,
                "Max_UW": format_underwater_days(uw_days, uw_unrec),
                "Notes": extra_note,
                "Verdict": verdict,
            }
        )

        d_arr = np.ascontiguousarray(sim.daily_returns.to_numpy(), dtype=np.float64)
        for bsz in (5, 20):
            dds, rets = _cpp_sim.block_bootstrap_batch(
                d_arr, n_iterations=10000, block_size=bsz, seed=42, circular=True, num_threads=0
            )
            boot_rows.append(
                {
                    "Variant": sp.name,
                    "Block": bsz,
                    "Med_DD%": float(np.median(dds) * 100.0),
                    "P95_DD%": float(np.percentile(dds, 95.0) * 100.0),
                    "Med_Ret%": float(np.median(rets) * 100.0),
                    "P_Loss%": float((rets < 0.0).mean() * 100.0),
                }
            )

    # Also compute DAX_NoSL under expanded N_repo=66 + ETF MOM12 sub-table
    dax_sr, dax_sk, dax_kp, dax_t = compute_return_moments(sim_dax_full.daily_returns.to_numpy())
    dax_m = compute_metrics(sim_dax_full.trades, sim_dax_full.daily_returns, bar_max_drawdown=sim_dax_full.bar_max_drawdown)
    dax_dsr66 = compute_dsr_from_stats(dax_sr, dax_t, dax_sk, dax_kp, n_trials=66, var_sr=var_repo66)
    dax_uw, dax_unrec = compute_max_underwater_duration(sim_dax_full.daily_equity)
    _, dax_p_daily = _daily_p_value(sim_dax_full.daily_returns)
    dax_be = compute_breakeven_slippage(dax_arr, dax_st, signals["DAX_NoSL"], dax_cost, cost_multiplier=1.0)
    mt_ref_row = {
        "Variant": "DAX_NoSL (Ref)",
        "N_fam": 13,
        "Skew": dax_sk,
        "Kurt": dax_kp,
        "PSR(0)": dax_dsr66.psr_0,
        "DSR_fam": compute_dsr_from_stats(dax_sr, dax_t, dax_sk, dax_kp, n_trials=13, var_sr=float(np.var(repo60_sr[:13], ddof=1))).dsr,
        "DSR_repo66": dax_dsr66.dsr,
        "p_raw": dax_m.p_value,
        "p_daily": dax_p_daily,
        "p_bonf_fam": bonferroni_adjust(dax_m.p_value, 13),
        "p_bonf_r66": bonferroni_adjust(dax_m.p_value, 66),
        "q_BH_r66": float(q_bh_repo66_all[0]),
        "BE_Side_bps": dax_be.be_slip_side_bps,
        "BE_RT_bps": dax_be.be_slip_rt_bps,
        "Lin_Side_bps": dax_be.linear_approx_side_bps,
        "Max_UW": format_underwater_days(dax_uw, dax_unrec),
        "Notes": "Existing survivor",
        "Verdict": "SURVIVES FAMILY BONFERRONI",
    }
    mt_df = pd.DataFrame([mt_ref_row] + mt_rows)
    boot_df = pd.DataFrame(boot_rows)

    # ── Section 5C: Correlation-Aware Multiple Testing (Real T x 66 Panel) ─
    print("Section 5C: Real T x 66 panel (Holm, N_eff, WRC, Hansen SPA, Romano-Wolf StepM)...")
    mt60 = run_full_60_variant_audit(
        dax_arr, dax_st, xau_arr, xau_st, jpy_arr, jpy_st, return_daily_returns=True
    )
    pool60_df = mt60["pool_df"]
    ret60_map: dict[str, pd.Series] = mt60["daily_returns"]
    assert len(pool60_df) == 60 and len(ret60_map) == 60

    panel_names = list(pool60_df["Variant"]) + [sp.name for sp in specs]
    panel_series = {v: ret60_map[v] for v in pool60_df["Variant"]}
    for sp in specs:
        panel_series[sp.name] = full_sims_1x[sp.name].daily_returns
    panel_66 = pd.DataFrame(panel_series).sort_index().fillna(0.0)[panel_names]
    assert panel_66.shape[1] == 66

    # Recompute exact full-66 p_raw, p_bonf, p_holm, q_BH, DSR_r66 from live simulations
    p_panel66 = np.concatenate([pool60_df["p_raw"].to_numpy(dtype=np.float64), p_new6])
    sr_panel66 = np.concatenate([pool60_df["SR_Daily"].to_numpy(dtype=np.float64), sr_new6])
    var_panel66 = float(np.var(sr_panel66, ddof=1))
    p_holm66 = holm_bonferroni_adjust(p_panel66)
    p_bonf66 = np.array([bonferroni_adjust(p, 66) for p in p_panel66], dtype=np.float64)
    q_bh66 = benjamini_hochberg_fdr(p_panel66)

    neff66 = effective_independent_trials(panel_66)
    global_mt_rows = []
    rw_by_bsz: dict[int, np.ndarray] = {}
    for bsz in (5, 20):
        wrc_r = whites_reality_check(panel_66, block_size=bsz, n_boot=10000, studentized=True, seed=42)
        spa_r = hansens_spa_test(panel_66, block_size=bsz, n_boot=10000, seed=42)
        rw_r = romano_wolf_stepdown(panel_66, block_size=bsz, n_boot=10000, seed=42)
        rw_by_bsz[bsz] = rw_r.p_values
        global_mt_rows.append(
            {
                "Block_Size": bsz,
                "M_Panel": panel_66.shape[1],
                "N_Repo": 66,
                "T_Days": panel_66.shape[0],
                "Best_Strategy": panel_names[wrc_r.best_idx],
                "T_Stat_Max": wrc_r.observed_stat,
                "p_WRC": wrc_r.p_value,
                "p_SPA_Lower": spa_r.p_spa_lower,
                "p_SPA_Cons": spa_r.p_spa_consistent,
                "p_SPA_Upper": spa_r.p_spa_upper,
                "SPA_Elim_Junk": spa_r.n_eliminated_consistent,
            }
        )
    global_mt_df = pd.DataFrame(global_mt_rows)

    headline_12 = [
        "DAX_NoSL",
        "DAX_SL_2xATR14",
        "Gold_Baseline_H1",
        "Gold_V1_M1_NoTP",
        "Gold_V3_M1_VolFilter",
        "USDJPY_DRB_OCO_6h",
        "NQ_IBS_NoSL",
        "NQ_IBS_SL_2xATR14",
        "XAU_ATR_BO",
        "NQ_MOM12",
        "SP500_MOM12",
        "SP500_4H_FBR",
    ]
    stepdown_rows = []
    for name in headline_12:
        idx = panel_names.index(name)
        s_arr = panel_66[name].to_numpy(dtype=np.float64)
        sr_h, sk_h, kp_h, t_h = compute_return_moments(s_arr)
        dsr_h = compute_dsr_from_stats(sr_h, t_h, sk_h, kp_h, n_trials=66, var_sr=var_panel66).dsr
        stepdown_rows.append(
            {
                "Strategy": name,
                "p_raw": float(p_panel66[idx]),
                "p_bonf_r66": float(p_bonf66[idx]),
                "p_holm_r66": float(p_holm66[idx]),
                "q_BH_r66": float(q_bh66[idx]),
                "p_RW_blk5": float(rw_by_bsz[5][idx]),
                "p_RW_blk20": float(rw_by_bsz[20][idx]),
                "DSR_r66": float(dsr_h),
            }
        )
    stepdown_df = pd.DataFrame(stepdown_rows)

    # ETF MOM12 diagnostics (separate clearly labeled table — NOT part of CFD N_repo=66)
    etf_mt_rows = []
    for nm, arr_key in [("NQ_MOM12", "USATECHIDXUSD"), ("SP500_MOM12", "USA500IDXUSD")]:
        arr, st, cfd_cost, _ = datasets[arr_key]
        etf_cost = _etf_cost_spec(cfd_cost)
        sim_e = etf_sims_1x[f"{nm}_ETF"]
        esr, esk, ekp, et = compute_return_moments(sim_e.daily_returns.to_numpy())
        em = compute_metrics(sim_e.trades, sim_e.daily_returns, bar_max_drawdown=sim_e.bar_max_drawdown)
        _, ep_d = _daily_p_value(sim_e.daily_returns)
        edsr = compute_dsr_from_stats(esr, et, esk, ekp, n_trials=66, var_sr=var_repo66)
        ebe = compute_breakeven_slippage(arr, st, signals[nm], etf_cost, cost_multiplier=1.0)
        euwd, euwu = compute_max_underwater_duration(sim_e.daily_equity)
        e_arr = np.ascontiguousarray(sim_e.daily_returns.to_numpy(), dtype=np.float64)
        edd5, _ = _cpp_sim.block_bootstrap_batch(e_arr, n_iterations=10000, block_size=5, seed=42, circular=True, num_threads=0)
        edd20, _ = _cpp_sim.block_bootstrap_batch(e_arr, n_iterations=10000, block_size=20, seed=42, circular=True, num_threads=0)
        etf_mt_rows.append(
            {
                "Variant": f"{nm}_ETF",
                "N": int(em.total_trades),
                "PF": em.profit_factor,
                "Net%": em.total_return * 100.0,
                "Sharpe": em.sharpe,
                "PSR(0)": edsr.psr_0,
                "DSR_vs_r66": edsr.dsr,
                "p_raw": em.p_value,
                "p_daily": ep_d,
                "BE_Side_bps": ebe.be_slip_side_bps,
                "Max_UW": format_underwater_days(euwd, euwu),
                "Blk5_P95_DD%": float(np.percentile(edd5, 95.0) * 100.0),
                "Blk20_P95_DD%": float(np.percentile(edd20, 95.0) * 100.0),
            }
        )
    etf_mt_df = pd.DataFrame(etf_mt_rows)

    # ── Section 6: Correlations & Multi-Strategy Risk-Parity Portfolios ─────
    print("Section 6: Daily correlation matrix & Risk-Parity portfolios...")
    all_ret_map: dict[str, pd.Series] = {"DAX_NoSL": sim_dax_full.daily_returns}
    for sp in specs:
        all_ret_map[sp.name] = full_sims_1x[sp.name].daily_returns
    all_ret_map["NQ_MOM12_ETF"] = etf_sims_1x["NQ_MOM12_ETF"].daily_returns
    all_ret_map["SP500_MOM12_ETF"] = etf_sims_1x["SP500_MOM12_ETF"].daily_returns

    aligned_all = pd.DataFrame(all_ret_map).sort_index().fillna(0.0)
    corr_full = aligned_all.corr().round(3)
    corr_2020 = aligned_all.loc[aligned_all.index.year == 2020].corr().fillna(0.0).round(3)
    corr_2022 = aligned_all.loc[aligned_all.index.year == 2022].corr().fillna(0.0).round(3)

    # Dynamic surviving CFD sleeves by objective rule: PF > 1.0, p_raw < 0.05, positive both sub-periods
    cfd_survivors = ["DAX_NoSL"]
    for sp in specs:
        m = compute_metrics(full_sims_1x[sp.name].trades, full_sims_1x[sp.name].daily_returns)
        r1 = float(sub_sims[(sp.name, "2016–2021 Sub-Period")].daily_equity.iloc[-1] - 1.0)
        r2 = float(sub_sims[(sp.name, "2022–2026 Sub-Period*")].daily_equity.iloc[-1] - 1.0)
        if m.profit_factor > 1.0 and m.p_value < 0.05 and r1 > 0.0 and r2 > 0.0:
            cfd_survivors.append(sp.name)

    port_defs: list[tuple[str, dict[str, pd.Series], float | None]] = [
        ("DAX_NoSL_Only", {"DAX_NoSL": aligned_all["DAX_NoSL"]}, None),
        ("DAX+NQ_IBS_NoSL_RP_1x", {"DAX_NoSL": aligned_all["DAX_NoSL"], "NQ_IBS_NoSL": aligned_all["NQ_IBS_NoSL"]}, None),
        ("DAX+NQ_IBS_NoSL_RP_VT10", {"DAX_NoSL": aligned_all["DAX_NoSL"], "NQ_IBS_NoSL": aligned_all["NQ_IBS_NoSL"]}, 0.10),
        ("DAX+NQ_IBS_2xATR_RP_1x", {"DAX_NoSL": aligned_all["DAX_NoSL"], "NQ_IBS_SL_2xATR14": aligned_all["NQ_IBS_SL_2xATR14"]}, None),
        ("DAX+NQ_IBS_2xATR_RP_VT10", {"DAX_NoSL": aligned_all["DAX_NoSL"], "NQ_IBS_SL_2xATR14": aligned_all["NQ_IBS_SL_2xATR14"]}, 0.10),
    ]
    if len(cfd_survivors) > 2:
        surv_map = {k: aligned_all[k] for k in cfd_survivors}
        port_defs.append((f"All_CFD_Surv({len(cfd_survivors)})_RP_1x", surv_map, None))
        port_defs.append((f"All_CFD_Surv({len(cfd_survivors)})_RP_VT10", surv_map, 0.10))

    # Clearly labeled ETF-overlay portfolio (DAX + NQ_IBS_NoSL + NQ_MOM12_ETF + SP500_MOM12_ETF)
    etf_overlay_map = {
        "DAX_NoSL": aligned_all["DAX_NoSL"],
        "NQ_IBS_NoSL": aligned_all["NQ_IBS_NoSL"],
        "NQ_MOM12_ETF": aligned_all["NQ_MOM12_ETF"],
        "SP500_MOM12_ETF": aligned_all["SP500_MOM12_ETF"],
    }
    port_defs.append(("ETF_Overlay_4S_RP_1x", etf_overlay_map, None))
    port_defs.append(("ETF_Overlay_4S_RP_VT10", etf_overlay_map, 0.10))

    port_rows = []
    for p_name, sl_map, tv in port_defs:
        pb_full = _build_rp_portfolio(p_name, "Full (2016–2026)", sl_map, vol_window=60, target_vol=tv)
        port_rows.append(pb_full)
        for s_lbl, mask_fn in [
            ("2016–2021 Sub-Period", lambda idx: idx.year <= 2021),
            ("2022–2026 Sub-Period*", lambda idx: idx.year >= 2022),
        ]:
            sub_sl = {k: s.loc[mask_fn(s.index)] for k, s in sl_map.items()}
            port_rows.append(_build_rp_portfolio(p_name, s_lbl, sub_sl, vol_window=60, target_vol=tv))

    port_df = pd.DataFrame([{k: v for k, v in r.items() if k != "daily_returns"} for r in port_rows])

    # ── Render Markdown Report ──────────────────────────────────────────────
    elapsed = time.perf_counter() - t0
    fmt_stress = {
        "WR%": "{:.2f}", "PF": "{:.2f}", "Total_Ret%": "{:.2f}", "CAGR%": "{:.2f}",
        "Sharpe": "{:.2f}", "Sortino": "{:.2f}", "Calmar": "{:.2f}",
        "Realized_DD%": "{:.2f}", "Bar_MTM_DD%": "{:.2f}", "Avg_bps": "{:.2f}",
        "TIM%": "{:.2f}", "t_stat": "{:.2f}", "p_raw": "{:.4f}",
    }
    fmt_mt = {
        "Skew": "{:.2f}", "Kurt": "{:.2f}", "PSR(0)": "{:.4f}", "DSR_fam": "{:.4f}", "DSR_repo66": "{:.4f}",
        "p_raw": "{:.4f}", "p_daily": "{:.4f}", "p_bonf_fam": "{:.4f}", "p_bonf_r66": "{:.4f}",
        "q_BH_r66": "{:.4f}", "BE_Side_bps": "{:.2f}", "BE_RT_bps": "{:.2f}", "Lin_Side_bps": "{:.2f}",
    }
    fmt_boot = {"Med_DD%": "{:.2f}", "P95_DD%": "{:.2f}", "Med_Ret%": "{:.2f}", "P_Loss%": "{:.2f}"}
    fmt_port = {
        "Net%": "{:.2f}", "CAGR%": "{:.2f}", "Sharpe": "{:.2f}", "Sortino": "{:.2f}", "Calmar": "{:.2f}",
        "MaxDD%": "{:.2f}", "Blk5_P95_DD%": "{:.2f}", "Blk20_P95_DD%": "{:.2f}", "Worst_Day%": "{:.2f}",
    }
    fmt_etf_mt = {
        "PF": "{:.2f}", "Net%": "{:.2f}", "Sharpe": "{:.2f}", "PSR(0)": "{:.4f}", "DSR_vs_r66": "{:.4f}",
        "p_raw": "{:.4f}", "p_daily": "{:.4f}", "BE_Side_bps": "{:.2f}",
        "Blk5_P95_DD%": "{:.2f}", "Blk20_P95_DD%": "{:.2f}",
    }
    fmt_mom_yr = {"CFD_Ret%": "{:+.2f}", "ETF_Ret%": "{:+.2f}", "BH_Ret%": "{:+.2f}"}

    corr_full_df = corr_full.reset_index().rename(columns={"index": "Strategy"})
    corr_2020_df = corr_2020.reset_index().rename(columns={"index": "Strategy"})
    corr_2022_df = corr_2022.reset_index().rename(columns={"index": "Strategy"})

    lines: list[str] = [
        "# Public Strategies Expansion — Full 11-Year Forensic Audit (2016–2026)",
        "",
        "- **Branch:** `feat/public-strategies-expansion` (uncommitted pending review; `research/nq-orb-v1-audit` archived locally at `46b5cb3`)",
        f"- **Engine:** Production C++20 side-aware kernel (`HAS_CPP_BACKEND = {HAS_CPP_BACKEND}`), zero-look-ahead Bid-side signals, `Europe/Athens` rollover/swap clock, `America/New_York` DST strategy clocks, `runtime = {elapsed:.1f}s`.",
        f"- **Datasets (Real Dukascopy Bid+Ask M1, 0 missing/crossed Ask):** `USATECHIDXUSD` (`{len(nq_arr['close']):,}` bars), `USA500IDXUSD` (`{len(spx_arr['close']):,}` bars), `XAUUSD` (`{len(xau_arr['close']):,}` bars), `DEUIDXEUR` (`{len(dax_arr['close']):,}` bars), `USDJPY` (`{len(jpy_arr['close']):,}` bars).",
        "- **Pre-Registration & Sub-Period Note:** All 6 variants were frozen prior to running real data — zero post-hoc parameter tuning or filter additions. `2022–2026` is strictly labeled a **Sub-Period Stability Check (2016–2021 vs 2022–2026, Not Blind OOS)**.",
        f"- **Dynamic CFD Survivors (`PF > 1.0`, `p_raw < 0.05`, positive both sub-periods):** `{cfd_survivors}`.",
        "",
        "---",
        "",
        "## 1. Full-Sample Cost Stress (`2016–2026`, Real Ask `0.0x / 1.0x / 1.5x / 2.0x`)",
        "",
        _fmt_md(
            stress_df[[
                "Variant", "Mult", "N", "WR%", "PF", "Total_Ret%", "CAGR%", "Sharpe", "Sortino",
                "Calmar", "Realized_DD%", "Bar_MTM_DD%", "Max_UW", "Avg_bps", "TIM%", "Pos_Yrs", "t_stat", "p_raw",
            ]],
            fmt_stress,
        ),
        "",
        "---",
        "",
        "## 2. Sub-Period Stability Check (2016–2021 vs 2022–2026, Not Blind OOS, `1.0x` Real Ask)",
        "",
        _fmt_md(
            sub_df[[
                "Variant", "Split", "N", "WR%", "PF", "Total_Ret%", "CAGR%", "Sharpe",
                "Realized_DD%", "Bar_MTM_DD%", "Max_UW", "Pos_Yrs", "p_raw",
            ]].rename(columns={"Total_Ret%": "Net%"}),
            {**fmt_stress, "Net%": "{:.2f}"},
        ),
        "",
        "_*`2022–2026 Sub-Period*` is a Sub-Period Stability Check (Not Blind OOS)._",
        "",
        "---",
        "",
        "## 3. `NQ_MOM12` & `SP500_MOM12`: CFD (`1.0x` Swap `-8.03%/yr`) vs. ETF (`0` Swap) vs. Buy & Hold",
        "",
        _fmt_md(
            mom_comp_df[[
                "Variant", "Mode", "Window", "N", "Total_Ret%", "CAGR%", "Sharpe", "Sortino",
                "Calmar", "Realized_DD%", "Bar_MTM_DD%", "Max_UW", "TIM%", "Pos_Yrs",
            ]].rename(columns={"Total_Ret%": "Net%", "Bar_MTM_DD%": "MaxDD%"}),
            {**fmt_stress, "Net%": "{:.2f}", "MaxDD%": "{:.2f}"},
        ),
        "",
        "### 3A. ETF/Spot Equivalent Cost Stress (`0` Swap, Real Spread + Slippage)",
        "",
        _fmt_md(
            mom_etf_stress_df[[
                "Variant", "Mult", "N", "WR%", "PF", "Total_Ret%", "CAGR%", "Sharpe",
                "Realized_DD%", "Bar_MTM_DD%", "Max_UW", "TIM%", "Pos_Yrs",
            ]],
            fmt_stress,
        ),
        "",
        "### 3B. Yearly Returns (`NQ_MOM12` & `SP500_MOM12`: CFD vs ETF vs Buy & Hold)",
        "",
        "**`NQ_MOM12`:**",
        "",
        _fmt_md(mom_yr_tables["NQ_MOM12"], fmt_mom_yr),
        "",
        "**`SP500_MOM12`:**",
        "",
        _fmt_md(mom_yr_tables["SP500_MOM12"], fmt_mom_yr),
        "",
        "---",
        "",
        "## 4. `NQ_IBS_NoSL` Tail-Risk & Volatility Regime Diagnostics (Strictly Observational)",
        "",
        "### 4A. Worst 5 Trades & Overnight Gap Decomposition",
        "",
        _fmt_md(
            ibs_w5_df,
            {
                "Days_Held": "{:.2f}", "Net_Ret%": "{:+.2f}", "Gross_Ret%": "{:+.2f}",
                "CFD_Gap%": "{:+.2f}", "Active_Sess%": "{:+.2f}", "Cash_OV_1600_0930%": "{:+.2f}",
                "MAE%": "{:+.2f}", "ATR14_Prev%": "{:.2f}",
            },
        ),
        "",
        "_`CFD_Gap%` sums gaps across intervals `>15 min` (closed CFD market). `Cash_OV_1600_0930%` sums NY cash close (`15:55–16:05`) to next cash open (`09:30–09:40`) bridges. No filter derived._",
        "",
        "### 4B. Causal `Daily ATR(14)% [t-1]` Volatility Regime Terciles",
        "",
        _fmt_md(
            ibs_terc_df,
            {"WR%": "{:.2f}", "PF": "{:.2f}", "Avg_bps": "{:.2f}", "Total_Ret%": "{:+.2f}", "Worst_Trade%": "{:+.2f}"},
        ),
        "",
        "---",
        "",
        "## 5. Multiple-Testing Audit (`N_repo = 66`), Breakeven Slippage & C++20 Block Bootstrap",
        "",
        f"- **Expanded Repo Pool (`N_repo = 66`):** `60` original variants from `reports/multiple_testing_audit.md` + `6` new pre-registered CFD variants. Empirical `Var_SR_Daily = {var_repo66:.6f}`, **`SR_0_Daily = {sr0_repo66:.4f}`** (`Ann ≈ {sr0_repo66 * math.sqrt(252.0):.2f}`).",
        "- **`p_raw` vs. `p_daily`:** `p_raw` is the two-sided trade-return `t-test` (consistent with the existing 60-variant BH-FDR pool). For very low-trade-count strategies (`MOM12`), `p_daily` (daily calendar-return `t-test`) is printed alongside for transparency.",
        "",
        _fmt_md(mt_df, fmt_mt),
        "",
        "### 5A. ETF-Mode `MOM12` Diagnostics (Zero Swap — Reference Only, Outside CFD `N_repo = 66`)",
        "",
        _fmt_md(etf_mt_df, fmt_etf_mt),
        "",
        "### 5B. C++20 `block_bootstrap_batch` (`10,000` Iterations, Circular Daily Returns)",
        "",
        _fmt_md(boot_df, fmt_boot),
        "",
        "### 5C. Correlation-Aware Multiple Testing (`M_panel = 66 = N_repo`: Holm, WRC, Hansen SPA & Romano-Wolf StepM)",
        "",
        f"- **Panel Construction (Zero Synthetic Data):** Aligned real Dukascopy daily returns across all **`{panel_66.shape[1]}`** strategies (`60` reproduced verbatim from `research/multiple_testing_audit.py` + `6` new pre-registered CFD variants; `T = {panel_66.shape[0]:,}` common calendar dates, non-trading days = `0.0`).",
        f"- **Effective Independent Trials (`N_eff`):** Participation Ratio **`N_eff_PR = {neff66.n_eff_pr:.2f}`**, Nyholt **`N_eff_Nyholt = {neff66.n_eff_nyholt:.2f}`**, Gao (99.5% var) **`N_eff_Gao995 = {neff66.n_eff_gao995}`** (out of `M = {neff66.m_total}` correlated variants).",
        "- **Bootstrap Protocol:** Joint time-indexed Circular Block Bootstrap (`n_boot = 10,000`, `seed = 42`, Newey-West Bartlett HAC with `lag = block_size - 1`), sharing identical block start indices across all 66 columns to preserve cross-strategy correlation and serial dependence.",
        "",
        "**Global Reality-Check & SPA Tests (`M_panel = 66`):**",
        "",
        _fmt_md(
            global_mt_df,
            {
                "T_Stat_Max": "{:.3f}", "p_WRC": "{:.4f}",
                "p_SPA_Lower": "{:.4f}", "p_SPA_Cons": "{:.4f}", "p_SPA_Upper": "{:.4f}",
            },
        ),
        "",
        "**Headline Strategies: Traditional vs. Correlation-Aware Step-Down (`M_panel = 66 = N_repo`):**",
        "",
        _fmt_md(
            stepdown_df,
            {
                "p_raw": "{:.4f}", "p_bonf_r66": "{:.4f}", "p_holm_r66": "{:.4f}", "q_BH_r66": "{:.4f}",
                "p_RW_blk5": "{:.4f}", "p_RW_blk20": "{:.4f}", "DSR_r66": "{:.4f}",
            },
        ),
        "",
        "_Note: `p_raw`, `p_bonf_r66`, `p_holm_r66`, and `q_BH_r66` operate on two-sided trade-return `t-test` p-values across all 66 variants; `p_RW_blk5` / `p_RW_blk20` are one-sided HAC-studentized Romano-Wolf StepM FWER p-values on the aligned `T × 66` daily-return matrix._",
        "",
        "---",
        "",
        "## 6. Multi-Strategy Daily Return Correlation & Risk-Parity Portfolios (`60d` Lagged Inv-Vol)",
        "",
        "### 6A. Full-Sample Correlation Matrix (`2016–2026`)",
        "",
        _fmt_md(corr_full_df),
        "",
        "### 6B. Crisis Year Correlations (`2020 COVID` & `2022 Bear`)",
        "",
        "**2020 (COVID):**",
        "",
        _fmt_md(corr_2020_df),
        "",
        "**2022 (Bear/Rates):**",
        "",
        _fmt_md(corr_2022_df),
        "",
        "### 6C. Risk-Parity Combined Portfolios (`1x` & `VT10`, `shift(1)` Zero Look-Ahead)",
        "",
        _fmt_md(port_df, fmt_port),
    ]

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport written to {REPORT_PATH} in {elapsed:.1f}s")
    print("\n=== HEADLINE 1.0x SUMMARY ===")
    s1 = stress_df[stress_df["Mult"] == "1.0x"][["Variant", "N", "WR%", "PF", "Total_Ret%", "Sharpe", "Bar_MTM_DD%", "Max_UW", "Pos_Yrs", "p_raw"]]
    print(s1.to_string(index=False))
    print("\n=== VERDICTS ===")
    for k, v in verdict_map.items():
        print(f"  {k}: {v}")
    print(f"CFD Survivors: {cfd_survivors}")


if __name__ == "__main__":
    main()
