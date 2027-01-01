"""Out-of-Asset IBS validation study: SP500_IBS & DAX_IBS + M=70 multiple testing.

Tests zero-parameter-change generalization of NQ_IBS_NoSL / NQ_IBS_SL_2xATR14 to:
  1. SP500_IBS_NoSL        (USA500IDXUSD, America/New_York 15:55)
  2. SP500_IBS_SL_2xATR14  (USA500IDXUSD, America/New_York 15:55, 2x Daily ATR14)
  3. DAX_IBS_NoSL          (DEUIDXEUR,    Europe/Berlin    17:25)
  4. DAX_IBS_SL_2xATR14    (DEUIDXEUR,    Europe/Berlin    17:25, 2x Daily ATR14)

Writes: reports/ibs_cross_asset_report.md
Does NOT modify cpp/, pine/, engine/, README.md, or any strategy parameters.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics.metrics import (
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
from data.loader import dataframe_to_arrays, load_m1_parquet
from engine.costs import InstrumentCostSpec, get_cost_spec
from engine.simulator import HAS_CPP_BACKEND, SimulationResult, _cpp_sim, run_simulation
from engine.timezone import DEFAULT_SERVER_TZ, ServerTimeArrays, utc_ns_to_server_components
from research.multiple_testing_audit import run_full_60_variant_audit
from strategies.atr_candle_breakout import generate_signals as atr_bo_signals
from strategies.base import SignalArrays
from strategies.failed_break_retest import generate_signals as fbr_signals
from strategies.ibs_mean_reversion import (
    compute_causal_daily_atr,
    generate_signals as ibs_signals,
)
from strategies.momentum_12m import generate_signals as mom12_signals

DATA_DIR = ROOT / "data" / "parquet"
REPORT_PATH = ROOT / "reports" / "ibs_cross_asset_report.md"

SPLIT_2022_NS = int(
    pd.Timestamp("2022-01-01 00:00:00", tz="UTC").as_unit("ns").value
)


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


def _pos_years_str(daily_returns: pd.Series) -> str:
    if daily_returns.empty:
        return "0/0"
    yr_ret = (1.0 + daily_returns).groupby(daily_returns.index.year).prod() - 1.0
    return f"{int((yr_ret > 0.0).sum())}/{len(yr_ret)}"


def _sim_metrics_row(
    label: str,
    sim: SimulationResult,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    m = compute_metrics(
        sim.trades,
        sim.daily_returns,
        bar_max_drawdown=sim.bar_max_drawdown,
    )
    uw_days, uw_unrec = compute_max_underwater_duration(sim.daily_equity)
    avg_bps = float(np.mean(sim.trades["net_return"]) * 10_000.0) if len(sim.trades) > 0 else 0.0
    row: dict[str, Any] = {
        "Variant": label,
        "N": int(m.total_trades),
        "WR%": m.win_rate * 100.0,
        "PF": m.profit_factor,
        "Net%": m.total_return * 100.0,
        "CAGR%": m.cagr * 100.0,
        "Sharpe": m.sharpe,
        "Bar_MTM_DD%": m.bar_max_drawdown * 100.0,
        "Max_UW": format_underwater_days(uw_days, uw_unrec),
        "Avg_bps": avg_bps,
        "Pos_Yrs": _pos_years_str(sim.daily_returns),
        "p_raw": m.p_value,
    }
    if extra:
        row.update(extra)
    return row


def _check_close_bar_coverage(
    symbol: str,
    arr: dict[str, np.ndarray],
    session_tz: str,
    check_hour: int,
    check_minute: int,
) -> list[dict[str, Any]]:
    st = utc_ns_to_server_components(arr["timestamps_ns"], tz_name=session_tz)
    d_id = st.server_date_id
    wd = st.weekday
    mod = st.minute_of_day
    n = d_id.shape[0]
    chg = np.empty(n, dtype=np.bool_)
    chg[0] = True
    if n > 1:
        chg[1:] = d_id[1:] != d_id[:-1]
    ds = np.flatnonzero(chg)
    de = np.empty_like(ds)
    de[:-1] = ds[1:] - 1
    de[-1] = n - 1

    cmod = check_hour * 60 + check_minute
    w0 = max(0, cmod - 5)
    years = d_id[ds] // 10000
    rows = []
    for lbl, ymask in [
        ("2016–2017", years <= 2017),
        ("2018–2026", years >= 2018),
        ("All (2016–2026)", np.ones(ds.shape[0], dtype=np.bool_)),
    ]:
        idxs = np.flatnonzero(ymask & (wd[ds] < 5))
        hit_win = 0
        hit_exact = 0
        next_same_day = 0
        skipped_dates: list[str] = []
        for d in idxs:
            s_i, e_i = int(ds[d]), int(de[d])
            dm = mod[s_i : e_i + 1]
            h = np.flatnonzero((dm >= w0) & (dm <= cmod))
            if h.size > 0:
                hit_win += 1
                ci = s_i + int(h[-1])
                if int(dm[int(h[-1])]) == cmod:
                    hit_exact += 1
                if ci + 1 < n and d_id[ci + 1] == d_id[ci]:
                    next_same_day += 1
            else:
                skipped_dates.append(str(int(d_id[s_i])))
        rows.append(
            {
                "Symbol": symbol,
                "Session_Close": f"{check_hour:02d}:{check_minute:02d} {session_tz}",
                "Period": lbl,
                "Weekdays": int(idxs.size),
                "Covered_Win": int(hit_win),
                "Coverage%": hit_win / max(int(idxs.size), 1) * 100.0,
                "Exact_Bar": int(hit_exact),
                "Next_Same_Day": int(next_same_day),
                "Skipped": int(idxs.size) - hit_win,
                "Sample_Skipped": ", ".join(skipped_dates[:4]) if skipped_dates else "—",
            }
        )
    return rows


def _build_ibs_tail_diagnostics(
    arr: dict[str, np.ndarray],
    sim: SimulationResult,
    session_tz: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Worst-5 trades gap decomposition & causal Daily ATR(14)% [t-1] terciles (observational)."""
    ts_ns = arr["timestamps_ns"]
    o = arr["open"]
    c = arr["close"]
    sess_t = utc_ns_to_server_components(ts_ns, tz_name=session_tz)
    d_starts, _d_ends, day_atr_shifted, _d_wd = compute_causal_daily_atr(arr, sess_t, atr_days=14)
    bar_day_idx = np.searchsorted(d_starts, np.arange(ts_ns.shape[0]), side="right") - 1

    tr = sim.trades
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
        e_loc = pd.Timestamp(int(t["entry_time_ns"]), unit="ns", tz="UTC").tz_convert(session_tz)
        x_loc = pd.Timestamp(int(t["exit_time_ns"]), unit="ns", tz="UTC").tz_convert(session_tz)
        gross_pct = float(t["gross_return"] * 100.0)
        net_pct = float(t["net_return"] * 100.0)
        mae_pct = float(t["mae"] * 100.0)
        days_held = float((int(t["exit_time_ns"]) - int(t["entry_time_ns"])) / (86400.0 * 1e9))

        dt_min = np.diff(ts_ns[i0 : i1 + 1]) / 60e9
        gap_idxs = np.flatnonzero(dt_min > 15.0)
        cfd_gap_pts = float(sum(o[i0 + int(g) + 1] - c[i0 + int(g)] for g in gap_idxs))
        cfd_gap_pct = (cfd_gap_pts / raw_e) * 100.0
        active_sess_pct = gross_pct - cfd_gap_pct

        w5_rows.append(
            {
                "Rank": rank,
                "Entry_Local": e_loc.strftime("%Y-%m-%d %H:%M"),
                "Exit_Local": x_loc.strftime("%Y-%m-%d %H:%M"),
                "Days_Held": days_held,
                "Net_Ret%": net_pct,
                "Gross_Ret%": gross_pct,
                "CFD_Gap%": cfd_gap_pct,
                "Active_Sess%": active_sess_pct,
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
                "Net%": tot_ret,
                "Worst_Trade%": float(rets.min() * 100.0),
            }
        )
    return pd.DataFrame(w5_rows), pd.DataFrame(terc_rows)


def _lagged_inv_vol_rp_series(sleeves: dict[str, pd.Series], vol_window: int = 60) -> pd.Series:
    """Strictly lagged 60-day rolling inverse-volatility Risk-Parity daily return series."""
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
    return (w * aligned).sum(axis=1)


def _evaluate_port_series(label: str, split_lbl: str, port_r: pd.Series) -> dict[str, Any]:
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
    }


def _assert_data_integrity(sym: str, df: pd.DataFrame) -> None:
    for col in ("ask_open", "ask_high", "ask_low", "ask_close"):
        assert col in df.columns, f"{sym}: missing {col}"
        assert int(df[col].isna().sum()) == 0, f"{sym}: NaN in {col}"
    crossed = (
        (df["ask_open"] < df["open"])
        | (df["ask_high"] < df["high"])
        | (df["ask_low"] < df["low"])
        | (df["ask_close"] < df["close"])
    )
    assert int(crossed.sum()) == 0, f"{sym}: crossed quotes detected ({int(crossed.sum())})"


def main() -> None:
    t0 = time.perf_counter()
    assert HAS_CPP_BACKEND and _cpp_sim is not None, "C++20 backend required!"
    print("=== IBS Out-of-Asset Validation Study (SP500_IBS & DAX_IBS, M=70, C++20) ===")

    datasets: dict[str, tuple[dict[str, np.ndarray], ServerTimeArrays, InstrumentCostSpec, int]] = {}
    for sym in ("USATECHIDXUSD", "USA500IDXUSD", "DEUIDXEUR", "XAUUSD", "USDJPY"):
        df = load_m1_parquet(DATA_DIR / f"{sym}_M1.parquet")
        _assert_data_integrity(sym, df)
        arr = dataframe_to_arrays(df)
        st = utc_ns_to_server_components(arr["timestamps_ns"], tz_name=DEFAULT_SERVER_TZ)
        cost = get_cost_spec(sym)
        split_idx = int(np.searchsorted(arr["timestamps_ns"], SPLIT_2022_NS, side="left"))
        datasets[sym] = (arr, st, cost, split_idx)
        print(f"Loaded {sym}: {len(df):,} bars | 0 missing/crossed Ask")

    nq_arr, nq_st, nq_cost, nq_split = datasets["USATECHIDXUSD"]
    spx_arr, spx_st, spx_cost, spx_split = datasets["USA500IDXUSD"]
    dax_arr, dax_st, dax_cost, dax_split = datasets["DEUIDXEUR"]
    xau_arr, xau_st, xau_cost, _ = datasets["XAUUSD"]
    jpy_arr, jpy_st, jpy_cost, _ = datasets["USDJPY"]

    # ── Section 0: Session Close Bar Coverage Audit ─────────────────────────
    print("Section 0: Auditing session close bar coverage...")
    cov_rows: list[dict[str, Any]] = []
    cov_rows.extend(_check_close_bar_coverage("DEUIDXEUR", dax_arr, "Europe/Berlin", 17, 25))
    cov_rows.extend(_check_close_bar_coverage("USA500IDXUSD", spx_arr, "America/New_York", 15, 55))
    cov_rows.extend(_check_close_bar_coverage("USATECHIDXUSD", nq_arr, "America/New_York", 15, 55))
    cov_df = pd.DataFrame(cov_rows)

    # ── Frozen Signals (Zero Parameter Changes, Zero Post-Hoc Filters) ──────
    ibs_specs = [
        ("NQ_IBS_NoSL", "USATECHIDXUSD", "America/New_York", "15:55", None),
        ("NQ_IBS_SL_2xATR14", "USATECHIDXUSD", "America/New_York", "15:55", 2.0),
        ("SP500_IBS_NoSL", "USA500IDXUSD", "America/New_York", "15:55", None),
        ("SP500_IBS_SL_2xATR14", "USA500IDXUSD", "America/New_York", "15:55", 2.0),
        ("DAX_IBS_NoSL", "DEUIDXEUR", "Europe/Berlin", "17:25", None),
        ("DAX_IBS_SL_2xATR14", "DEUIDXEUR", "Europe/Berlin", "17:25", 2.0),
    ]
    ibs_signals_map: dict[str, SignalArrays] = {}
    for name, sym, sess_tz, close_str, sl_mult in ibs_specs:
        arr = datasets[sym][0]
        ibs_signals_map[name] = ibs_signals(
            arr,
            session_tz=sess_tz,
            close_time=close_str,
            sl_atr_mult=sl_mult,
            atr_days=14,
        )

    # Also build remaining 4 existing public expansion variants for exact M=70 panel
    other4_specs = [
        ("XAU_ATR_BO", "XAUUSD", atr_bo_signals(xau_arr)),
        ("NQ_MOM12", "USATECHIDXUSD", mom12_signals(nq_arr)),
        ("SP500_MOM12", "USA500IDXUSD", mom12_signals(spx_arr)),
        ("SP500_4H_FBR", "USA500IDXUSD", fbr_signals(spx_arr)),
    ]

    # ── Section 1: Standalone Out-of-Asset Performance & Cost Stress ────────
    print("Section 1: Running standalone IBS cost stress, sub-periods, BE slip & 10k bootstrap...")
    target_5 = [
        ("NQ_IBS_NoSL (Ref)", "NQ_IBS_NoSL", "USATECHIDXUSD"),
        ("SP500_IBS_NoSL", "SP500_IBS_NoSL", "USA500IDXUSD"),
        ("SP500_IBS_SL_2xATR14", "SP500_IBS_SL_2xATR14", "USA500IDXUSD"),
        ("DAX_IBS_NoSL", "DAX_IBS_NoSL", "DEUIDXEUR"),
        ("DAX_IBS_SL_2xATR14", "DAX_IBS_SL_2xATR14", "DEUIDXEUR"),
    ]

    full_sims_1x: dict[str, SimulationResult] = {}
    for name, sym, _tz, _cl, _sl in ibs_specs:
        arr, st, cost, _ = datasets[sym]
        full_sims_1x[name] = run_simulation(arr, st, ibs_signals_map[name], cost, cost_multiplier=1.0, backend="cpp")

    # Sanity lock: verify NQ reference matches prior baseline exactly
    assert len(full_sims_1x["NQ_IBS_NoSL"].trades) == 219, "NQ_IBS_NoSL trade count drift!"
    assert len(full_sims_1x["NQ_IBS_SL_2xATR14"].trades) == 223, "NQ_IBS_SL_2xATR14 trade count drift!"

    summary_1x_rows = []
    stress_rows = []
    sub_rows = []
    for disp, key, sym in target_5:
        arr, st, cost, sp_idx = datasets[sym]
        sig = ibs_signals_map[key]
        sim_1x = full_sims_1x[key]
        n_tot = len(arr["close"])

        # Breakeven slippage & 10k C++20 circular block bootstrap
        be = compute_breakeven_slippage(arr, st, sig, cost, cost_multiplier=1.0)
        d_arr = np.ascontiguousarray(sim_1x.daily_returns.to_numpy(), dtype=np.float64)
        dd5, r5 = _cpp_sim.block_bootstrap_batch(d_arr, n_iterations=10000, block_size=5, seed=42, circular=True, num_threads=0)
        dd20, r20 = _cpp_sim.block_bootstrap_batch(d_arr, n_iterations=10000, block_size=20, seed=42, circular=True, num_threads=0)

        summary_1x_rows.append(
            _sim_metrics_row(
                disp,
                sim_1x,
                {
                    "BE_Side_bps": be.be_slip_side_bps,
                    "BE_RT_bps": be.be_slip_rt_bps,
                    "Blk5_P95_DD%": float(np.percentile(dd5, 95.0) * 100.0),
                    "Blk5_PLoss%": float((r5 < 0.0).mean() * 100.0),
                    "Blk20_P95_DD%": float(np.percentile(dd20, 95.0) * 100.0),
                    "Blk20_PLoss%": float((r20 < 0.0).mean() * 100.0),
                },
            )
        )

        # Cost stress (0.0x / 1.0x / 1.5x / 2.0x)
        for mult in (0.0, 1.0, 1.5, 2.0):
            sm = sim_1x if mult == 1.0 else run_simulation(arr, st, sig, cost, cost_multiplier=mult, backend="cpp")
            stress_rows.append(_sim_metrics_row(disp, sm, {"Mult": f"{mult:.1f}x"}))

        # Sub-period stability (Not Blind OOS)
        for s_lbl, i0, i1 in [
            ("2016–2021 Sub-Period", 0, sp_idx),
            ("2022–2026 Sub-Period*", sp_idx, n_tot),
            ("Full (2016–2026)", 0, n_tot),
        ]:
            a_s, st_s, sig_s = _slice_inputs(arr, st, sig, i0, i1)
            ss = run_simulation(a_s, st_s, sig_s, cost, cost_multiplier=1.0, backend="cpp")
            sub_rows.append(_sim_metrics_row(disp, ss, {"Split": s_lbl}))

    summary_1x_df = pd.DataFrame(summary_1x_rows)
    stress_df = pd.DataFrame(stress_rows)
    sub_df = pd.DataFrame(sub_rows)

    # ── Section 2: Tail-Risk & Volatility Regime Diagnostics ────────────────
    print("Section 2: Computing SP500_IBS_NoSL & DAX_IBS_NoSL tail-risk diagnostics...")
    spx_w5_df, spx_terc_df = _build_ibs_tail_diagnostics(spx_arr, full_sims_1x["SP500_IBS_NoSL"], "America/New_York")
    dax_w5_df, dax_terc_df = _build_ibs_tail_diagnostics(dax_arr, full_sims_1x["DAX_IBS_NoSL"], "Europe/Berlin")

    # ── Section 3: Correlation-Aware Multiple Testing (Real T x 70 Panel) ───
    print("Section 3: Building real T x 70 panel (Holm, N_eff, WRC, Hansen SPA, Romano-Wolf StepM)...")
    mt60 = run_full_60_variant_audit(
        dax_arr, dax_st, xau_arr, xau_st, jpy_arr, jpy_st, return_daily_returns=True
    )
    pool60_df = mt60["pool_df"]
    ret60_map: dict[str, pd.Series] = mt60["daily_returns"]
    assert len(pool60_df) == 60 and len(ret60_map) == 60

    panel_series: dict[str, pd.Series] = {v: ret60_map[v] for v in pool60_df["Variant"]}
    panel_names: list[str] = list(pool60_df["Variant"])
    p_raw_list: list[float] = list(pool60_df["p_raw"].to_numpy(dtype=np.float64))
    sr_list: list[float] = list(pool60_df["SR_Daily"].to_numpy(dtype=np.float64))

    # Add existing 6 expansion variants in fixed order
    existing_exp_map: dict[str, tuple[SimulationResult, float, float]] = {}
    for nm in ("NQ_IBS_NoSL", "NQ_IBS_SL_2xATR14"):
        sim = full_sims_1x[nm]
        m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
        sr_d, _, _, _ = compute_return_moments(sim.daily_returns.to_numpy())
        existing_exp_map[nm] = (sim, m.p_value, sr_d)

    for nm, sym, sig in other4_specs:
        arr, st, cost, _ = datasets[sym]
        sim = run_simulation(arr, st, sig, cost, cost_multiplier=1.0, backend="cpp")
        m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
        sr_d, _, _, _ = compute_return_moments(sim.daily_returns.to_numpy())
        existing_exp_map[nm] = (sim, m.p_value, sr_d)

    for nm in ("NQ_IBS_NoSL", "NQ_IBS_SL_2xATR14", "XAU_ATR_BO", "NQ_MOM12", "SP500_MOM12", "SP500_4H_FBR"):
        sim, pr, srd = existing_exp_map[nm]
        panel_names.append(nm)
        panel_series[nm] = sim.daily_returns
        p_raw_list.append(pr)
        sr_list.append(srd)

    # Add 4 new pre-registered Out-of-Asset IBS variants (66 -> 70)
    new4_names = ("SP500_IBS_NoSL", "SP500_IBS_SL_2xATR14", "DAX_IBS_NoSL", "DAX_IBS_SL_2xATR14")
    for nm in new4_names:
        sim = full_sims_1x[nm]
        m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
        sr_d, _, _, _ = compute_return_moments(sim.daily_returns.to_numpy())
        panel_names.append(nm)
        panel_series[nm] = sim.daily_returns
        p_raw_list.append(m.p_value)
        sr_list.append(sr_d)

    panel_70 = pd.DataFrame(panel_series).sort_index().fillna(0.0)[panel_names]
    assert panel_70.shape[1] == 70, f"Expected 70 columns, got {panel_70.shape[1]}"

    p_panel70 = np.asarray(p_raw_list, dtype=np.float64)
    sr_panel70 = np.asarray(sr_list, dtype=np.float64)
    var_panel70 = float(np.var(sr_panel70, ddof=1))
    sr0_panel70 = compute_expected_max_sr(70, var_panel70)

    p_bonf70 = np.array([bonferroni_adjust(float(p), 70) for p in p_panel70], dtype=np.float64)
    p_holm70 = holm_bonferroni_adjust(p_panel70)
    q_bh70 = benjamini_hochberg_fdr(p_panel70)

    neff70 = effective_independent_trials(panel_70)
    global_mt_rows = []
    rw_by_bsz: dict[int, np.ndarray] = {}
    for bsz in (5, 20):
        wrc_r = whites_reality_check(panel_70, block_size=bsz, n_boot=10000, studentized=True, seed=42)
        spa_r = hansens_spa_test(panel_70, block_size=bsz, n_boot=10000, seed=42)
        rw_r = romano_wolf_stepdown(panel_70, block_size=bsz, n_boot=10000, seed=42)
        rw_by_bsz[bsz] = rw_r.p_values
        global_mt_rows.append(
            {
                "Block_Size": bsz,
                "M_Panel": panel_70.shape[1],
                "T_Days": panel_70.shape[0],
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

    # Individual 7-strategy comparison table + IBS-family (N=6) disclosure
    focus_7 = [
        "NQ_IBS_NoSL",
        "DAX_NoSL",
        "SP500_IBS_NoSL",
        "DAX_IBS_NoSL",
        "NQ_IBS_SL_2xATR14",
        "SP500_IBS_SL_2xATR14",
        "DAX_IBS_SL_2xATR14",
    ]
    ibs6_names = [
        "NQ_IBS_NoSL",
        "NQ_IBS_SL_2xATR14",
        "SP500_IBS_NoSL",
        "SP500_IBS_SL_2xATR14",
        "DAX_IBS_NoSL",
        "DAX_IBS_SL_2xATR14",
    ]
    ibs6_idx = [panel_names.index(n) for n in ibs6_names]
    var_ibs6 = float(np.var(sr_panel70[ibs6_idx], ddof=1))

    focus_rows = []
    rw_pass_ibs: list[str] = []
    for name in focus_7:
        idx = panel_names.index(name)
        s_arr = panel_70[name].to_numpy(dtype=np.float64)
        sr_h, sk_h, kp_h, t_h = compute_return_moments(s_arr)
        ann_sh = sr_h * math.sqrt(252.0)
        dsr_h = compute_dsr_from_stats(sr_h, t_h, sk_h, kp_h, n_trials=70, var_sr=var_panel70).dsr
        p_rw5 = float(rw_by_bsz[5][idx])
        p_rw20 = float(rw_by_bsz[20][idx])
        if name in ibs6_names and p_rw5 < 0.05 and p_rw20 < 0.05:
            rw_pass_ibs.append(name)
        p_bf_fam = bonferroni_adjust(float(p_panel70[idx]), 6) if name in ibs6_names else bonferroni_adjust(float(p_panel70[idx]), 13)
        dsr_fam = (
            compute_dsr_from_stats(sr_h, t_h, sk_h, kp_h, n_trials=6, var_sr=var_ibs6).dsr
            if name in ibs6_names
            else compute_dsr_from_stats(sr_h, t_h, sk_h, kp_h, n_trials=13, var_sr=float(np.var(sr_panel70[:13], ddof=1))).dsr
        )
        focus_rows.append(
            {
                "Strategy": name,
                "Sharpe": ann_sh,
                "p_raw": float(p_panel70[idx]),
                "p_bonf_r70": float(p_bonf70[idx]),
                "p_holm_r70": float(p_holm70[idx]),
                "q_BH_r70": float(q_bh70[idx]),
                "p_RW_blk5": p_rw5,
                "p_RW_blk20": p_rw20,
                "DSR_r70": float(dsr_h),
                "p_bonf_fam": p_bf_fam,
                "DSR_fam": float(dsr_fam),
            }
        )
    focus_df = pd.DataFrame(focus_rows)

    # ── Section 4: Correlations & Extended Risk-Parity Portfolios ───────────
    print("Section 4: Computing correlation matrices & Risk-Parity portfolios...")
    corr_cols = ["DAX_NoSL", "NQ_IBS_NoSL", "SP500_IBS_NoSL", "DAX_IBS_NoSL"]
    ret_map_port = {
        "DAX_NoSL": panel_70["DAX_NoSL"],
        "NQ_IBS_NoSL": panel_70["NQ_IBS_NoSL"],
        "SP500_IBS_NoSL": panel_70["SP500_IBS_NoSL"],
        "DAX_IBS_NoSL": panel_70["DAX_IBS_NoSL"],
        "NQ_IBS_SL_2xATR14": panel_70["NQ_IBS_SL_2xATR14"],
        "SP500_IBS_SL_2xATR14": panel_70["SP500_IBS_SL_2xATR14"],
        "DAX_IBS_SL_2xATR14": panel_70["DAX_IBS_SL_2xATR14"],
    }
    corr_df_base = pd.DataFrame({c: ret_map_port[c] for c in corr_cols}).sort_index().fillna(0.0)
    corr_full = corr_df_base.corr().round(3).reset_index().rename(columns={"index": "Strategy"})
    corr_2020 = corr_df_base.loc[corr_df_base.index.year == 2020].corr().fillna(0.0).round(3).reset_index().rename(columns={"index": "Strategy"})
    corr_2022 = corr_df_base.loc[corr_df_base.index.year == 2022].corr().fillna(0.0).round(3).reset_index().rename(columns={"index": "Strategy"})

    def _build_port_set(index_mask: np.ndarray | None, split_lbl: str) -> list[dict[str, Any]]:
        def _sl(s: pd.Series) -> pd.Series:
            return s if index_mask is None else s.loc[index_mask]

        rows_out = []
        # 1. DAX + NQ_IBS_NoSL (champion ref)
        r1 = _lagged_inv_vol_rp_series({"DAX_NoSL": _sl(ret_map_port["DAX_NoSL"]), "NQ_IBS_NoSL": _sl(ret_map_port["NQ_IBS_NoSL"])})
        rows_out.append(_evaluate_port_series("DAX+NQ_IBS_NoSL_RP_1x", split_lbl, r1))

        # 2. DAX + SP500_IBS_NoSL
        r2 = _lagged_inv_vol_rp_series({"DAX_NoSL": _sl(ret_map_port["DAX_NoSL"]), "SP500_IBS_NoSL": _sl(ret_map_port["SP500_IBS_NoSL"])})
        rows_out.append(_evaluate_port_series("DAX+SP500_IBS_NoSL_RP_1x", split_lbl, r2))

        # 3. DAX + NQ_IBS + SP500_IBS (3-sleeve flat RP)
        r3 = _lagged_inv_vol_rp_series({
            "DAX_NoSL": _sl(ret_map_port["DAX_NoSL"]),
            "NQ_IBS_NoSL": _sl(ret_map_port["NQ_IBS_NoSL"]),
            "SP500_IBS_NoSL": _sl(ret_map_port["SP500_IBS_NoSL"]),
        })
        rows_out.append(_evaluate_port_series("DAX+NQ_IBS+SP500_IBS_FlatRP_1x", split_lbl, r3))

        # 4. Hierarchical Grouped RP: DAX (50% risk) + US_IBS_Sleeve=(NQ+SP500 IBS RP) (50% risk)
        us_ibs_sleeve = _lagged_inv_vol_rp_series({
            "NQ_IBS_NoSL": _sl(ret_map_port["NQ_IBS_NoSL"]),
            "SP500_IBS_NoSL": _sl(ret_map_port["SP500_IBS_NoSL"]),
        })
        r4 = _lagged_inv_vol_rp_series({
            "DAX_NoSL": _sl(ret_map_port["DAX_NoSL"]),
            "US_IBS_Sleeve": us_ibs_sleeve,
        })
        rows_out.append(_evaluate_port_series("DAX+(NQ+SP500_IBS)_GroupedRP_1x", split_lbl, r4))

        # 5. All IBS survivors (p_RW_blk5 < 0.05 AND p_RW_blk20 < 0.05) + DAX_NoSL
        surv_sleeves: dict[str, pd.Series] = {"DAX_NoSL": _sl(ret_map_port["DAX_NoSL"])}
        for nm in rw_pass_ibs:
            surv_sleeves[nm] = _sl(ret_map_port[nm])
        r5 = _lagged_inv_vol_rp_series(surv_sleeves)
        rows_out.append(_evaluate_port_series("All_IBS_Survivors+DAX_RP_1x", split_lbl, r5))
        return rows_out

    port_rows = []
    port_rows.extend(_build_port_set(None, "Full (2016–2026)"))
    port_rows.extend(_build_port_set(panel_70.index.year <= 2021, "2016–2021 Sub-Period"))
    port_rows.extend(_build_port_set(panel_70.index.year >= 2022, "2022–2026 Sub-Period*"))
    port_df = pd.DataFrame(port_rows)

    # ── Render Markdown Report ──────────────────────────────────────────────
    elapsed = time.perf_counter() - t0
    fmt_sum = {
        "WR%": "{:.2f}", "PF": "{:.2f}", "Net%": "{:.2f}", "CAGR%": "{:.2f}",
        "Sharpe": "{:.2f}", "Bar_MTM_DD%": "{:.2f}", "Avg_bps": "{:.2f}", "p_raw": "{:.4f}",
        "BE_Side_bps": "{:.2f}", "BE_RT_bps": "{:.2f}",
        "Blk5_P95_DD%": "{:.2f}", "Blk5_PLoss%": "{:.2f}",
        "Blk20_P95_DD%": "{:.2f}", "Blk20_PLoss%": "{:.2f}",
    }
    fmt_cov = {"Coverage%": "{:.2f}"}
    fmt_w5 = {
        "Days_Held": "{:.2f}", "Net_Ret%": "{:+.2f}", "Gross_Ret%": "{:+.2f}",
        "CFD_Gap%": "{:+.2f}", "Active_Sess%": "{:+.2f}", "MAE%": "{:+.2f}", "ATR14_Prev%": "{:.2f}",
    }
    fmt_terc = {"WR%": "{:.2f}", "PF": "{:.2f}", "Avg_bps": "{:.2f}", "Net%": "{:+.2f}", "Worst_Trade%": "{:+.2f}"}
    fmt_mt = {
        "Sharpe": "{:.2f}", "p_raw": "{:.4f}", "p_bonf_r70": "{:.4f}", "p_holm_r70": "{:.4f}",
        "q_BH_r70": "{:.4f}", "p_RW_blk5": "{:.4f}", "p_RW_blk20": "{:.4f}", "DSR_r70": "{:.4f}",
        "p_bonf_fam": "{:.4f}", "DSR_fam": "{:.4f}",
    }
    fmt_glob = {
        "T_Stat_Max": "{:.3f}", "p_WRC": "{:.4f}",
        "p_SPA_Lower": "{:.4f}", "p_SPA_Cons": "{:.4f}", "p_SPA_Upper": "{:.4f}",
    }
    fmt_port = {
        "Net%": "{:.2f}", "CAGR%": "{:.2f}", "Sharpe": "{:.2f}", "Sortino": "{:.2f}", "Calmar": "{:.2f}",
        "MaxDD%": "{:.2f}", "Blk5_P95_DD%": "{:.2f}", "Blk20_P95_DD%": "{:.2f}", "Worst_Day%": "{:.2f}",
    }

    lines: list[str] = [
        "# IBS Out-of-Asset Validation — `SP500_IBS` & `DAX_IBS` (2016–2026, `M = 70`)",
        "",
        "- **Branch:** `feat/ibs-out-of-asset-validation` (uncommitted pending review; `README.md` untouched)",
        f"- **Engine:** Production C++20 side-aware kernel (`HAS_CPP_BACKEND = {HAS_CPP_BACKEND}`), zero-look-ahead Bid-side signals, `Europe/Athens` rollover/swap clock, `runtime = {elapsed:.1f}s`.",
        "- **Zero Parameter Changes:** Frozen IBS thresholds (`entry < 0.10`, `exit > 0.50`, `[close - 5m, close]` window, next-bar execution, optional `2.0 * daily ATR(14)` `shift(1)` SL). No regime/day/volatility filters added.",
        "- **Pre-Registered New Variants (`N_repo: 66 → 70`):** `SP500_IBS_NoSL` / `SP500_IBS_SL_2xATR14` (`USA500IDXUSD`, `15:55 America/New_York`) and `DAX_IBS_NoSL` / `DAX_IBS_SL_2xATR14` (`DEUIDXEUR`, `17:25 Europe/Berlin`).",
        f"- **IBS Survivors Passing Both Romano-Wolf (`p_RW_blk5 < 0.05` & `p_RW_blk20 < 0.05`):** `{rw_pass_ibs}`.",
        "",
        "---",
        "",
        "## 0. Session Close Bar Coverage Audit (Zero `ffill`/`bfill`)",
        "",
        _fmt_md(cov_df, fmt_cov),
        "",
        "---",
        "",
        "## 1. Standalone Out-of-Asset Performance, Sub-Period Stability & Cost Stress",
        "",
        "### 1A. Full-Sample `1.0x` Real Ask Summary (with Breakeven Slippage & C++20 10k Circular Block Bootstrap)",
        "",
        _fmt_md(
            summary_1x_df[[
                "Variant", "N", "WR%", "PF", "Net%", "CAGR%", "Sharpe", "Bar_MTM_DD%", "Max_UW",
                "Pos_Yrs", "BE_Side_bps", "BE_RT_bps", "Blk5_P95_DD%", "Blk5_PLoss%",
                "Blk20_P95_DD%", "Blk20_PLoss%", "p_raw",
            ]],
            fmt_sum,
        ),
        "",
        "### 1B. Cost Stress (`0.0x / 1.0x / 1.5x / 2.0x` Real Ask)",
        "",
        _fmt_md(
            stress_df[[
                "Variant", "Mult", "N", "WR%", "PF", "Net%", "CAGR%", "Sharpe",
                "Bar_MTM_DD%", "Max_UW", "Avg_bps", "Pos_Yrs", "p_raw",
            ]],
            fmt_sum,
        ),
        "",
        "### 1C. Sub-Period Stability Check (`2016–2021` vs `2022–2026*`, Not Blind OOS, `1.0x` Real Ask)",
        "",
        _fmt_md(
            sub_df[[
                "Variant", "Split", "N", "WR%", "PF", "Net%", "CAGR%", "Sharpe",
                "Bar_MTM_DD%", "Max_UW", "Avg_bps", "Pos_Yrs", "p_raw",
            ]],
            fmt_sum,
        ),
        "",
        "_*`2022–2026 Sub-Period*` is a Sub-Period Stability Check (Not Blind OOS)._",
        "",
        "---",
        "",
        "## 2. Tail-Risk & Volatility Regime Diagnostics (Strictly Observational — No Filters)",
        "",
        "### 2A. `SP500_IBS_NoSL` — Worst 5 Trades & Gap Decomposition (`America/New_York`)",
        "",
        _fmt_md(spx_w5_df, fmt_w5),
        "",
        "### 2B. `SP500_IBS_NoSL` — Causal `Daily ATR(14)% [t-1]` Terciles",
        "",
        _fmt_md(spx_terc_df, fmt_terc),
        "",
        "### 2C. `DAX_IBS_NoSL` — Worst 5 Trades & Gap Decomposition (`Europe/Berlin`)",
        "",
        _fmt_md(dax_w5_df, fmt_w5),
        "",
        "### 2D. `DAX_IBS_NoSL` — Causal `Daily ATR(14)% [t-1]` Terciles",
        "",
        _fmt_md(dax_terc_df, fmt_terc),
        "",
        "---",
        "",
        "## 3. Correlation-Aware Multiple Testing (`M_panel = 70 = 66 + 4`, `B = 10,000`, `seed = 42`)",
        "",
        f"- **Panel:** `T = {panel_70.shape[0]:,} × M = {panel_70.shape[1]}` real Dukascopy daily returns (`0.0` on non-trading days, zero synthetic data).",
        f"- **Empirical Sharpe Variance & Expected Max (`N = 70`):** `Var_SR_Daily = {var_panel70:.6f}`, `SR_0_Daily = {sr0_panel70:.4f}` (`Ann ≈ {sr0_panel70 * math.sqrt(252.0):.2f}`).",
        f"- **Effective Independent Trials (`N_eff`):** Participation Ratio **`N_eff_PR = {neff70.n_eff_pr:.2f}`**, Nyholt **`N_eff_Nyholt = {neff70.n_eff_nyholt:.2f}`**, Gao (99.5%) **`N_eff_Gao995 = {neff70.n_eff_gao995}`**.",
        "",
        "### 3A. Global White's Reality Check & Hansen's SPA (`M_panel = 70`)",
        "",
        _fmt_md(global_mt_df, fmt_glob),
        "",
        "### 3B. Individual Comparison (`M_panel = 70`, plus within-family `N_ibs = 6` / `N_dax = 13` reference)",
        "",
        _fmt_md(
            focus_df[[
                "Strategy", "Sharpe", "p_raw", "p_bonf_r70", "p_holm_r70",
                "q_BH_r70", "p_RW_blk5", "p_RW_blk20", "DSR_r70", "p_bonf_fam", "DSR_fam",
            ]],
            fmt_mt,
        ),
        "",
        "---",
        "",
        "## 4. Daily Correlation Matrix & Extended Risk-Parity Portfolios (`60d` Lagged Inv-Vol, `1.0x`)",
        "",
        "### 4A. Daily Return Correlation Matrices",
        "",
        "**Full 11Y (`2016–2026`):**",
        "",
        _fmt_md(corr_full),
        "",
        "**2020 (COVID):**",
        "",
        _fmt_md(corr_2020),
        "",
        "**2022 (Bear/Rates):**",
        "",
        _fmt_md(corr_2022),
        "",
        "### 4B. Risk-Parity Portfolios (`shift(1)`, Zero Look-Ahead, `1.0x` Natural Scale)",
        "",
        f"- **`All_IBS_Survivors+DAX_RP_1x` sleeves (`p_RW_blk5 < 0.05` & `p_RW_blk20 < 0.05`):** `{['DAX_NoSL'] + rw_pass_ibs}`.",
        "- **`DAX+(NQ+SP500_IBS)_GroupedRP_1x` construction:** Level 1 combines `NQ_IBS_NoSL` + `SP500_IBS_NoSL` via `60d` lagged inv-vol RP into `US_IBS_Sleeve`; Level 2 combines `DAX_NoSL` + `US_IBS_Sleeve` via `60d` lagged inv-vol RP.",
        "",
        _fmt_md(port_df, fmt_port),
    ]

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport written to {REPORT_PATH} in {elapsed:.1f}s")
    print("\n=== TABLE 1A: 1.0x SUMMARY ===")
    print(summary_1x_df[["Variant", "N", "WR%", "PF", "Net%", "CAGR%", "Sharpe", "Bar_MTM_DD%", "Max_UW", "Pos_Yrs", "BE_Side_bps", "p_raw"]].to_string(index=False))
    print("\n=== TABLE 3B: M=70 STEP-DOWN ===")
    print(focus_df[["Strategy", "Sharpe", "p_raw", "p_bonf_r70", "p_holm_r70", "q_BH_r70", "p_RW_blk5", "p_RW_blk20", "DSR_r70"]].to_string(index=False))
    print(f"\nIBS Survivors (p_RW_blk5 & blk20 < 0.05): {rw_pass_ibs}")
    print("\n=== TABLE 4B: FULL 11Y PORTFOLIOS ===")
    print(port_df[port_df["Split"] == "Full (2016–2026)"].to_string(index=False))


if __name__ == "__main__":
    main()
