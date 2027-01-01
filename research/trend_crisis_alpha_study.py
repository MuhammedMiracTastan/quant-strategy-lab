"""11-Year Real Bid+Ask CTA Crisis Alpha Study: Donchian 50/20 L+S (M = 74).

Tests 4 pre-registered zero-parameter-sweep Turtle System 2 variants:
  1. XAU_DON50_20_LS    (XAUUSD)
  2. USDJPY_DON50_20_LS (USDJPY)
  3. DAX_DON50_20_LS    (DEUIDXEUR)
  4. NQ_DON50_20_LS     (USATECHIDXUSD)

Writes full report: reports/trend_crisis_alpha_report.md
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
from scipy import stats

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
from research.ibs_cross_asset_study import _lagged_inv_vol_rp_series
from research.multiple_testing_audit import run_full_60_variant_audit
from strategies.atr_candle_breakout import generate_signals as atr_bo_signals
from strategies.base import SignalArrays
from strategies.donchian_trend_ls import generate_signals as donchian_signals
from strategies.failed_break_retest import generate_signals as fbr_signals
from strategies.ibs_mean_reversion import generate_signals as ibs_signals
from strategies.momentum_12m import generate_signals as mom12_signals

DATA_DIR = ROOT / "data" / "parquet"
REPORT_PATH = ROOT / "reports" / "trend_crisis_alpha_report.md"

SPLIT_2022_NS = int(pd.Timestamp("2022-01-01 00:00:00", tz="UTC").as_unit("ns").value)

CRISIS_WINDOWS = [
    ("2020 COVID (Feb–Apr)", "2020-02-01", "2020-04-30"),
    ("2022 Bear (Full Yr)", "2022-01-01", "2022-12-31"),
    ("2025 Apr Shock (Mar–Apr)", "2025-03-01", "2025-04-30"),
]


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


def _zero_swap_spec(spec: InstrumentCostSpec) -> InstrumentCostSpec:
    """Futures/Spot diagnostic mode: zero overnight swap, keeping real Ask + comm + slip."""
    return InstrumentCostSpec(
        symbol=f"{spec.symbol}_FUT0SWAP",
        point_size=spec.point_size,
        spread_pts=spec.spread_pts,
        slippage_pts=spec.slippage_pts,
        commission=spec.commission,
        swap_long_daily=0.0,
        swap_short_daily=0.0,
        swap_3x_weekday=spec.swap_3x_weekday,
    )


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


def _exec_clock_coverage(symbol: str, st: ServerTimeArrays, exec_hour: int = 16, exec_min: int = 0) -> dict[str, Any]:
    d_id = st.server_date_id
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

    exec_mod = exec_hour * 60 + exec_min
    exact = 0
    fallback = 0
    skipped = 0
    for d in range(ds.shape[0]):
        dm = mod[int(ds[d]) : int(de[d]) + 1]
        hits = np.flatnonzero(dm >= exec_mod)
        if hits.size == 0:
            skipped += 1
        elif int(dm[int(hits[0])]) == exec_mod:
            exact += 1
        else:
            fallback += 1
    total_days = int(ds.shape[0])
    covered = exact + fallback
    return {
        "Symbol": symbol,
        "Total_Days": total_days,
        "Exact_1600": exact,
        "Fallback_GE1600": fallback,
        "Covered%": covered / max(total_days, 1) * 100.0,
        "Skipped_Days": skipped,
    }


def _sim_row(label: str, mode: str, sim: SimulationResult, n_bars_total: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
    uw_days, uw_unrec = compute_max_underwater_duration(sim.daily_equity)
    tr = sim.trades
    long_n = int((tr["direction"] == 1).sum()) if len(tr) > 0 else 0
    short_n = int((tr["direction"] == -1).sum()) if len(tr) > 0 else 0
    tim_pct = float(tr["bars_held"].sum() / max(n_bars_total, 1) * 100.0) if len(tr) > 0 else 0.0
    row: dict[str, Any] = {
        "Variant": label,
        "Mode": mode,
        "N": int(m.total_trades),
        "L/S": f"{long_n}/{short_n}",
        "WR%": m.win_rate * 100.0,
        "PF": m.profit_factor,
        "Net%": m.total_return * 100.0,
        "CAGR%": m.cagr * 100.0,
        "Sharpe": m.sharpe,
        "Bar_MTM_DD%": m.bar_max_drawdown * 100.0,
        "Max_UW": format_underwater_days(uw_days, uw_unrec),
        "TIM%": tim_pct,
        "Pos_Yrs": _pos_years_str(sim.daily_returns),
        "p_raw": m.p_value,
    }
    if extra:
        row.update(extra)
    return row


def _side_attribution(label: str, sim: SimulationResult) -> list[dict[str, Any]]:
    tr = sim.trades
    rows = []
    for side_lbl, d_val in [("Long", 1), ("Short", -1)]:
        sub = tr[tr["direction"] == d_val]
        if len(sub) == 0:
            rows.append({"Variant": label, "Side": side_lbl, "N": 0, "WR%": 0.0, "PF": 0.0, "Net%": 0.0, "Gross%": 0.0, "Avg_Swap_bps": 0.0})
            continue
        nr = sub["net_return"]
        gr = sub["gross_return"]
        gp = float(nr[nr > 0].sum())
        gl = float(-nr[nr < 0].sum())
        pf = gp / gl if gl > 0 else float("inf")
        avg_swap_bps = float(np.mean(sub["swap_cost"] / sub["raw_entry_price"]) * 10_000.0)
        rows.append({
            "Variant": label,
            "Side": side_lbl,
            "N": int(len(sub)),
            "WR%": float((nr > 0).mean() * 100.0),
            "PF": pf,
            "Net%": float((np.prod(1.0 + nr) - 1.0) * 100.0),
            "Gross%": float((np.prod(1.0 + gr) - 1.0) * 100.0),
            "Avg_Swap_bps": avg_swap_bps,
        })
    return rows


def _window_cum_ret_pct(r: pd.Series, start: str, end: str) -> float:
    sub = r.loc[(r.index >= pd.Timestamp(start)) & (r.index <= pd.Timestamp(end))]
    if sub.empty:
        return 0.0
    return float((np.prod(1.0 + sub.to_numpy()) - 1.0) * 100.0)


def _eval_port(label: str, split_lbl: str, r: pd.Series) -> dict[str, Any]:
    eq = (1.0 + r).cumprod()
    m = compute_metrics(None, r)
    uw_days, uw_unrec = compute_max_underwater_duration(eq)
    arr_r = np.ascontiguousarray(r.to_numpy(), dtype=np.float64)
    dd5, _ = _cpp_sim.block_bootstrap_batch(arr_r, n_iterations=10000, block_size=5, seed=42, circular=True, num_threads=0)
    dd20, _ = _cpp_sim.block_bootstrap_batch(arr_r, n_iterations=10000, block_size=20, seed=42, circular=True, num_threads=0)
    _, p_daily = _daily_p_value(r)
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
        "Worst_Day%": float(r.min() * 100.0) if len(r) > 0 else 0.0,
        "Pos_Yrs": _pos_years_str(r),
        "p_daily": p_daily,
    }


def main() -> None:
    t0 = time.perf_counter()
    assert HAS_CPP_BACKEND and _cpp_sim is not None, "C++20 backend required!"
    print("=== Donchian 50/20 L+S CTA Crisis Alpha Study (M=74, C++20) ===")

    datasets: dict[str, tuple[dict[str, np.ndarray], ServerTimeArrays, InstrumentCostSpec, int]] = {}
    for sym in ("XAUUSD", "USDJPY", "DEUIDXEUR", "USATECHIDXUSD", "USA500IDXUSD"):
        df = load_m1_parquet(DATA_DIR / f"{sym}_M1.parquet")
        _assert_data_integrity(sym, df)
        arr = dataframe_to_arrays(df)
        st = utc_ns_to_server_components(arr["timestamps_ns"], tz_name=DEFAULT_SERVER_TZ)
        cost = get_cost_spec(sym)
        sp_idx = int(np.searchsorted(arr["timestamps_ns"], SPLIT_2022_NS, side="left"))
        datasets[sym] = (arr, st, cost, sp_idx)
        print(f"Loaded {sym}: {len(df):,} bars | 0 missing/crossed Ask")

    xau_arr, xau_st, xau_cost, _ = datasets["XAUUSD"]
    jpy_arr, jpy_st, jpy_cost, _ = datasets["USDJPY"]
    dax_arr, dax_st, dax_cost, _ = datasets["DEUIDXEUR"]
    nq_arr, nq_st, nq_cost, _ = datasets["USATECHIDXUSD"]
    spx_arr, spx_st, spx_cost, _ = datasets["USA500IDXUSD"]

    don_specs = [
        ("XAU_DON50_20_LS", "XAUUSD"),
        ("USDJPY_DON50_20_LS", "USDJPY"),
        ("DAX_DON50_20_LS", "DEUIDXEUR"),
        ("NQ_DON50_20_LS", "USATECHIDXUSD"),
    ]

    # ── Section 0: 16:00 Europe/Athens Execution Clock Coverage ─────────────
    print("Section 0: Auditing 16:00 Europe/Athens execution clock coverage...")
    cov_df = pd.DataFrame([_exec_clock_coverage(sym, datasets[sym][1], 16, 0) for _, sym in don_specs])

    # ── Section 1: Standalone 4 Donchian Variants (CFD vs 0-Swap Futures) ───
    print("Section 1: Running Donchian 50/20 L+S CFD & 0-Swap Futures backtests...")
    don_signals: dict[str, SignalArrays] = {}
    don_cfd_1x: dict[str, SimulationResult] = {}
    don_fut_1x: dict[str, SimulationResult] = {}
    summary_rows = []
    stress_rows = []
    sub_rows = []
    side_rows = []

    for name, sym in don_specs:
        arr, st, cfd_cost, sp_idx = datasets[sym]
        fut_cost = _zero_swap_spec(cfd_cost)
        sig = donchian_signals(arr, st, entry_window=50, exit_window=20, exec_hour=16, exec_minute=0)
        don_signals[name] = sig
        n_tot = len(arr["close"])

        sim_cfd = run_simulation(arr, st, sig, cfd_cost, cost_multiplier=1.0, backend="cpp")
        sim_fut = run_simulation(arr, st, sig, fut_cost, cost_multiplier=1.0, backend="cpp")
        don_cfd_1x[name] = sim_cfd
        don_fut_1x[name] = sim_fut

        for mode_lbl, sim_obj, cost_obj in [("CFD_1.0x", sim_cfd, cfd_cost), ("Fut0Swap_1.0x", sim_fut, fut_cost)]:
            be = compute_breakeven_slippage(arr, st, sig, cost_obj, cost_multiplier=1.0)
            da = np.ascontiguousarray(sim_obj.daily_returns.to_numpy(), dtype=np.float64)
            dd5, r5 = _cpp_sim.block_bootstrap_batch(da, n_iterations=10000, block_size=5, seed=42, circular=True, num_threads=0)
            dd20, r20 = _cpp_sim.block_bootstrap_batch(da, n_iterations=10000, block_size=20, seed=42, circular=True, num_threads=0)
            summary_rows.append(
                _sim_row(name, mode_lbl, sim_obj, n_tot, {
                    "BE_Side_bps": be.be_slip_side_bps,
                    "BE_RT_bps": be.be_slip_rt_bps,
                    "Blk5_P95_DD%": float(np.percentile(dd5, 95.0) * 100.0),
                    "Blk5_PLoss%": float((r5 < 0.0).mean() * 100.0),
                    "Blk20_P95_DD%": float(np.percentile(dd20, 95.0) * 100.0),
                    "Blk20_PLoss%": float((r20 < 0.0).mean() * 100.0),
                })
            )

        # Cost stress (0x/1x/1.5x/2x CFD + 1x/2x Fut0Swap)
        for mult in (0.0, 1.0, 1.5, 2.0):
            sm = sim_cfd if mult == 1.0 else run_simulation(arr, st, sig, cfd_cost, cost_multiplier=mult, backend="cpp")
            stress_rows.append(_sim_row(name, f"CFD_{mult:.1f}x", sm, n_tot))
        for mult in (1.0, 2.0):
            sm = sim_fut if mult == 1.0 else run_simulation(arr, st, sig, fut_cost, cost_multiplier=mult, backend="cpp")
            stress_rows.append(_sim_row(name, f"Fut0Swap_{mult:.1f}x", sm, n_tot))

        # Sub-period stability (Not Blind OOS)
        for s_lbl, i0, i1 in [
            ("2016–2021 Sub-Period", 0, sp_idx),
            ("2022–2026 Sub-Period*", sp_idx, n_tot),
            ("Full (2016–2026)", 0, n_tot),
        ]:
            a_s, st_s, sig_s = _slice_inputs(arr, st, sig, i0, i1)
            ss_cfd = run_simulation(a_s, st_s, sig_s, cfd_cost, cost_multiplier=1.0, backend="cpp")
            ss_fut = run_simulation(a_s, st_s, sig_s, fut_cost, cost_multiplier=1.0, backend="cpp")
            sub_rows.append(_sim_row(name, "CFD_1.0x", ss_cfd, i1 - i0, {"Split": s_lbl}))
            sub_rows.append(_sim_row(name, "Fut0Swap_1.0x", ss_fut, i1 - i0, {"Split": s_lbl}))

        # Long vs Short attribution (CFD 1.0x)
        side_rows.extend(_side_attribution(f"{name} (CFD)", sim_cfd))
        side_rows.extend(_side_attribution(f"{name} (Fut0Swap)", sim_fut))

    summary_df = pd.DataFrame(summary_rows)
    stress_df = pd.DataFrame(stress_rows)
    sub_df = pd.DataFrame(sub_rows)
    side_df = pd.DataFrame(side_rows)

    # ── Section 2: Real T x 74 Panel (Holm, N_eff, WRC, Hansen SPA, RW) ─────
    print("Section 2: Building real T x 74 panel & running 10k joint CBB...")
    mt60 = run_full_60_variant_audit(dax_arr, dax_st, xau_arr, xau_st, jpy_arr, jpy_st, return_daily_returns=True)
    pool60_df = mt60["pool_df"]
    ret60_map = mt60["daily_returns"]

    panel_series: dict[str, pd.Series] = {v: ret60_map[v] for v in pool60_df["Variant"]}
    panel_names: list[str] = list(pool60_df["Variant"])
    p_raw_list: list[float] = list(pool60_df["p_raw"].to_numpy(dtype=np.float64))
    sr_list: list[float] = list(pool60_df["SR_Daily"].to_numpy(dtype=np.float64))

    exp10_specs = [
        ("NQ_IBS_NoSL", "USATECHIDXUSD", ibs_signals(nq_arr, session_tz="America/New_York", close_time="15:55", sl_atr_mult=None)),
        ("NQ_IBS_SL_2xATR14", "USATECHIDXUSD", ibs_signals(nq_arr, session_tz="America/New_York", close_time="15:55", sl_atr_mult=2.0, atr_days=14)),
        ("XAU_ATR_BO", "XAUUSD", atr_bo_signals(xau_arr)),
        ("NQ_MOM12", "USATECHIDXUSD", mom12_signals(nq_arr)),
        ("SP500_MOM12", "USA500IDXUSD", mom12_signals(spx_arr)),
        ("SP500_4H_FBR", "USA500IDXUSD", fbr_signals(spx_arr)),
        ("SP500_IBS_NoSL", "USA500IDXUSD", ibs_signals(spx_arr, session_tz="America/New_York", close_time="15:55", sl_atr_mult=None)),
        ("SP500_IBS_SL_2xATR14", "USA500IDXUSD", ibs_signals(spx_arr, session_tz="America/New_York", close_time="15:55", sl_atr_mult=2.0, atr_days=14)),
        ("DAX_IBS_NoSL", "DEUIDXEUR", ibs_signals(dax_arr, session_tz="Europe/Berlin", close_time="17:25", sl_atr_mult=None)),
        ("DAX_IBS_SL_2xATR14", "DEUIDXEUR", ibs_signals(dax_arr, session_tz="Europe/Berlin", close_time="17:25", sl_atr_mult=2.0, atr_days=14)),
    ]
    for nm, sym, sig in exp10_specs:
        arr, st, cost, _ = datasets[sym]
        sim = run_simulation(arr, st, sig, cost, cost_multiplier=1.0, backend="cpp")
        m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
        srd, _, _, _ = compute_return_moments(sim.daily_returns.to_numpy())
        panel_names.append(nm)
        panel_series[nm] = sim.daily_returns
        p_raw_list.append(m.p_value)
        sr_list.append(srd)

    # Append 4 new Donchian CFD 1.0x variants (70 -> 74)
    for nm, _sym in don_specs:
        sim = don_cfd_1x[nm]
        m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
        srd, _, _, _ = compute_return_moments(sim.daily_returns.to_numpy())
        panel_names.append(nm)
        panel_series[nm] = sim.daily_returns
        p_raw_list.append(m.p_value)
        sr_list.append(srd)

    panel_74 = pd.DataFrame(panel_series).sort_index().fillna(0.0)[panel_names]
    assert panel_74.shape[1] == 74

    p_panel74 = np.asarray(p_raw_list, dtype=np.float64)
    sr_panel74 = np.asarray(sr_list, dtype=np.float64)
    var_panel74 = float(np.var(sr_panel74, ddof=1))
    sr0_panel74 = compute_expected_max_sr(74, var_panel74)

    p_bonf74 = np.array([bonferroni_adjust(float(p), 74) for p in p_panel74], dtype=np.float64)
    p_holm74 = holm_bonferroni_adjust(p_panel74)
    q_bh74 = benjamini_hochberg_fdr(p_panel74)
    neff74 = effective_independent_trials(panel_74)

    global_rows = []
    rw_by_bsz: dict[int, np.ndarray] = {}
    for bsz in (5, 20):
        wrc_r = whites_reality_check(panel_74, block_size=bsz, n_boot=10000, studentized=True, seed=42)
        spa_r = hansens_spa_test(panel_74, block_size=bsz, n_boot=10000, seed=42)
        rw_r = romano_wolf_stepdown(panel_74, block_size=bsz, n_boot=10000, seed=42)
        rw_by_bsz[bsz] = rw_r.p_values
        global_rows.append({
            "Block_Size": bsz,
            "M_Panel": panel_74.shape[1],
            "T_Days": panel_74.shape[0],
            "Best": panel_names[wrc_r.best_idx],
            "T_Max": wrc_r.observed_stat,
            "p_WRC": wrc_r.p_value,
            "p_SPA_Low": spa_r.p_spa_lower,
            "p_SPA_Cons": spa_r.p_spa_consistent,
            "p_SPA_Up": spa_r.p_spa_upper,
            "Elim": spa_r.n_eliminated_consistent,
        })
    global_df = pd.DataFrame(global_rows)

    focus_7 = [
        "NQ_IBS_NoSL",
        "DAX_NoSL",
        "SP500_IBS_NoSL",
        "XAU_DON50_20_LS",
        "USDJPY_DON50_20_LS",
        "DAX_DON50_20_LS",
        "NQ_DON50_20_LS",
    ]
    mt_rows = []
    for nm in focus_7:
        idx = panel_names.index(nm)
        sr_h, sk_h, kp_h, t_h = compute_return_moments(panel_74[nm].to_numpy(dtype=np.float64))
        dsr_h = compute_dsr_from_stats(sr_h, t_h, sk_h, kp_h, n_trials=74, var_sr=var_panel74).dsr
        mt_rows.append({
            "Strategy": nm,
            "Sharpe": sr_h * math.sqrt(252.0),
            "p_raw": float(p_panel74[idx]),
            "p_bonf_r74": float(p_bonf74[idx]),
            "p_holm_r74": float(p_holm74[idx]),
            "q_BH_r74": float(q_bh74[idx]),
            "p_RW_blk5": float(rw_by_bsz[5][idx]),
            "p_RW_blk20": float(rw_by_bsz[20][idx]),
            "DSR_r74": float(dsr_h),
        })
    mt_df = pd.DataFrame(mt_rows)

    # ── Section 3: CTA 4-Asset Sleeve, Crisis Correlations & 3-Sleeve RP ────
    print("Section 3: Building CTA_4Asset sleeve, crisis correlations & 3-sleeve portfolios...")
    common_idx = panel_74.index
    r_dax = panel_74["DAX_NoSL"]
    r_nq_ibs = panel_74["NQ_IBS_NoSL"]

    cta_cfd_sleeves = {nm: don_cfd_1x[nm].daily_returns.reindex(common_idx).fillna(0.0) for nm, _ in don_specs}
    cta_fut_sleeves = {nm: don_fut_1x[nm].daily_returns.reindex(common_idx).fillna(0.0) for nm, _ in don_specs}
    r_cta_cfd = _lagged_inv_vol_rp_series(cta_cfd_sleeves, vol_window=60)
    r_cta_fut = _lagged_inv_vol_rp_series(cta_fut_sleeves, vol_window=60)

    r_ref2 = _lagged_inv_vol_rp_series({"DAX_NoSL": r_dax, "NQ_IBS_NoSL": r_nq_ibs}, vol_window=60)
    r_3_cfd = _lagged_inv_vol_rp_series({"DAX_NoSL": r_dax, "NQ_IBS_NoSL": r_nq_ibs, "CTA_CFD": r_cta_cfd}, vol_window=60)
    r_3_fut = _lagged_inv_vol_rp_series({"DAX_NoSL": r_dax, "NQ_IBS_NoSL": r_nq_ibs, "CTA_Fut0Swap": r_cta_fut}, vol_window=60)

    # Crisis correlation tables
    corr_base = pd.DataFrame({
        "DAX_NoSL": r_dax,
        "NQ_IBS_NoSL": r_nq_ibs,
        "CTA_4A_CFD": r_cta_cfd,
        "CTA_4A_Fut0": r_cta_fut,
    }).sort_index().fillna(0.0)

    corr_summary_rows = []
    for w_lbl, w_start, w_end in [("Full 11Y", "2016-01-01", "2026-12-31")] + CRISIS_WINDOWS:
        sub = corr_base.loc[(corr_base.index >= pd.Timestamp(w_start)) & (corr_base.index <= pd.Timestamp(w_end))]
        cm = sub.corr().fillna(0.0)
        corr_summary_rows.append({
            "Window": w_lbl,
            "DAX↔NQ_IBS": float(cm.loc["DAX_NoSL", "NQ_IBS_NoSL"]),
            "DAX↔CTA_CFD": float(cm.loc["DAX_NoSL", "CTA_4A_CFD"]),
            "NQ_IBS↔CTA_CFD": float(cm.loc["NQ_IBS_NoSL", "CTA_4A_CFD"]),
            "DAX↔CTA_Fut0": float(cm.loc["DAX_NoSL", "CTA_4A_Fut0"]),
            "NQ_IBS↔CTA_Fut0": float(cm.loc["NQ_IBS_NoSL", "CTA_4A_Fut0"]),
        })
    corr_summary_df = pd.DataFrame(corr_summary_rows)

    # Crisis cumulative returns table
    series_for_crisis = [
        ("DAX_NoSL", r_dax),
        ("NQ_IBS_NoSL", r_nq_ibs),
        ("CTA_4Asset_CFD", r_cta_cfd),
        ("CTA_4Asset_Fut0Swap", r_cta_fut),
        ("DAX+NQ_IBS_NoSL_RP_1x", r_ref2),
        ("3Sleeve_DAX+NQ+CTA_CFD", r_3_cfd),
        ("3Sleeve_DAX+NQ+CTA_Fut0", r_3_fut),
    ]
    crisis_ret_rows = []
    for s_lbl, sr in series_for_crisis:
        row_c: dict[str, Any] = {"Sleeve / Portfolio": s_lbl}
        for w_lbl, w_start, w_end in CRISIS_WINDOWS:
            row_c[w_lbl] = _window_cum_ret_pct(sr, w_start, w_end)
        crisis_ret_rows.append(row_c)
    crisis_ret_df = pd.DataFrame(crisis_ret_rows)

    # Full + sub-period portfolio comparison table
    port_defs = [
        ("DAX+NQ_IBS_NoSL_RP_1x", r_ref2),
        ("CTA_4Asset_Don50_20_RP_1x (CFD)", r_cta_cfd),
        ("CTA_4Asset_Don50_20_RP_1x (Fut0)", r_cta_fut),
        ("3Sleeve_DAX+NQ_IBS+CTA_CFD_RP_1x", r_3_cfd),
        ("3Sleeve_DAX+NQ_IBS+CTA_Fut0Swap_RP_1x", r_3_fut),
    ]
    port_rows = []
    for s_lbl, m_fn in [
        ("Full (2016–2026)", lambda idx: np.ones(len(idx), dtype=bool)),
        ("2016–2021 Sub-Period", lambda idx: idx.year <= 2021),
        ("2022–2026 Sub-Period*", lambda idx: idx.year >= 2022),
    ]:
        for p_lbl, pr in port_defs:
            mask = m_fn(pr.index)
            port_rows.append(_eval_port(p_lbl, s_lbl, pr.loc[mask]))
    port_df = pd.DataFrame(port_rows)

    # ── Render Full Markdown Report ─────────────────────────────────────────
    elapsed = time.perf_counter() - t0
    fmt_s = {
        "WR%": "{:.2f}", "PF": "{:.2f}", "Net%": "{:.2f}", "CAGR%": "{:.2f}", "Sharpe": "{:.2f}",
        "Bar_MTM_DD%": "{:.2f}", "TIM%": "{:.2f}", "p_raw": "{:.4f}",
        "BE_Side_bps": "{:.2f}", "BE_RT_bps": "{:.2f}",
        "Blk5_P95_DD%": "{:.2f}", "Blk5_PLoss%": "{:.2f}",
        "Blk20_P95_DD%": "{:.2f}", "Blk20_PLoss%": "{:.2f}",
    }
    fmt_mt = {
        "Sharpe": "{:.2f}", "p_raw": "{:.4f}", "p_bonf_r74": "{:.4f}", "p_holm_r74": "{:.4f}",
        "q_BH_r74": "{:.4f}", "p_RW_blk5": "{:.4f}", "p_RW_blk20": "{:.4f}", "DSR_r74": "{:.4f}",
    }
    fmt_g = {"T_Max": "{:.3f}", "p_WRC": "{:.4f}", "p_SPA_Low": "{:.4f}", "p_SPA_Cons": "{:.4f}", "p_SPA_Up": "{:.4f}"}
    fmt_p = {
        "Net%": "{:.2f}", "CAGR%": "{:.2f}", "Sharpe": "{:.2f}", "Sortino": "{:.2f}", "Calmar": "{:.2f}",
        "MaxDD%": "{:.2f}", "Blk5_P95_DD%": "{:.2f}", "Blk20_P95_DD%": "{:.2f}",
        "Worst_Day%": "{:.2f}", "p_daily": "{:.4f}",
    }
    fmt_c = {c: "{:+.3f}" for c in corr_summary_df.columns if c != "Window"}
    fmt_cr = {w_lbl: "{:+.2f}%" for w_lbl, _, _ in CRISIS_WINDOWS}

    lines = [
        "# Donchian 50/20 L+S Trend (CTA Crisis Alpha) — 11-Year Real Bid+Ask Audit (`M = 74`)",
        "",
        "- **Branch:** `feat/trend-crisis-alpha-donchian` (uncommitted pending review; `README.md` untouched)",
        f"- **Engine:** Production C++20 side-aware kernel (`HAS_CPP_BACKEND = {HAS_CPP_BACKEND}`), zero-look-ahead Bid daily channels (`shift(2)` + `prev_close=shift(1)`), `16:00 Europe/Athens` execution, `runtime = {elapsed:.1f}s`.",
        "- **Zero Optimization:** Exactly 4 pre-registered Turtle System 2 variants (`N_repo: 70 → 74`), no parameter sweeps or post-hoc filters.",
        "",
        "## 0. `16:00 Europe/Athens` Execution Clock Coverage (Zero `ffill`/`bfill`)",
        "",
        _fmt_md(cov_df, {"Coverage%": "{:.2f}"}),
        "",
        "## 1. Standalone 4-Instrument Results (`CFD 1.0x` vs `0-Swap Futures 1.0x`)",
        "",
        "### 1A. Full-Sample `1.0x` Summary (BE Slippage & C++20 10k Circular Block Bootstrap)",
        "",
        _fmt_md(summary_df, fmt_s),
        "",
        "### 1B. Cost Stress (`0.0x / 1.0x / 1.5x / 2.0x` CFD & `1.0x / 2.0x` Fut0Swap)",
        "",
        _fmt_md(stress_df, fmt_s),
        "",
        "### 1C. Sub-Period Stability (`2016–2021` vs `2022–2026*`, Not Blind OOS)",
        "",
        _fmt_md(sub_df, fmt_s),
        "",
        "### 1D. Long vs. Short Attribution (Swap/Carry Asymmetry)",
        "",
        _fmt_md(side_df, {"WR%": "{:.2f}", "PF": "{:.2f}", "Net%": "{:+.2f}", "Gross%": "{:+.2f}", "Avg_Swap_bps": "{:+.2f}"}),
        "",
        "## 2. Correlation-Aware Multiple Testing (`M_panel = 74 = 70 + 4`, `B = 10,000`, `seed = 42`)",
        "",
        f"- **Panel:** `T = {panel_74.shape[0]:,} × M = {panel_74.shape[1]}` real Dukascopy daily returns (`Var_SR_Daily = {var_panel74:.6f}`, `SR_0_Daily = {sr0_panel74:.4f}` ≈ `Ann {sr0_panel74 * math.sqrt(252.0):.2f}`).",
        f"- **`N_eff`:** Participation Ratio **`{neff74.n_eff_pr:.2f}`** | Nyholt **`{neff74.n_eff_nyholt:.2f}`** | Gao (99.5%) **`{neff74.n_eff_gao995}`**.",
        "",
        "### 2A. Global WRC & Hansen SPA (`M_panel = 74`)",
        "",
        _fmt_md(global_df, fmt_g),
        "",
        "### 2B. Individual Comparison (`M_panel = 74`)",
        "",
        _fmt_md(mt_df, fmt_mt),
        "",
        "## 3. Crisis Correlations & 3-Sleeve Portfolios (`60d` Lagged Inv-Vol RP, `shift(1)`, `1.0x`)",
        "",
        "### 3A. Daily Return Correlation Summary",
        "",
        _fmt_md(corr_summary_df, fmt_c),
        "",
        "### 3B. Crisis-Window Cumulative Returns",
        "",
        _fmt_md(crisis_ret_df, fmt_cr),
        "",
        "### 3C. Portfolio Comparison (Full 11Y + Sub-Periods)",
        "",
        _fmt_md(port_df, fmt_p),
    ]

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport written to {REPORT_PATH} in {elapsed:.1f}s")
    print("\n=== SUMMARY 1.0x ===")
    print(summary_df[["Variant", "Mode", "N", "L/S", "PF", "Net%", "Sharpe", "Bar_MTM_DD%", "Pos_Yrs", "BE_Side_bps", "p_raw"]].to_string(index=False))
    print("\n=== STRESS 2.0x PF ===")
    print(stress_df[stress_df["Mode"].isin(["CFD_2.0x", "Fut0Swap_2.0x"])][["Variant", "Mode", "PF", "Net%"]].to_string(index=False))
    print("\n=== M=74 STEP-DOWN ===")
    print(mt_df.to_string(index=False))
    print("\n=== CRISIS CORRS ===")
    print(corr_summary_df.to_string(index=False))
    print("\n=== CRISIS RETURNS ===")
    print(crisis_ret_df.to_string(index=False))
    print("\n=== FULL 11Y PORTFOLIOS ===")
    print(port_df[port_df["Split"] == "Full (2016–2026)"].to_string(index=False))
    print(f"\nN_eff_PR={neff74.n_eff_pr:.2f} | Global={global_df.to_dict(orient='records')}")


if __name__ == "__main__":
    main()
