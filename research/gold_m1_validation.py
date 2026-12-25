"""Final Stress-Test & Validation Suite for Gold M1_close + no_tp_trail_0.50%.

Does NOT modify any files in ``strategies/``, ``engine/``, ``analytics/``,
``tests/``, or ``research/gold_deep_dive.py``. Reuses the production Numba
simulator (``engine.simulator.run_simulation``) directly.

Outputs
-------
- ``reports/gold_m1_validation.md``
- ``reports/gold_m1_equity_is_oos.png``
- ``reports/gold_m1_slippage_frontier.png``
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numba
import numpy as np
import pandas as pd

# Allow running directly as `python research/gold_m1_validation.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analytics.metrics import PerformanceMetrics, compute_drawdown_series, compute_metrics
from analytics.robustness import run_monte_carlo_bootstrap
from data.loader import dataframe_to_arrays, load_m1_parquet
from engine.costs import InstrumentCostSpec, get_cost_spec
from engine.simulator import (
    ACTION_MARKET_LONG,
    ACTION_MARKET_SHORT,
    SimulationResult,
    _unrealized_net_return,
    run_simulation,
)
from engine.timezone import DEFAULT_SERVER_TZ, ServerTimeArrays, utc_ns_to_server_components
from research.gold_deep_dive import (
    H1Features,
    _df_to_md,
    _pf_from_returns,
    _profitable_years_label,
    build_m1_breakout_signals,
    clone_signals_with_exits,
    compute_causal_h1_features,
    slice_inputs,
)
from strategies.base import SignalArrays

_DATA_PATH = Path("data/parquet/XAUUSD_M1.parquet")
_REPORTS_DIR = Path("reports")
_OOS_SPLIT_UTC = "2022-01-01 00:00:00"
_LOOKBACK_DEFAULT = 175
_SL_TRAIL_DEFAULT = 0.005


# ---------------------------------------------------------------------------
# Zero-lookahead Numba kernels
# ---------------------------------------------------------------------------


@numba.njit
def _m1_breakout_volfilter_core(
    open_: np.ndarray,
    close: np.ndarray,
    bar_h1_idx: np.ndarray,
    ch_high: np.ndarray,
    ch_low: np.ndarray,
    atr_prev: np.ndarray,
    atr_med_prev: np.ndarray,
    sl_pct: float,
    trail_act_pct: float,
    trail_off_pct: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-lookahead M1-close breakout filtered by completed prior-hour ATR regime.

    Both ``ch_high[k]/ch_low[k]`` and ``atr_prev[k]/atr_med_prev[k]`` strictly
    depend on completed H1 bars ``<= k - 1`` (``shift(1)``).
    """
    n = close.shape[0]
    action_type = np.zeros(n, dtype=np.int8)
    long_sl = np.full(n, np.nan, dtype=np.float64)
    short_sl = np.full(n, np.nan, dtype=np.float64)
    trail_act = np.full(n, np.nan, dtype=np.float64)
    trail_off = np.full(n, np.nan, dtype=np.float64)

    state = 0
    for i in range(n - 1):
        k = bar_h1_idx[i]
        ch_h = ch_high[k]
        ch_l = ch_low[k]
        if math.isnan(ch_h) or math.isnan(ch_l):
            continue

        a = atr_prev[k]
        a_med = atr_med_prev[k]
        vol_ok = (not math.isnan(a)) and (not math.isnan(a_med)) and (a > a_med)

        c = close[i]
        entry_idx = i + 1
        if c > ch_h:
            if state != 1:
                if vol_ok:
                    px = open_[entry_idx]
                    action_type[entry_idx] = 1
                    long_sl[entry_idx] = px * (1.0 - sl_pct)
                    trail_act[entry_idx] = px * trail_act_pct
                    trail_off[entry_idx] = px * trail_off_pct
                state = 1  # Always consume breakout even if regime filtered out
        elif c < ch_l:
            if state != -1:
                if vol_ok:
                    px = open_[entry_idx]
                    action_type[entry_idx] = 2
                    short_sl[entry_idx] = px * (1.0 + sl_pct)
                    trail_act[entry_idx] = px * trail_act_pct
                    trail_off[entry_idx] = px * trail_off_pct
                state = -1
        else:
            state = 0

    return action_type, long_sl, short_sl, trail_act, trail_off


@numba.njit
def compute_worst_intraday_loss_core(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    server_date_id: np.ndarray,
    server_weekday: np.ndarray,
    trade_entry_idx: np.ndarray,
    trade_exit_idx: np.ndarray,
    trade_direction: np.ndarray,
    trade_raw_entry: np.ndarray,
    trade_net_return: np.ndarray,
    spread_price: float,
    slippage_price: float,
    commission_rate: float,
    swap_long_daily: float,
    swap_short_daily: float,
    swap_3x_weekday: int,
) -> tuple[float, int]:
    """Compute worst single calendar-day bar-level MTM drawdown vs day-start equity.

    Returns ``(worst_day_mtm_loss_frac, worst_day_date_id)``.
    The returned loss is non-positive (e.g. ``-0.0235`` = ``-2.35%``).
    """
    n = high.shape[0]
    n_tr = trade_entry_idx.shape[0]
    if n == 0 or n_tr == 0:
        return 0.0, 0

    realized_eq = 1.0
    day_start_eq = 1.0
    day_min_eq = 1.0
    cur_date = server_date_id[0]
    worst_loss = 0.0
    worst_date = cur_date

    t_idx = 0
    swap_cost = 0.0
    prev_eq_end_of_day = 1.0

    for i in range(n):
        if i > 0 and server_date_id[i] != cur_date:
            # Finalize previous calendar day
            if day_start_eq > 0.0:
                d_loss = day_min_eq / day_start_eq - 1.0
                if d_loss < worst_loss:
                    worst_loss = d_loss
                    worst_date = cur_date

            # Check if a trade spans overnight into this new day
            if t_idx < n_tr and trade_entry_idx[t_idx] < i and i <= trade_exit_idx[t_idx]:
                if server_date_id[i] > cur_date:
                    days_mult = 3.0 if server_weekday[i - 1] == swap_3x_weekday else 1.0
                    s_rate = swap_long_daily if trade_direction[t_idx] == 1 else swap_short_daily
                    swap_cost -= s_rate * trade_raw_entry[t_idx] * days_mult
                # Start-of-day equity is prior close equity approximated via current realized + open MTM at bar open
                # Better: track prev_close_eq directly from previous bar (passed via close not needed; day_start_eq updated below)
                day_start_eq = prev_eq_end_of_day  # noqa: F821
            else:
                day_start_eq = realized_eq

            day_min_eq = day_start_eq
            cur_date = server_date_id[i]

        # Track bar MTM equity if inside trade t_idx
        if t_idx < n_tr and i >= trade_entry_idx[t_idx]:
            d = trade_direction[t_idx]
            re = trade_raw_entry[t_idx]
            if i == trade_entry_idx[t_idx]:
                swap_cost = 0.0

            if i == trade_exit_idx[t_idx]:
                # Trade closes on this bar; realized equity reflects exact SL/TP/trailing exit
                realized_eq = max(0.0, realized_eq * (1.0 + trade_net_return[t_idx]))
                if realized_eq < day_min_eq:
                    day_min_eq = realized_eq
                prev_eq_end_of_day = realized_eq
                swap_cost = 0.0
                t_idx += 1
            else:
                adv_px = low[i] if d == 1 else high[i]
                unr_adv = _unrealized_net_return(
                    adv_px, d, re, spread_price, slippage_price, commission_rate, swap_cost
                )
                eq_adv = max(0.0, realized_eq * (1.0 + unr_adv))
                if eq_adv < day_min_eq:
                    day_min_eq = eq_adv
                unr_close = _unrealized_net_return(
                    close[i], d, re, spread_price, slippage_price, commission_rate, swap_cost
                )
                prev_eq_end_of_day = max(0.0, realized_eq * (1.0 + unr_close))
        else:
            prev_eq_end_of_day = realized_eq

    if day_start_eq > 0.0:
        d_loss = day_min_eq / day_start_eq - 1.0
        if d_loss < worst_loss:
            worst_loss = d_loss
            worst_date = cur_date

    return float(worst_loss), int(worst_date)


def build_m1_volfilter_signals(
    arrays: dict[str, np.ndarray],
    h1: H1Features,
    sl_pct: float = _SL_TRAIL_DEFAULT,
    trail_act_pct: float = _SL_TRAIL_DEFAULT,
    trail_off_pct: float = _SL_TRAIL_DEFAULT,
) -> SignalArrays:
    """Build strictly causal SignalArrays for M1-close + completed H1 ATR regime filter."""
    n = arrays["close"].shape[0]
    atr_prev = np.empty_like(h1.h1_atr24)
    atr_prev[0] = np.nan
    atr_prev[1:] = h1.h1_atr24[:-1]

    atr_med_prev = np.empty_like(h1.h1_atr_med30d)
    atr_med_prev[0] = np.nan
    atr_med_prev[1:] = h1.h1_atr_med30d[:-1]

    act, l_sl, s_sl, t_act, t_off = _m1_breakout_volfilter_core(
        arrays["open"],
        arrays["close"],
        h1.bar_h1_idx,
        h1.ch_high,
        h1.ch_low,
        np.ascontiguousarray(atr_prev, dtype=np.float64),
        np.ascontiguousarray(atr_med_prev, dtype=np.float64),
        float(sl_pct),
        float(trail_act_pct),
        float(trail_off_pct),
    )
    nan_arr = lambda: np.full(n, np.nan, dtype=np.float64)
    return SignalArrays(
        action_type=act,
        buy_stop_price=nan_arr(),
        sell_stop_price=nan_arr(),
        long_sl_price=l_sl,
        long_tp_price=nan_arr(),
        short_sl_price=s_sl,
        short_tp_price=nan_arr(),
        trail_activation_dist=t_act,
        trail_offset_dist=t_off,
        force_exit=np.zeros(n, dtype=np.int8),
        cancel_pending=np.zeros(n, dtype=np.int8),
    )


def _compute_exact_worst_day_mtm(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays,
    sim: SimulationResult,
    cost_spec: InstrumentCostSpec,
    cost_multiplier: float = 1.0,
) -> tuple[float, int]:
    """Compute exact worst calendar-day bar-level MTM loss using EOD anchors."""
    if len(sim.trades) == 0:
        return 0.0, 0
    spread_price, slippage_price, comm_rate, swap_l, swap_s, swap_3x = (
        cost_spec.to_kernel_params(cost_multiplier)
    )
    trades = sim.trades
    worst_loss, worst_date = compute_worst_intraday_loss_core(
        arrays["high"],
        arrays["low"],
        arrays["close"],
        server_time.server_date_id,
        server_time.weekday,
        np.ascontiguousarray(trades["entry_idx"], dtype=np.int64),
        np.ascontiguousarray(trades["exit_idx"], dtype=np.int64),
        np.ascontiguousarray(trades["direction"], dtype=np.int8),
        np.ascontiguousarray(trades["raw_entry_price"], dtype=np.float64),
        np.ascontiguousarray(trades["net_return"], dtype=np.float64),
        spread_price,
        slippage_price,
        comm_rate,
        swap_l,
        swap_s,
        swap_3x,
    )
    # Also bound with exact EOD daily return min
    if not sim.daily_returns.empty:
        min_eod = float(sim.daily_returns.min())
        if min_eod < worst_loss:
            worst_loss = min_eod
            d_dt = sim.daily_returns.idxmin()
            worst_date = int(d_dt.year * 10000 + d_dt.month * 100 + d_dt.day)
    return float(worst_loss), int(worst_date)


def _max_losing_streak(trade_returns: np.ndarray) -> int:
    best = 0
    cur = 0
    for r in trade_returns:
        if r < 0.0:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _verify_zero_lookahead(arrays: dict[str, np.ndarray], server_time: ServerTimeArrays) -> None:
    """Assert V1 and V3 signals on [0..t] are bit-for-bit invariant to future shocks."""
    slice_n = min(60_000, arrays["open"].shape[0])
    sub = {k: v[:slice_n].copy() for k, v in arrays.items()}
    h1_orig = compute_causal_h1_features(sub, lookback_hours=175)
    v1_orig = build_m1_breakout_signals(sub, h1_orig, sl_pct=0.005, tp_pct=None, trail_act_pct=0.005, trail_off_pct=0.005)
    v3_orig = build_m1_volfilter_signals(sub, h1_orig, sl_pct=0.005, trail_act_pct=0.005, trail_off_pct=0.005)

    for t in [20_000, 35_000, 50_000]:
        if t >= slice_n - 5:
            continue
        pert = {k: v.copy() for k, v in sub.items()}
        pert["high"][t] = pert["high"][t] + 150.0
        pert["low"][t] = max(1.0, pert["low"][t] - 150.0)
        pert["close"][t] = pert["open"][t] + 75.0
        for col in ("open", "high", "low", "close"):
            pert[col][t + 1 :] = pert[col][t + 1 :] * 1.45

        h1_p = compute_causal_h1_features(pert, lookback_hours=175)
        v1_p = build_m1_breakout_signals(pert, h1_p, sl_pct=0.005, tp_pct=None, trail_act_pct=0.005, trail_off_pct=0.005)
        v3_p = build_m1_volfilter_signals(pert, h1_p, sl_pct=0.005, trail_act_pct=0.005, trail_off_pct=0.005)

        end = t + 1
        for name, s1, s2 in [("V1", v1_orig, v1_p), ("V3", v3_orig, v3_p)]:
            for fld in ("action_type", "long_sl_price", "short_sl_price", "trail_activation_dist", "trail_offset_dist"):
                np.testing.assert_array_equal(
                    getattr(s1, fld)[:end],
                    getattr(s2, fld)[:end],
                    err_msg=f"Look-ahead leak in {name}.{fld} up to bar {t}",
                )


def _metrics_row(label: str, split: str, m: PerformanceMetrics) -> dict:
    _, _, py_str = _profitable_years_label(m)
    return {
        "Variant": label,
        "Split": split,
        "Trades": m.total_trades,
        "WR%": m.win_rate * 100.0,
        "PF": m.profit_factor,
        "Total_Ret%": m.total_return * 100.0,
        "CAGR%": m.cagr * 100.0,
        "Sharpe": m.sharpe,
        "Calmar": m.calmar,
        "MaxDD%": m.max_drawdown * 100.0,
        "Prof_Years": py_str,
        "Avg_bps": m.avg_trade_return * 10_000.0,
        "t_stat": m.t_stat,
        "p_val": m.p_value,
    }


def _matrix_to_md(row_vals: list, col_vals: list, grid: dict[tuple, float], row_label: str) -> str:
    header = "| " + row_label + " | " + " | ".join(str(c) for c in col_vals) + " |"
    sep = "| " + " | ".join("---" for _ in range(len(col_vals) + 1)) + " |"
    lines = [header, sep]
    for r in row_vals:
        cells = [str(r)] + [f"{grid[(r, c)]:.2f}" for c in col_vals]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def _plot_equity_is_oos(
    sims_full: dict[str, SimulationResult],
    split_dt: pd.Timestamp,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.0, 7.8), gridspec_kw={"height_ratios": [1.35, 1.0]}, sharex=True
    )
    palette = {
        "V1_M1_NoTP_All": "#1a365d",
        "V2_M1_NoTP_LongOnly": "#2f855a",
        "V3_M1_NoTP_VolFilter_All": "#c05621",
        "V4_M1_NoTP_VolFilter_LongOnly": "#805ad5",
    }
    for name, sim in sims_full.items():
        col = palette.get(name, "#333333")
        ax1.plot(sim.daily_equity.index, sim.daily_equity.values, label=name, color=col, linewidth=1.65)
        dd = compute_drawdown_series(sim.daily_equity) * 100.0
        ax2.plot(dd.index, dd.values, label=name, color=col, linewidth=1.35)

    split_naive = split_dt.tz_convert(None)
    for ax in (ax1, ax2):
        ax.axvline(split_naive, color="#c53030", linestyle="--", linewidth=1.4, label="IS / OOS Split (2022-01-01)")
        ax.grid(True, alpha=0.28)

    ax1.axhline(1.0, color="gray", linestyle=":", linewidth=0.9)
    ax1.set_title("Gold M1_close + no_tp_trail_0.50%: 4 Candidate Variants (1.0x Cost, 2016–2026)")
    ax1.set_ylabel("Equity (Base = 1.0)")
    ax1.legend(loc="upper left", fontsize=8.5, ncol=2)

    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_title("Daily Mark-to-Market Drawdown (%)")
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_slippage_frontier(frontier_df: pd.DataFrame, out_path: Path) -> None:
    scen_order = ["0.0x", "1.0x", "HighSlip_15", "HighSlip_25", "1.5x", "2.0x"]
    x = np.arange(len(scen_order))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))

    styles = [
        ("V1_M1_NoTP_All", "Full", "-", "o", "#1a365d"),
        ("V1_M1_NoTP_All", "IS", "--", "^", "#63b3ed"),
        ("V1_M1_NoTP_All", "OOS", ":", "s", "#2b6cb0"),
        ("V3_M1_NoTP_VolFilter_All", "Full", "-", "o", "#c05621"),
        ("V3_M1_NoTP_VolFilter_All", "IS", "--", "^", "#f6ad55"),
        ("V3_M1_NoTP_VolFilter_All", "OOS", ":", "s", "#dd6b20"),
    ]

    for var, split, ls, mk, col in styles:
        sub = frontier_df[(frontier_df["Variant"] == var) & (frontier_df["Split"] == split)]
        sub = sub.set_index("Scenario").reindex(scen_order)
        short_lbl = f"{'V1' if var.startswith('V1') else 'V3'} ({split})"
        ax1.plot(x, sub["PF"].values, linestyle=ls, marker=mk, color=col, linewidth=1.6 if split == "Full" else 1.2, label=short_lbl)
        ax2.plot(x, sub["Sharpe"].values, linestyle=ls, marker=mk, color=col, linewidth=1.6 if split == "Full" else 1.2, label=short_lbl)

    ax1.axhline(1.0, color="black", linewidth=0.9, linestyle="-")
    ax1.axhline(1.05, color="gray", linewidth=0.8, linestyle="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scen_order, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylabel("Profit Factor")
    ax1.set_title("Execution Frontier: Profit Factor vs. Slippage & Cost")
    ax1.legend(fontsize=8, loc="best", ncol=2)
    ax1.grid(True, alpha=0.28)

    ax2.axhline(0.0, color="black", linewidth=0.9, linestyle="-")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scen_order, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylabel("Sharpe Ratio")
    ax2.set_title("Execution Frontier: Sharpe Ratio vs. Slippage & Cost")
    ax2.legend(fontsize=8, loc="best", ncol=2)
    ax2.grid(True, alpha=0.28)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    t0 = time.perf_counter()
    print(f"Loading {_DATA_PATH} ...", flush=True)
    df = load_m1_parquet(_DATA_PATH)
    arrays = dataframe_to_arrays(df)
    server_time = utc_ns_to_server_components(arrays["timestamps_ns"], DEFAULT_SERVER_TZ)
    n_bars = int(len(df))
    start_utc = str(df["timestamp"].iloc[0])
    end_utc = str(df["timestamp"].iloc[-1])
    del df

    print(f"Loaded {n_bars:,} M1 bars in {time.perf_counter() - t0:.1f}s", flush=True)

    # Built-in zero-lookahead check for V1 and V3
    _verify_zero_lookahead(arrays, server_time)
    print("Zero look-ahead verification PASSED for V1 and V3.", flush=True)

    full_cost = get_cost_spec("XAUUSD")
    split_ts = pd.Timestamp(_OOS_SPLIT_UTC, tz="UTC")
    split_ns = int(split_ts.as_unit("ns").value)
    split_idx = int(np.searchsorted(arrays["timestamps_ns"], split_ns, side="left"))

    # Causal H1 features (shared across default 175h candidates)
    h1_175 = compute_causal_h1_features(arrays, lookback_hours=_LOOKBACK_DEFAULT)

    sig_v1 = build_m1_breakout_signals(
        arrays, h1_175, sl_pct=_SL_TRAIL_DEFAULT, tp_pct=None,
        trail_act_pct=_SL_TRAIL_DEFAULT, trail_off_pct=_SL_TRAIL_DEFAULT,
    )
    sig_v2 = clone_signals_with_exits(
        sig_v1, arrays["open"], sl_pct=_SL_TRAIL_DEFAULT, tp_pct=None,
        trail_act_pct=_SL_TRAIL_DEFAULT, trail_off_pct=_SL_TRAIL_DEFAULT,
        allow_long=True, allow_short=False,
    )
    sig_v1_short = clone_signals_with_exits(
        sig_v1, arrays["open"], sl_pct=_SL_TRAIL_DEFAULT, tp_pct=None,
        trail_act_pct=_SL_TRAIL_DEFAULT, trail_off_pct=_SL_TRAIL_DEFAULT,
        allow_long=False, allow_short=True,
    )
    sig_v3 = build_m1_volfilter_signals(
        arrays, h1_175, sl_pct=_SL_TRAIL_DEFAULT,
        trail_act_pct=_SL_TRAIL_DEFAULT, trail_off_pct=_SL_TRAIL_DEFAULT,
    )
    sig_v4 = clone_signals_with_exits(
        sig_v3, arrays["open"], sl_pct=_SL_TRAIL_DEFAULT, tp_pct=None,
        trail_act_pct=_SL_TRAIL_DEFAULT, trail_off_pct=_SL_TRAIL_DEFAULT,
        allow_long=True, allow_short=False,
    )

    candidates = [
        ("V1_M1_NoTP_All", sig_v1),
        ("V2_M1_NoTP_LongOnly", sig_v2),
        ("V3_M1_NoTP_VolFilter_All", sig_v3),
        ("V4_M1_NoTP_VolFilter_LongOnly", sig_v4),
    ]

    # ------------------------------------------------------------------
    # SECTION 1: IS / OOS / Full comparison (1.0x Cost)
    # ------------------------------------------------------------------
    print("Running Section 1: IS / OOS / Full comparison ...", flush=True)
    comp_rows = []
    sims_full: dict[str, SimulationResult] = {}
    metrics_map: dict[tuple[str, str], PerformanceMetrics] = {}

    for name, sig in candidates:
        for split_lbl, s_i, e_i in [
            ("IS (2016-2021)", 0, split_idx),
            ("OOS (2022-2026)", split_idx, n_bars),
            ("Full (2016-2026)", 0, n_bars),
        ]:
            arr_s, st_s, sig_s = slice_inputs(arrays, server_time, sig, s_i, e_i)
            sim = run_simulation(arr_s, st_s, sig_s, full_cost, cost_multiplier=1.0)
            m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
            comp_rows.append(_metrics_row(name, split_lbl, m))
            metrics_map[(name, split_lbl)] = m
            if split_lbl == "Full (2016-2026)":
                sims_full[name] = sim
    comp_df = pd.DataFrame(comp_rows)

    # V1 Long / Short decomposition + 2016-2026 yearly table
    sim_v1_all = sims_full["V1_M1_NoTP_All"]
    sim_v1_long = run_simulation(arrays, server_time, sig_v2, full_cost, cost_multiplier=1.0)
    sim_v1_short = run_simulation(arrays, server_time, sig_v1_short, full_cost, cost_multiplier=1.0)

    v1_ls_rows = []
    for lbl, sim in [("All", sim_v1_all), ("Long-Only", sim_v1_long), ("Short-Only", sim_v1_short)]:
        m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
        v1_ls_rows.append(_metrics_row(f"V1_{lbl}", "Full (2016-2026)", m))
    v1_ls_df = pd.DataFrame(v1_ls_rows)

    m_v1_all = metrics_map[("V1_M1_NoTP_All", "Full (2016-2026)")]
    m_v1_long = compute_metrics(sim_v1_long.trades, sim_v1_long.daily_returns, bar_max_drawdown=sim_v1_long.bar_max_drawdown)
    m_v1_short = compute_metrics(sim_v1_short.trades, sim_v1_short.daily_returns, bar_max_drawdown=sim_v1_short.bar_max_drawdown)

    v1_yearly = pd.DataFrame(
        {
            "Year": m_v1_all.yearly_table["year"].astype(int),
            "Return%": m_v1_all.yearly_table["return_pct"].to_numpy(),
            "Trades": m_v1_all.yearly_table["trades"].astype(int).to_numpy(),
            "WR%": m_v1_all.yearly_table["win_rate_pct"].to_numpy(),
            "PF": m_v1_all.yearly_table["profit_factor"].to_numpy(),
            "MaxDD%": m_v1_all.yearly_table["max_dd_pct"].to_numpy(),
            "Long_Ret%": m_v1_long.yearly_table["return_pct"].to_numpy(),
            "Short_Ret%": m_v1_short.yearly_table["return_pct"].to_numpy(),
        }
    )

    # ------------------------------------------------------------------
    # SECTION 2: Execution Frontier (V1 & V3 across 6 cost specs)
    # ------------------------------------------------------------------
    print("Running Section 2: Execution Frontier (36 runs) ...", flush=True)
    cost_scenarios: list[tuple[str, InstrumentCostSpec, float]] = [
        ("0.0x", full_cost, 0.0),
        ("1.0x", full_cost, 1.0),
        ("HighSlip_15", InstrumentCostSpec("XAUUSD", 0.01, 25.0, 15.0, full_cost.commission, full_cost.swap_long_daily, full_cost.swap_short_daily, full_cost.swap_3x_weekday), 1.0),
        ("HighSlip_25", InstrumentCostSpec("XAUUSD", 0.01, 25.0, 25.0, full_cost.commission, full_cost.swap_long_daily, full_cost.swap_short_daily, full_cost.swap_3x_weekday), 1.0),
        ("1.5x", full_cost, 1.5),
        ("2.0x", full_cost, 2.0),
    ]

    frontier_rows = []
    for var_name, sig in [("V1_M1_NoTP_All", sig_v1), ("V3_M1_NoTP_VolFilter_All", sig_v3)]:
        for split_lbl, s_i, e_i in [("Full", 0, n_bars), ("IS", 0, split_idx), ("OOS", split_idx, n_bars)]:
            arr_s, st_s, sig_s = slice_inputs(arrays, server_time, sig, s_i, e_i)
            for sc_name, c_spec, c_mult in cost_scenarios:
                sim = run_simulation(arr_s, st_s, sig_s, c_spec, cost_multiplier=c_mult)
                m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
                _, _, py_str = _profitable_years_label(m)
                frontier_rows.append(
                    {
                        "Variant": var_name,
                        "Split": split_lbl,
                        "Scenario": sc_name,
                        "Trades": m.total_trades,
                        "WR%": m.win_rate * 100.0,
                        "PF": m.profit_factor,
                        "Total_Ret%": m.total_return * 100.0,
                        "CAGR%": m.cagr * 100.0,
                        "Sharpe": m.sharpe,
                        "MaxDD%": m.max_drawdown * 100.0,
                        "Prof_Years": py_str,
                        "Avg_bps": m.avg_trade_return * 10_000.0,
                        "t_stat": m.t_stat,
                        "p_val": m.p_value,
                    }
                )
    frontier_df = pd.DataFrame(frontier_rows)

    # ------------------------------------------------------------------
    # SECTION 3: 3x3 Plateau / Overfitting Check (V1, 1.0x Full)
    # ------------------------------------------------------------------
    print("Running Section 3: 3x3 Plateau Check ...", flush=True)
    lookbacks = [125, 175, 225]
    pcts = [0.004, 0.005, 0.006]
    plateau_rows = []
    pf_grid: dict[tuple, float] = {}
    sh_grid: dict[tuple, float] = {}

    for lb in lookbacks:
        h1_lb = h1_175 if lb == 175 else compute_causal_h1_features(arrays, lookback_hours=lb)
        for p in pcts:
            p_lbl = f"{p * 100:.2f}%"
            sig_g = build_m1_breakout_signals(arrays, h1_lb, sl_pct=p, tp_pct=None, trail_act_pct=p, trail_off_pct=p)
            sim_g = run_simulation(arrays, server_time, sig_g, full_cost, cost_multiplier=1.0)
            m_g = compute_metrics(sim_g.trades, sim_g.daily_returns, bar_max_drawdown=sim_g.bar_max_drawdown)
            _, _, py_str = _profitable_years_label(m_g)
            pf_grid[(f"{lb}h", p_lbl)] = m_g.profit_factor
            sh_grid[(f"{lb}h", p_lbl)] = m_g.sharpe
            plateau_rows.append(
                {
                    "Lookback_h": lb,
                    "SL_Trail%": p_lbl,
                    "Trades": m_g.total_trades,
                    "WR%": m_g.win_rate * 100.0,
                    "PF": m_g.profit_factor,
                    "Total_Ret%": m_g.total_return * 100.0,
                    "Sharpe": m_g.sharpe,
                    "MaxDD%": m_g.max_drawdown * 100.0,
                    "Prof_Years": py_str,
                    "t_stat": m_g.t_stat,
                    "p_val": m_g.p_value,
                }
            )
    plateau_df = pd.DataFrame(plateau_rows)

    # ------------------------------------------------------------------
    # SECTION 4: Tail Risk & Prop-Firm Metrics (V1..V4, 1.0x Full)
    # ------------------------------------------------------------------
    print("Running Section 4: Tail Risk & Monte Carlo (1,000 iters each) ...", flush=True)
    tail_rows = []
    tail_map: dict[str, dict] = {}
    for name, _ in candidates:
        sim = sims_full[name]
        m = metrics_map[(name, "Full (2016-2026)")]
        rets = np.asarray(sim.trades["net_return"], dtype=np.float64)
        worst_trade = float(rets.min() * 100.0) if rets.size > 0 else 0.0
        max_streak = _max_losing_streak(rets)
        worst_eod_day = float(sim.daily_returns.min() * 100.0) if not sim.daily_returns.empty else 0.0
        worst_mtm_loss, worst_mtm_date = _compute_exact_worst_day_mtm(arrays, server_time, sim, full_cost, 1.0)
        mc = run_monte_carlo_bootstrap(rets, n_iterations=1000, seed=42)
        rec_str = (
            f"{m.max_dd_recovery_days}d"
            if (m.dd_recovered and m.max_dd_recovery_days is not None)
            else f">{m.max_dd_recovery_days}d (unrec)"
        )
        row = {
            "Variant": name,
            "Worst_Trade%": worst_trade,
            "CVaR_5%": m.cvar_5 * 100.0,
            "Max_Lose_Streak": max_streak,
            "Worst_Day_EOD%": worst_eod_day,
            "Worst_Day_MTM%": worst_mtm_loss * 100.0,
            "Worst_Day_Date": str(worst_mtm_date),
            "MaxDD%": m.max_drawdown * 100.0,
            "Recovery": rec_str,
            "MC_Med_DD%": mc.median_dd * 100.0,
            "MC_P95_DD%": mc.p95_worst_dd * 100.0,
            "MC_CI95_High%": mc.ci95_high_dd * 100.0,
        }
        tail_rows.append(row)
        tail_map[name] = row
    tail_df = pd.DataFrame(tail_rows)

    # ------------------------------------------------------------------
    # PASS / FAIL Scorecard
    # ------------------------------------------------------------------
    n_plateau_pass = int((plateau_df["PF"] > 1.05).sum())
    score_rows = []
    for name, _ in candidates:
        m_is = metrics_map[(name, "IS (2016-2021)")]
        m_oos = metrics_map[(name, "OOS (2022-2026)")]
        m_full = metrics_map[(name, "Full (2016-2026)")]
        t_row = tail_map[name]

        g_is = (m_is.profit_factor >= 1.05) and (m_is.total_return > 0.0)
        g_oos = (m_oos.profit_factor >= 1.15) and (m_oos.sharpe >= 0.50)
        g_stat = (m_full.t_stat >= 1.96) and (m_full.p_value <= 0.05)
        g_plat = n_plateau_pass >= 7
        g_risk = (t_row["Worst_Day_MTM%"] > -4.0) and (t_row["MC_P95_DD%"] <= 25.0)

        if name in ("V1_M1_NoTP_All", "V3_M1_NoTP_VolFilter_All"):
            sub_f = frontier_df[(frontier_df["Variant"] == name) & (frontier_df["Split"] == "Full")].set_index("Scenario")
            hs15_pf = float(sub_f.loc["HighSlip_15", "PF"])
            c15_pf = float(sub_f.loc["1.5x", "PF"])
            g_exec = (hs15_pf >= 1.05) and (c15_pf >= 1.05)
            exec_lbl = f"{'PASS' if g_exec else 'FAIL'} (HS15={hs15_pf:.2f}, 1.5x={c15_pf:.2f})"
        else:
            g_exec = None
            exec_lbl = "N/A"

        core_checks = [g_is, g_oos, g_stat, g_plat, g_risk] + ([g_exec] if g_exec is not None else [])
        n_ok = sum(1 for x in core_checks if x)
        if n_ok == len(core_checks):
            verdict = "PASS"
        elif n_ok >= len(core_checks) - 1 and g_oos and g_risk and g_stat:
            verdict = "CONDITIONAL PASS"
        else:
            verdict = "FAIL"

        score_rows.append(
            {
                "Variant": name,
                "IS_Edge": "PASS" if g_is else "FAIL",
                "OOS_Edge": "PASS" if g_oos else "FAIL",
                "Stat_Sig": "PASS" if g_stat else "FAIL",
                "Exec_Frontier": exec_lbl,
                "Plateau_3x3": f"{'PASS' if g_plat else 'FAIL'} ({n_plateau_pass}/9)",
                "Prop_Risk": "PASS" if g_risk else "FAIL",
                "Verdict": verdict,
            }
        )
    score_df = pd.DataFrame(score_rows)

    # ------------------------------------------------------------------
    # Write Charts & Markdown Report
    # ------------------------------------------------------------------
    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    p_eq = _REPORTS_DIR / "gold_m1_equity_is_oos.png"
    p_fr = _REPORTS_DIR / "gold_m1_slippage_frontier.png"
    _plot_equity_is_oos(sims_full, split_ts, p_eq)
    _plot_slippage_frontier(frontier_df, p_fr)

    md_lines = [
        "# Gold (`XAUUSD`) Final Stress-Test & Validation: `M1_close + no_tp_trail_0.50%`",
        "",
        f"- **Dataset:** `data/parquet/XAUUSD_M1.parquet` (`{n_bars:,}` M1 bars, `{start_utc}` → `{end_utc}`)",
        f"- **Broker Server TZ:** `{DEFAULT_SERVER_TZ}` (EET/EEST, DST-aware)",
        f"- **Engine:** Production `engine.simulator.run_simulation` (SL-before-TP, zero look-ahead verified for `V1` & `V3`)",
        f"- **IS / OOS Split:** IS `< 2022-01-01 UTC` (`2016–2021`) | OOS `>= 2022-01-01 UTC` (`2022–2026`)",
        f"- **Volatility Filter (`V3`, `V4`):** Strictly shifted completed H1 `ATR(24) > rolling 30d median(ATR(24))` (`shift(1)`)",
        "",
        "## Executive `PASS / FAIL` Scorecard",
        "",
        "_Gates: IS (`PF >= 1.05, Ret > 0`), OOS (`PF >= 1.15, Sharpe >= 0.50`), Stat Sig (`t >= 1.96, p <= 0.05`), Exec Frontier (`HS15 PF >= 1.05 & 1.5x PF >= 1.05`), Plateau (`>=7/9 PF > 1.05`), Prop Risk (`Worst Daily MTM > -4.0% & MC P95 DD <= 25.0%`)._",
        "",
        _df_to_md(score_df),
        "",
        "## 1. Strict IS (`2016–2021`) vs. OOS (`2022–2026`) vs. Full (`2016–2026`) (`1.0x` Cost)",
        "",
        _df_to_md(comp_df, int_cols={"Trades"}),
        "",
        "### 1.1 `V1_M1_NoTP_All` Long vs. Short Decomposition (`1.0x` Full)",
        "",
        _df_to_md(v1_ls_df, int_cols={"Trades"}),
        "",
        "### 1.2 `V1_M1_NoTP_All` Yearly Performance (`2016–2026`, `1.0x` Cost)",
        "",
        _df_to_md(v1_yearly, int_cols={"Year", "Trades"}),
        "",
        "![Equity & Drawdown IS/OOS](gold_m1_equity_is_oos.png)",
        "",
        "## 2. Execution Frontier (Breakout Slippage & Cost Stress)",
        "",
        "### 2.1 Full Period (`2016–2026`)",
        "",
        _df_to_md(frontier_df[frontier_df["Split"] == "Full"].reset_index(drop=True), int_cols={"Trades"}),
        "",
        "### 2.2 In-Sample (`2016–2021`)",
        "",
        _df_to_md(frontier_df[frontier_df["Split"] == "IS"].reset_index(drop=True), int_cols={"Trades"}),
        "",
        "### 2.3 Out-of-Sample (`2022–2026`)",
        "",
        _df_to_md(frontier_df[frontier_df["Split"] == "OOS"].reset_index(drop=True), int_cols={"Trades"}),
        "",
        "![Execution Slippage Frontier](gold_m1_slippage_frontier.png)",
        "",
        "## 3. Narrow Plateau / Overfitting Check (`V1_M1_NoTP_All`, `1.0x` Full)",
        "",
        "### 3.1 Profit Factor Matrix (`Lookback × SL/Trail%`)",
        "",
        _matrix_to_md([f"{l}h" for l in lookbacks], [f"{p * 100:.2f}%" for p in pcts], pf_grid, "Lookback"),
        "",
        "### 3.2 Sharpe Ratio Matrix (`Lookback × SL/Trail%`)",
        "",
        _matrix_to_md([f"{l}h" for l in lookbacks], [f"{p * 100:.2f}%" for p in pcts], sh_grid, "Lookback"),
        "",
        "### 3.3 Full 3×3 Grid Details",
        "",
        _df_to_md(plateau_df, int_cols={"Lookback_h", "Trades"}),
        "",
        "## 4. Tail Risk & Prop-Firm Metrics (`1.0x` Full, 1,000 MC Iterations)",
        "",
        _df_to_md(tail_df, int_cols={"Max_Lose_Streak"}),
        "",
    ]

    report_path = _REPORTS_DIR / "gold_m1_validation.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {report_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
