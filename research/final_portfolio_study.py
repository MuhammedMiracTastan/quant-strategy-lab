"""Step 1: DAX Tail-Risk Audit & Final 2-Sleeve Portfolio Study (DAX + Gold V3).

Compares:
  1. DAX 40 Turnaround Tuesday catastrophic stop variants (NoSL, 3%, 4%, 5%, 2xATR14)
     across 2016-2021 Sub-Period, 2022-2026 Sub-Period* (not true OOS), Full (2016-2026),
     and cost stress (1x/1.5x/2x).
  2. Final 2-Sleeve portfolios (DAX + Gold V3: Equal Weight, Bounded 20-80% Rolling 60d RP,
     VolTarget 10%, Capped-SL Rolling RP) vs Baseline 3-Sleeve RP (DAX + Gold H1 + USDJPY).

Does NOT modify ``strategies/``, ``engine/``, or ``tests/``.
Strictly enforces zero look-ahead bias (shift(1)), SL-before-TP, and Europe/Athens DST.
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

# Allow running directly as `python research/final_portfolio_study.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analytics.metrics import (
    PerformanceMetrics,
    compute_drawdown_series,
    compute_metrics,
    format_underwater_days,
)
from analytics.multiple_testing import (
    N_FAMILY_DAX,
    N_FAMILY_GOLD,
    N_FAMILY_USDJPY,
    N_REPO_TOTAL,
    bonferroni_adjust,
    build_variant_inventory_df,
    classify_bonferroni_verdict,
)
from analytics.robustness import run_monte_carlo_block_bootstrap, run_monte_carlo_bootstrap
from data.loader import dataframe_to_arrays, load_m1_parquet
from engine.costs import get_cost_spec
from engine.simulator import (
    ACTION_MARKET_LONG,
    SimulationResult,
    _unrealized_net_return,
    build_effective_ask_arrays,
    run_simulation,
)
from engine.timezone import DEFAULT_SERVER_TZ, ServerTimeArrays, utc_ns_to_server_components
from research.gold_deep_dive import (
    _df_to_md,
    _profitable_years_label,
    compute_causal_h1_features,
    slice_inputs,
)
from research.gold_m1_validation import build_m1_volfilter_signals
from research.multiple_testing_audit import run_full_60_variant_audit
from strategies import (
    channel_breakout_signals,
    daily_range_breakout_signals,
    turnaround_tuesday_signals,
)
from strategies.base import SignalArrays

_DATA_DIR = Path("data/parquet")
_REPORTS_DIR = Path("reports")
_OOS_SPLIT_UTC = "2022-01-01 00:00:00"


# ---------------------------------------------------------------------------
# Numba daily intraday-low MTM tracker (for exact Bar_MTM_DD & Worst_Day_MTM)
# ---------------------------------------------------------------------------


@numba.njit
def compute_daily_intraday_low_returns_core(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    ask_high: np.ndarray,
    ask_close: np.ndarray,
    server_date_id: np.ndarray,
    server_weekday: np.ndarray,
    trade_entry_idx: np.ndarray,
    trade_exit_idx: np.ndarray,
    trade_direction: np.ndarray,
    trade_raw_entry: np.ndarray,
    trade_net_return: np.ndarray,
    slippage_price: float,
    commission_rate: float,
    swap_long_daily: float,
    swap_short_daily: float,
    swap_3x_weekday: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(unique_dates, day_intraday_low_return)`` using executable Bid/Ask MTM.

    Long adverse = Bid low, EOD = Bid close; Short adverse = Ask high, EOD = Ask close.
    Spread is already embedded in Bid/Ask prices and never deducted a second time.
    """
    n = high.shape[0]
    n_tr = trade_entry_idx.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)

    n_days = 1
    for i in range(1, n):
        if server_date_id[i] != server_date_id[i - 1]:
            n_days += 1

    unique_dates = np.empty(n_days, dtype=np.int32)
    day_low_rets = np.zeros(n_days, dtype=np.float64)

    if n_tr == 0:
        d_idx = 0
        unique_dates[0] = server_date_id[0]
        for i in range(1, n):
            if server_date_id[i] != unique_dates[d_idx]:
                d_idx += 1
                unique_dates[d_idx] = server_date_id[i]
        return unique_dates, day_low_rets

    realized_eq = 1.0
    day_start_eq = 1.0
    day_min_eq = 1.0
    prev_eq_eod = 1.0
    cur_date = server_date_id[0]
    d_idx = 0
    unique_dates[0] = cur_date

    t_idx = 0
    swap_cost = 0.0

    for i in range(n):
        if i > 0 and server_date_id[i] != cur_date:
            if day_start_eq > 0.0:
                val = day_min_eq / day_start_eq - 1.0
                day_low_rets[d_idx] = val if val < 0.0 else 0.0

            if t_idx < n_tr and trade_entry_idx[t_idx] < i and i <= trade_exit_idx[t_idx]:
                if server_date_id[i] > cur_date:
                    days_mult = 3.0 if server_weekday[i - 1] == swap_3x_weekday else 1.0
                    s_rate = swap_long_daily if trade_direction[t_idx] == 1 else swap_short_daily
                    swap_cost -= s_rate * trade_raw_entry[t_idx] * days_mult
                day_start_eq = prev_eq_eod
            else:
                day_start_eq = realized_eq

            day_min_eq = day_start_eq
            d_idx += 1
            cur_date = server_date_id[i]
            unique_dates[d_idx] = cur_date

        if t_idx < n_tr and i >= trade_entry_idx[t_idx]:
            d = trade_direction[t_idx]
            re = trade_raw_entry[t_idx]
            if i == trade_entry_idx[t_idx]:
                swap_cost = 0.0

            if i == trade_exit_idx[t_idx]:
                realized_eq = max(0.0, realized_eq * (1.0 + trade_net_return[t_idx]))
                if realized_eq < day_min_eq:
                    day_min_eq = realized_eq
                prev_eq_eod = realized_eq
                swap_cost = 0.0
                t_idx += 1
            else:
                adv_px = low[i] if d == 1 else ask_high[i]
                unr_adv = _unrealized_net_return(
                    adv_px, d, re, slippage_price, commission_rate, swap_cost
                )
                eq_adv = max(0.0, realized_eq * (1.0 + unr_adv))
                if eq_adv < day_min_eq:
                    day_min_eq = eq_adv

                eod_px = close[i] if d == 1 else ask_close[i]
                unr_close = _unrealized_net_return(
                    eod_px, d, re, slippage_price, commission_rate, swap_cost
                )
                prev_eq_eod = max(0.0, realized_eq * (1.0 + unr_close))
        else:
            prev_eq_eod = realized_eq

    if day_start_eq > 0.0:
        val = day_min_eq / day_start_eq - 1.0
        day_low_rets[d_idx] = val if val < 0.0 else 0.0

    return unique_dates, day_low_rets


def get_daily_intraday_low_series(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays,
    sim: SimulationResult,
    cost_spec,
    cost_multiplier: float = 1.0,
) -> pd.Series:
    """Wrapper returning a DateTimeIndex-aligned Series of worst intraday MTM returns."""
    base_spread_price = float(cost_spec.spread_pts * cost_spec.point_size)
    _, slippage_price, comm_rate, swap_l, swap_s, swap_3x = (
        cost_spec.to_kernel_params(cost_multiplier)
    )
    _, ask_h, _, ask_c = build_effective_ask_arrays(arrays, base_spread_price, cost_multiplier)
    tr = sim.trades
    u_dates, low_rets = compute_daily_intraday_low_returns_core(
        arrays["high"],
        arrays["low"],
        arrays["close"],
        ask_h,
        ask_c,
        server_time.server_date_id,
        server_time.weekday,
        np.ascontiguousarray(tr["entry_idx"], dtype=np.int64) if len(tr) else np.empty(0, dtype=np.int64),
        np.ascontiguousarray(tr["exit_idx"], dtype=np.int64) if len(tr) else np.empty(0, dtype=np.int64),
        np.ascontiguousarray(tr["direction"], dtype=np.int8) if len(tr) else np.empty(0, dtype=np.int8),
        np.ascontiguousarray(tr["raw_entry_price"], dtype=np.float64) if len(tr) else np.empty(0, dtype=np.float64),
        np.ascontiguousarray(tr["net_return"], dtype=np.float64) if len(tr) else np.empty(0, dtype=np.float64),
        slippage_price,
        comm_rate,
        swap_l,
        swap_s,
        swap_3x,
    )
    idx = pd.to_datetime(u_dates.astype(str), format="%Y%m%d")
    s = pd.Series(low_rets, index=idx, dtype=np.float64)
    # Conservatively bound by EOD daily return as well
    if not sim.daily_returns.empty:
        aligned_eod = sim.daily_returns.reindex(idx).fillna(0.0)
        s = np.minimum(s, aligned_eod)
    return s


# ---------------------------------------------------------------------------
# DAX causal daily ATR(14) & catastrophic stop signal builders
# ---------------------------------------------------------------------------


def compute_causal_daily_atr(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays,
    window: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly shifted completed daily ATR(window) mapped to server day index.

    Returns ``(bar_day_idx, shifted_day_atr)`` where ``shifted_day_atr[d]``
    uses completed server days ``<= d - 1`` (zero look-ahead).
    """
    high = arrays["high"]
    low = arrays["low"]
    close = arrays["close"]
    date_id = server_time.server_date_id
    n = close.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    day_change = np.empty(n, dtype=np.bool_)
    day_change[0] = True
    day_change[1:] = date_id[1:] != date_id[:-1]

    bar_day_idx = np.cumsum(day_change, dtype=np.int64) - 1
    d_starts = np.flatnonzero(day_change)
    d_ends = np.empty_like(d_starts)
    d_ends[:-1] = d_starts[1:] - 1
    d_ends[-1] = n - 1

    d_high = np.maximum.reduceat(high, d_starts)
    d_low = np.minimum.reduceat(low, d_starts)
    d_close = close[d_ends]

    tr = np.empty_like(d_high)
    tr[0] = d_high[0] - d_low[0]
    prev_c = d_close[:-1]
    tr[1:] = np.maximum(
        d_high[1:] - d_low[1:],
        np.maximum(np.abs(d_high[1:] - prev_c), np.abs(d_low[1:] - prev_c)),
    )
    shifted_atr = pd.Series(tr).rolling(window, min_periods=window).mean().shift(1).to_numpy(dtype=np.float64)
    return np.ascontiguousarray(bar_day_idx, dtype=np.int64), np.ascontiguousarray(shifted_atr, dtype=np.float64)


def apply_dax_stop(
    base_sig: SignalArrays,
    open_: np.ndarray,
    stop_pct: float | None = None,
    atr_mult: float | None = None,
    bar_day_idx: np.ndarray | None = None,
    shifted_day_atr: np.ndarray | None = None,
) -> SignalArrays:
    """Clone DAX Turnaround Tuesday signals with optional fixed-% or daily-ATR stop."""
    n = len(base_sig)
    long_sl = np.full(n, np.nan, dtype=np.float64)
    entry_idxs = np.flatnonzero(base_sig.action_type == ACTION_MARKET_LONG)

    if stop_pct is not None:
        long_sl[entry_idxs] = open_[entry_idxs] * (1.0 - stop_pct)
    elif atr_mult is not None:
        assert bar_day_idx is not None and shifted_day_atr is not None
        for idx in entry_idxs:
            atr_val = shifted_day_atr[bar_day_idx[idx]]
            if np.isfinite(atr_val) and atr_val > 0.0:
                long_sl[idx] = open_[idx] - atr_mult * atr_val

    return SignalArrays(
        action_type=base_sig.action_type.copy(),
        buy_stop_price=base_sig.buy_stop_price.copy(),
        sell_stop_price=base_sig.sell_stop_price.copy(),
        long_sl_price=long_sl,
        long_tp_price=base_sig.long_tp_price.copy(),
        short_sl_price=base_sig.short_sl_price.copy(),
        short_tp_price=base_sig.short_tp_price.copy(),
        trail_activation_dist=base_sig.trail_activation_dist.copy(),
        trail_offset_dist=base_sig.trail_offset_dist.copy(),
        force_exit=base_sig.force_exit.copy(),
        cancel_pending=base_sig.cancel_pending.copy(),
    )


def _verify_dax_atr_zero_lookahead(arrays: dict[str, np.ndarray], server_time: ServerTimeArrays) -> None:
    """Verify DAX_SL_2xATR14 signals on [0..t] are invariant to future shocks."""
    slice_n = min(150_000, arrays["open"].shape[0])
    sub = {k: v[:slice_n].copy() for k, v in arrays.items()}
    st_sub = ServerTimeArrays(
        weekday=server_time.weekday[:slice_n].copy(),
        hour=server_time.hour[:slice_n].copy(),
        minute=server_time.minute[:slice_n].copy(),
        minute_of_day=server_time.minute_of_day[:slice_n].copy(),
        server_date_id=server_time.server_date_id[:slice_n].copy(),
        tz_name=server_time.tz_name,
    )
    base_orig = turnaround_tuesday_signals(sub, st_sub, sma_days=40)
    bdi_o, atr_o = compute_causal_daily_atr(sub, st_sub, window=14)
    sig_orig = apply_dax_stop(base_orig, sub["open"], atr_mult=2.0, bar_day_idx=bdi_o, shifted_day_atr=atr_o)

    for t in [70_000, 110_000]:
        if t >= slice_n - 5:
            continue
        pert = {k: v.copy() for k, v in sub.items()}
        pert["high"][t] = pert["high"][t] + 1500.0
        pert["low"][t] = max(1.0, pert["low"][t] - 1500.0)
        pert["close"][t] = pert["open"][t] + 600.0
        for col in ("open", "high", "low", "close"):
            pert[col][t + 1 :] = pert[col][t + 1 :] * 1.40

        base_p = turnaround_tuesday_signals(pert, st_sub, sma_days=40)
        bdi_p, atr_p = compute_causal_daily_atr(pert, st_sub, window=14)
        sig_p = apply_dax_stop(base_p, pert["open"], atr_mult=2.0, bar_day_idx=bdi_p, shifted_day_atr=atr_p)
        np.testing.assert_array_equal(sig_orig.action_type[: t + 1], sig_p.action_type[: t + 1])
        np.testing.assert_array_equal(sig_orig.long_sl_price[: t + 1], sig_p.long_sl_price[: t + 1])


# ---------------------------------------------------------------------------
# Portfolio builder (strictly shift(1) zero-lookahead rolling RP)
# ---------------------------------------------------------------------------


@dataclass
class PortfolioBundle:
    name: str
    split: str
    daily_returns: pd.Series
    daily_equity: pd.Series
    weights: pd.DataFrame
    metrics: PerformanceMetrics
    bar_mtm_dd: float
    worst_day_mtm: float
    cvar_5_daily: float
    prof_years: str


def _compute_conservative_bar_dd_and_worst_day(
    port_daily_ret: pd.Series,
    port_low_ret: pd.Series,
) -> tuple[float, float]:
    """Compute conservative intraday combined Max DD and Worst Day MTM loss."""
    if port_daily_ret.empty:
        return 0.0, 0.0
    eod_r = port_daily_ret.to_numpy(dtype=np.float64)
    low_r = np.minimum(port_low_ret.to_numpy(dtype=np.float64), eod_r)
    worst_day = float(low_r.min())

    prev_eq = 1.0
    peak_eq = 1.0
    max_dd = 0.0
    for i in range(eod_r.shape[0]):
        intraday_eq = max(0.0, prev_eq * (1.0 + low_r[i]))
        if peak_eq > 0.0:
            dd = (peak_eq - intraday_eq) / peak_eq
            if dd > max_dd:
                max_dd = dd
        curr_eq = max(0.0, prev_eq * (1.0 + eod_r[i]))
        if curr_eq > peak_eq:
            peak_eq = curr_eq
        if peak_eq > 0.0:
            dd_eod = (peak_eq - curr_eq) / peak_eq
            if dd_eod > max_dd:
                max_dd = dd_eod
        prev_eq = curr_eq
    return float(max_dd), worst_day


def _daily_cvar_5(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna().to_numpy(dtype=np.float64)
    if r.size == 0:
        return 0.0
    k = max(1, int(np.ceil(0.05 * r.size)))
    return float(np.sort(r)[:k].mean())


def build_portfolio_bundle(
    name: str,
    split: str,
    sleeve_returns: dict[str, pd.Series],
    sleeve_low_returns: dict[str, pd.Series],
    mode: str,
    vol_window: int = 60,
    min_bound: float = 0.20,
    max_bound: float = 0.80,
    target_vol: float | None = None,
    max_leverage: float = 3.0,
    periods_per_year: int = 252,
) -> PortfolioBundle:
    """Build zero-lookahead portfolio with exact conservative intraday DD tracking.

    ``mode`` in ``{"equal", "rolling_rp_bounded", "rolling_rp"}``.
    """
    aligned = pd.DataFrame(sleeve_returns).sort_index().fillna(0.0)
    aligned_low = pd.DataFrame(sleeve_low_returns).reindex(aligned.index).fillna(0.0)
    cols = list(aligned.columns)
    k = len(cols)

    if mode == "equal":
        base_w = pd.DataFrame(1.0 / k, index=aligned.index, columns=cols)
    else:
        # Strictly lagged rolling volatility (expanding fallback during initial warmup)
        roll_vol = aligned.rolling(window=vol_window, min_periods=min(20, vol_window)).std(ddof=1)
        exp_vol = aligned.expanding(min_periods=5).std(ddof=1)
        est_vol = roll_vol.fillna(exp_vol).shift(1)

        inv_vol = pd.DataFrame(0.0, index=aligned.index, columns=cols)
        for c in cols:
            v = est_vol[c]
            valid = v.notna() & (v > 1e-8)
            inv_vol.loc[valid, c] = 1.0 / v.loc[valid]

        inv_sum = inv_vol.sum(axis=1)
        base_w = inv_vol.div(inv_sum.replace(0.0, np.nan), axis=0)
        # During very initial warmup before any sleeve has 5 obs -> equal weight
        base_w = base_w.fillna(1.0 / k)

        if mode == "rolling_rp_bounded" and k == 2:
            # Clamp sleeve 0 (DAX) to [20%, 80%]; sleeve 1 (Gold V3) = 1 - w0
            w0 = base_w[cols[0]].clip(min_bound, max_bound)
            base_w = pd.DataFrame({cols[0]: w0, cols[1]: 1.0 - w0}, index=aligned.index)
        elif mode == "rolling_rp_bounded" and k > 2:
            base_w = base_w.clip(min_bound, max_bound)
            base_w = base_w.div(base_w.sum(axis=1), axis=0)

    raw_ret = (base_w * aligned).sum(axis=1)
    if target_vol is not None:
        p_roll_vol = raw_ret.rolling(window=vol_window, min_periods=min(20, vol_window)).std(ddof=1)
        p_exp_vol = raw_ret.expanding(min_periods=5).std(ddof=1)
        ann_pvol = p_roll_vol.fillna(p_exp_vol).shift(1) * np.sqrt(float(periods_per_year))
        scale = pd.Series(1.0, index=aligned.index, dtype=np.float64)
        valid_p = ann_pvol.notna() & (ann_pvol > 1e-8)
        scale.loc[valid_p] = (target_vol / ann_pvol.loc[valid_p]).clip(0.0, max_leverage)
        weights = base_w.mul(scale, axis=0)
    else:
        weights = base_w

    port_ret = (weights * aligned).sum(axis=1)
    port_ret.name = name
    port_low_ret = (weights * aligned_low).sum(axis=1)
    port_eq = (1.0 + port_ret).cumprod()
    port_eq.name = name

    bar_mtm_dd, worst_day_mtm = _compute_conservative_bar_dd_and_worst_day(port_ret, port_low_ret)
    m = compute_metrics(None, port_ret, bar_max_drawdown=bar_mtm_dd, periods_per_year=periods_per_year)
    _, _, py_str = _profitable_years_label(m)

    return PortfolioBundle(
        name=name,
        split=split,
        daily_returns=port_ret,
        daily_equity=port_eq,
        weights=weights,
        metrics=m,
        bar_mtm_dd=bar_mtm_dd,
        worst_day_mtm=worst_day_mtm,
        cvar_5_daily=_daily_cvar_5(port_ret),
        prof_years=py_str,
    )


def _portfolio_row(pb: PortfolioBundle) -> dict:
    m = pb.metrics
    rec = (
        f"{m.max_dd_recovery_days}d"
        if (m.dd_recovered and m.max_dd_recovery_days is not None)
        else f">{m.max_dd_recovery_days}d (unrec)"
    )
    uw = format_underwater_days(m.max_underwater_days, m.max_underwater_unrecovered)
    return {
        "Portfolio": pb.name,
        "Split": pb.split,
        "Total_Ret%": m.total_return * 100.0,
        "CAGR%": m.cagr * 100.0,
        "Sharpe": m.sharpe,
        "Sortino": m.sortino,
        "Calmar": m.calmar,
        "Realized_DD%": m.daily_max_drawdown * 100.0,
        "Bar_MTM_DD%": pb.bar_mtm_dd * 100.0,
        "Recovery_Days": rec,
        "Max_UW": uw,
        "Worst_Day_MTM%": pb.worst_day_mtm * 100.0,
        "CVaR_5%": pb.cvar_5_daily * 100.0,
        "Prof_Years": pb.prof_years,
    }


def _yearly_portfolio_table(
    pb: PortfolioBundle,
    dax_ret: pd.Series,
    gold_ret: pd.Series,
    dax_col: str,
    gold_col: str,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "port": pb.daily_returns,
            "dax": dax_ret.reindex(pb.daily_returns.index).fillna(0.0),
            "gold": gold_ret.reindex(pb.daily_returns.index).fillna(0.0),
            "wdax": pb.weights[dax_col].reindex(pb.daily_returns.index).fillna(0.0),
            "wgold": pb.weights[gold_col].reindex(pb.daily_returns.index).fillna(0.0),
        }
    )
    rows = []
    for y in sorted(df.index.year.unique()):
        sub = df[df.index.year == y]
        p_eq = (1.0 + sub["port"]).cumprod()
        p_dd = float(abs(compute_drawdown_series(p_eq).min())) * 100.0
        rows.append(
            {
                "Year": int(y),
                "Port_Ret%": float((p_eq.iloc[-1] - 1.0) * 100.0),
                "DAX_Ret%": float(((1.0 + sub["dax"]).prod() - 1.0) * 100.0),
                "GoldV3_Ret%": float(((1.0 + sub["gold"]).prod() - 1.0) * 100.0),
                "Port_MaxDD%": p_dd,
                "Avg_DAX_W%": float(sub["wdax"].mean() * 100.0),
                "Avg_Gold_W%": float(sub["wgold"].mean() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def _safe_corr(a: pd.Series, b: pd.Series) -> float:
    df = pd.DataFrame({"a": a, "b": b}).fillna(0.0)
    if len(df) < 3 or df["a"].std() == 0.0 or df["b"].std() == 0.0:
        return 0.0
    return float(df["a"].corr(df["b"]))


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def _plot_dax_tail_risk(
    dax_sims_full: dict[str, SimulationResult],
    dax_full_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(12.6, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0])
    ax_eq = fig.add_subplot(gs[0, 0])
    ax_dd = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[1, :])

    colors = {
        "DAX_NoSL": "#1a202c",
        "DAX_SL_3pct": "#c53030",
        "DAX_SL_4pct": "#dd6b20",
        "DAX_SL_5pct": "#2f855a",
        "DAX_SL_2xATR14": "#2b6cb0",
    }
    for name, sim in dax_sims_full.items():
        ax_eq.plot(sim.daily_equity.index, sim.daily_equity.values, label=name, color=colors[name], linewidth=1.45)
        dd = compute_drawdown_series(sim.daily_equity) * 100.0
        ax_dd.plot(dd.index, dd.values, label=name, color=colors[name], linewidth=1.3)

    ax_eq.axhline(1.0, color="gray", linestyle=":", linewidth=0.9)
    ax_eq.set_title("DAX 40 Turnaround Tuesday: Equity Curves (1.0x Cost)")
    ax_eq.set_ylabel("Equity (Base = 1.0)")
    ax_eq.legend(fontsize=8, loc="upper left")
    ax_eq.grid(True, alpha=0.28)

    ax_dd.axhline(0.0, color="black", linewidth=0.8)
    ax_dd.set_title("DAX 40 Daily EOD Drawdown (%)")
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.legend(fontsize=8, loc="lower left")
    ax_dd.grid(True, alpha=0.28)

    labels = dax_full_df["Variant"].tolist()
    x = np.arange(len(labels))
    w = 0.20
    ax_bar.bar(x - 1.5 * w, dax_full_df["Bar_MTM_DD%"], width=w, label="Bar MTM DD%", color="#2b6cb0", alpha=0.9)
    ax_bar.bar(x - 0.5 * w, dax_full_df["MC_P95_DD%"], width=w, label="MC P95 DD%", color="#805ad5", alpha=0.88)
    ax_bar.bar(x + 0.5 * w, np.abs(dax_full_df["Worst_Trade%"]), width=w, label="|Worst Trade|%", color="#c53030", alpha=0.88)
    ax_bar.bar(x + 1.5 * w, np.abs(dax_full_df["CVaR_5%"]), width=w, label="|CVaR 5%|%", color="#dd6b20", alpha=0.88)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=9)
    ax_bar.set_ylabel("Loss / Drawdown Magnitude (%)")
    ax_bar.set_title("DAX Tail-Risk Comparison (Full 2016–2026, 1.0x Cost)")
    ax_bar.legend(ncol=4, fontsize=8.5, loc="upper right")
    ax_bar.grid(True, axis="y", alpha=0.28)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_final_portfolio_equity_dd(
    dax_eq: pd.Series,
    gold_eq: pd.Series,
    port_bundles: dict[str, PortfolioBundle],
    split_ts: pd.Timestamp,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.2, 7.8), gridspec_kw={"height_ratios": [1.35, 1.0]}, sharex=True
    )
    series_list = [
        ("DAX_NoSL (Single)", dax_eq, "#718096", ":", 1.3),
        ("Gold_V3 (Single)", gold_eq, "#d69e2e", ":", 1.4),
        ("Baseline_3Sleeve_RP_1x", port_bundles["Baseline_3Sleeve_RP_1x"].daily_equity, "#c53030", "--", 1.5),
        ("Final_2Sleeve_RollingRP", port_bundles["Final_2Sleeve_RollingRP"].daily_equity, "#1a365d", "-", 2.1),
        ("Final_2Sleeve_CappedSL_RP", port_bundles["Final_2Sleeve_CappedSL_RP"].daily_equity, "#2f855a", "-", 1.85),
    ]
    for lbl, eq, col, ls, lw in series_list:
        ax1.plot(eq.index, eq.values, label=lbl, color=col, linestyle=ls, linewidth=lw)
        dd = compute_drawdown_series(eq) * 100.0
        ax2.plot(dd.index, dd.values, label=lbl, color=col, linestyle=ls, linewidth=max(1.2, lw - 0.3))

    split_naive = split_ts.tz_convert(None)
    for ax in (ax1, ax2):
        ax.axvline(split_naive, color="black", linestyle="--", linewidth=1.2, alpha=0.8, label="2022-01-01 Split (Not True OOS)")
        ax.grid(True, alpha=0.28)

    ax1.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)
    ax1.set_title("Final Portfolio Comparison vs. Single Sleeves & Baseline 3-Sleeve (1.0x Cost, 2016–2026)")
    ax1.set_ylabel("Equity (Base = 1.0)")
    ax1.legend(loc="upper left", fontsize=8.5, ncol=2)

    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_title("Daily Mark-to-Market Drawdown (%)")
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_final_portfolio_yearly(
    yr_rp: pd.DataFrame,
    yr_capped: pd.DataFrame,
    out_path: Path,
) -> None:
    years = yr_rp["Year"].to_numpy()
    x = np.arange(len(years))
    w = 0.21
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    ax.bar(x - 1.5 * w, yr_rp["DAX_Ret%"], width=w, label="DAX_NoSL", color="#718096", alpha=0.85)
    ax.bar(x - 0.5 * w, yr_rp["GoldV3_Ret%"], width=w, label="Gold V3", color="#d69e2e", alpha=0.9)
    ax.bar(x + 0.5 * w, yr_rp["Port_Ret%"], width=w, label="Final_2Sleeve_RollingRP", color="#1a365d", alpha=0.92)
    ax.bar(x + 1.5 * w, yr_capped["Port_Ret%"], width=w, label="Final_2Sleeve_CappedSL_RP", color="#2f855a", alpha=0.88)
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(y)) for y in years])
    ax.set_ylabel("Annual Return (%)")
    ax.set_title("2016–2026 Annual Returns: DAX vs. Gold V3 vs. Final 2-Sleeve Portfolios (1.0x Cost)")
    ax.legend(ncol=4, fontsize=8.8, loc="upper left")
    ax.grid(True, axis="y", alpha=0.28)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------


def main() -> None:
    t0 = time.perf_counter()
    print("Loading 11-year M1 Parquet datasets (DEUIDXEUR, XAUUSD, USDJPY) ...", flush=True)

    dax_df = load_m1_parquet(_DATA_DIR / "DEUIDXEUR_M1.parquet")
    dax_arr = dataframe_to_arrays(dax_df)
    dax_st = utc_ns_to_server_components(dax_arr["timestamps_ns"], DEFAULT_SERVER_TZ)
    dax_n = len(dax_df)
    dax_range = f"{dax_df['timestamp'].iloc[0]} → {dax_df['timestamp'].iloc[-1]}"
    del dax_df

    gold_df = load_m1_parquet(_DATA_DIR / "XAUUSD_M1.parquet")
    gold_arr = dataframe_to_arrays(gold_df)
    gold_st = utc_ns_to_server_components(gold_arr["timestamps_ns"], DEFAULT_SERVER_TZ)
    gold_n = len(gold_df)
    gold_range = f"{gold_df['timestamp'].iloc[0]} → {gold_df['timestamp'].iloc[-1]}"
    del gold_df

    jpy_df = load_m1_parquet(_DATA_DIR / "USDJPY_M1.parquet")
    jpy_arr = dataframe_to_arrays(jpy_df)
    jpy_st = utc_ns_to_server_components(jpy_arr["timestamps_ns"], DEFAULT_SERVER_TZ)
    jpy_n = len(jpy_df)
    jpy_range = f"{jpy_df['timestamp'].iloc[0]} → {jpy_df['timestamp'].iloc[-1]}"
    del jpy_df

    print(f"Loaded DAX={dax_n:,}, XAUUSD={gold_n:,}, USDJPY={jpy_n:,} in {time.perf_counter() - t0:.1f}s", flush=True)

    _verify_dax_atr_zero_lookahead(dax_arr, dax_st)
    print("Zero look-ahead check PASSED for DAX_SL_2xATR14.", flush=True)

    cost_dax = get_cost_spec("DEUIDXEUR")
    cost_gold = get_cost_spec("XAUUSD")
    cost_jpy = get_cost_spec("USDJPY")

    split_ts = pd.Timestamp(_OOS_SPLIT_UTC, tz="UTC")
    split_ns = int(split_ts.as_unit("ns").value)
    dax_split = int(np.searchsorted(dax_arr["timestamps_ns"], split_ns, side="left"))
    gold_split = int(np.searchsorted(gold_arr["timestamps_ns"], split_ns, side="left"))
    jpy_split = int(np.searchsorted(jpy_arr["timestamps_ns"], split_ns, side="left"))

    # ------------------------------------------------------------------
    # SECTION 1: DAX Tail-Risk & Catastrophic Stop Audit
    # ------------------------------------------------------------------
    print("Running Section 1: DAX Tail-Risk & Catastrophic Stop Audit ...", flush=True)
    dax_base_sig = turnaround_tuesday_signals(dax_arr, dax_st, sma_days=40)
    dax_bdi, dax_atr14 = compute_causal_daily_atr(dax_arr, dax_st, window=14)

    dax_variants: dict[str, SignalArrays] = {
        "DAX_NoSL": dax_base_sig,
        "DAX_SL_3pct": apply_dax_stop(dax_base_sig, dax_arr["open"], stop_pct=0.03),
        "DAX_SL_4pct": apply_dax_stop(dax_base_sig, dax_arr["open"], stop_pct=0.04),
        "DAX_SL_5pct": apply_dax_stop(dax_base_sig, dax_arr["open"], stop_pct=0.05),
        "DAX_SL_2xATR14": apply_dax_stop(
            dax_base_sig, dax_arr["open"], atr_mult=2.0, bar_day_idx=dax_bdi, shifted_day_atr=dax_atr14
        ),
    }

    dax_rows = []
    dax_mc_rows = []
    dax_sims_by_split: dict[tuple[str, str], SimulationResult] = {}
    dax_lows_by_split: dict[tuple[str, str], pd.Series] = {}

    for vname, sig in dax_variants.items():
        for sp_lbl, s_i, e_i in [
            ("2016-2021 Sub-Period", 0, dax_split),
            ("2022-2026 Sub-Period*", dax_split, dax_n),
            ("Full (2016-2026)", 0, dax_n),
        ]:
            a_s, st_s, sg_s = slice_inputs(dax_arr, dax_st, sig, s_i, e_i)
            sim = run_simulation(a_s, st_s, sg_s, cost_dax, cost_multiplier=1.0)
            m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
            low_s = get_daily_intraday_low_series(a_s, st_s, sim, cost_dax, 1.0)
            worst_day_mtm = float(low_s.min()) if not low_s.empty else 0.0
            rets = np.asarray(sim.trades["net_return"], dtype=np.float64)
            worst_tr = float(rets.min() * 100.0) if rets.size > 0 else 0.0
            mc = run_monte_carlo_bootstrap(rets, n_iterations=1000, seed=42, block_size=1)
            rec = (
                f"{m.max_dd_recovery_days}d"
                if (m.dd_recovered and m.max_dd_recovery_days is not None)
                else f">{m.max_dd_recovery_days}d (unrec)"
            )
            uw = format_underwater_days(m.max_underwater_days, m.max_underwater_unrecovered)
            dax_sims_by_split[(vname, sp_lbl)] = sim
            dax_lows_by_split[(vname, sp_lbl)] = low_s
            p_bf = bonferroni_adjust(m.p_value, N_FAMILY_DAX) if sp_lbl == "Full (2016-2026)" else float("nan")
            p_br = bonferroni_adjust(m.p_value, N_REPO_TOTAL) if sp_lbl == "Full (2016-2026)" else float("nan")
            dax_rows.append(
                {
                    "Variant": vname,
                    "Split": sp_lbl,
                    "Trades": m.total_trades,
                    "WR%": m.win_rate * 100.0,
                    "PF": m.profit_factor,
                    "Total_Ret%": m.total_return * 100.0,
                    "CAGR%": m.cagr * 100.0,
                    "Sharpe": m.sharpe,
                    "Calmar": m.calmar,
                    "Realized_DD%": m.realized_max_drawdown * 100.0,
                    "Bar_MTM_DD%": m.bar_max_drawdown * 100.0,
                    "Worst_Trade%": worst_tr,
                    "MAE_Worst%": m.worst_mae * 100.0,
                    "CVaR_5%": m.cvar_5 * 100.0,
                    "Worst_Day_MTM%": worst_day_mtm * 100.0,
                    "Recovery_Days": rec,
                    "Max_UW": uw,
                    "MC_P95_DD%": mc.p95_worst_dd * 100.0,
                    "t_stat": m.t_stat,
                    "p_raw": m.p_value,
                    "p_bonf_fam": f"{p_bf:.4f}" if np.isfinite(p_bf) else "-",
                    "p_bonf_repo": f"{p_br:.4f}" if np.isfinite(p_br) else "-",
                }
            )
            if sp_lbl == "Full (2016-2026)":
                mc_b5 = run_monte_carlo_block_bootstrap(rets, block_size=5, n_iterations=1000, seed=42)
                mc_b10 = run_monte_carlo_block_bootstrap(rets, block_size=10, n_iterations=1000, seed=42)
                dax_mc_rows.append(
                    {
                        "Variant": vname,
                        "Observed_DD%": mc.observed_max_dd * 100.0,
                        "IID_P95%": mc.p95_worst_dd * 100.0,
                        "IID_MedRet%": mc.median_total_return * 100.0,
                        "Blk5_P95%": mc_b5.p95_worst_dd * 100.0,
                        "Blk5_MedRet%": mc_b5.median_total_return * 100.0,
                        "Blk10_P95%": mc_b10.p95_worst_dd * 100.0,
                        "Blk10_MedRet%": mc_b10.median_total_return * 100.0,
                    }
                )
    dax_df = pd.DataFrame(dax_rows)
    dax_mc_df = pd.DataFrame(dax_mc_rows)
    dax_full_df = dax_df[dax_df["Split"] == "Full (2016-2026)"].reset_index(drop=True)

    # Select best catastrophic stop deterministically: highest Full Calmar among stop variants
    # improving BOTH Bar_MTM_DD% and Worst_Trade% vs DAX_NoSL.
    nosl_row = dax_full_df[dax_full_df["Variant"] == "DAX_NoSL"].iloc[0]
    stop_candidates = dax_full_df[dax_full_df["Variant"] != "DAX_NoSL"].copy()
    improved = stop_candidates[
        (stop_candidates["Bar_MTM_DD%"] < nosl_row["Bar_MTM_DD%"])
        & (stop_candidates["Worst_Trade%"] > nosl_row["Worst_Trade%"])
    ]
    pool = improved if not improved.empty else stop_candidates
    best_sl_name = str(pool.sort_values("Calmar", ascending=False).iloc[0]["Variant"])
    print(f"Selected DAX catastrophic stop: {best_sl_name}", flush=True)

    # Cost stress (1.0x, 1.5x, 2.0x) on DAX_NoSL & DAX_BestSL
    dax_stress_rows = []
    for vname in ["DAX_NoSL", best_sl_name]:
        sig = dax_variants[vname]
        for sp_lbl, s_i, e_i in [
            ("Full", 0, dax_n),
            ("2016-2021", 0, dax_split),
            ("2022-2026*", dax_split, dax_n),
        ]:
            a_s, st_s, sg_s = slice_inputs(dax_arr, dax_st, sig, s_i, e_i)
            for cm in [1.0, 1.5, 2.0]:
                sim = run_simulation(a_s, st_s, sg_s, cost_dax, cost_multiplier=cm)
                m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
                _, _, py_str = _profitable_years_label(m)
                dax_stress_rows.append(
                    {
                        "Variant": vname,
                        "Split": sp_lbl,
                        "Cost": f"{cm:.1f}x",
                        "Trades": m.total_trades,
                        "WR%": m.win_rate * 100.0,
                        "PF": m.profit_factor,
                        "Total_Ret%": m.total_return * 100.0,
                        "Sharpe": m.sharpe,
                        "Realized_DD%": m.realized_max_drawdown * 100.0,
                        "Bar_MTM_DD%": m.bar_max_drawdown * 100.0,
                        "Prof_Years": py_str,
                        "t_stat": m.t_stat,
                        "p_val": m.p_value,
                    }
                )
    dax_stress_df = pd.DataFrame(dax_stress_rows)

    # ------------------------------------------------------------------
    # SECTION 2: Final Portfolio Comparison
    # ------------------------------------------------------------------
    print("Running Section 2: Gold V3 / Baseline sleeves & portfolio builds ...", flush=True)
    h1_gold = compute_causal_h1_features(gold_arr, lookback_hours=175)
    sig_gold_v3 = build_m1_volfilter_signals(gold_arr, h1_gold, sl_pct=0.005, trail_act_pct=0.005, trail_off_pct=0.005)
    sig_gold_h1 = channel_breakout_signals(gold_arr, gold_st, lookback_hours=175)
    sig_jpy_base = daily_range_breakout_signals(jpy_arr, jpy_st, range_hours=6)

    gold_v3_sims: dict[str, SimulationResult] = {}
    gold_v3_lows: dict[str, pd.Series] = {}
    gold_h1_sims: dict[str, SimulationResult] = {}
    gold_h1_lows: dict[str, pd.Series] = {}
    jpy_sims: dict[str, SimulationResult] = {}
    jpy_lows: dict[str, pd.Series] = {}

    from research.gold_deep_dive import build_m1_breakout_signals

    sig_gold_v1 = build_m1_breakout_signals(
        gold_arr, h1_gold, sl_pct=0.005, tp_pct=None, trail_act_pct=0.005, trail_off_pct=0.005
    )
    sim_gold_v1_full = run_simulation(gold_arr, gold_st, sig_gold_v1, cost_gold, 1.0)

    for sp_lbl, g_s, g_e, j_s, j_e in [
        ("2016-2021 Sub-Period", 0, gold_split, 0, jpy_split),
        ("2022-2026 Sub-Period*", gold_split, gold_n, jpy_split, jpy_n),
        ("Full (2016-2026)", 0, gold_n, 0, jpy_n),
    ]:
        ag, stg, sgv3 = slice_inputs(gold_arr, gold_st, sig_gold_v3, g_s, g_e)
        s_v3 = run_simulation(ag, stg, sgv3, cost_gold, 1.0)
        gold_v3_sims[sp_lbl] = s_v3
        gold_v3_lows[sp_lbl] = get_daily_intraday_low_series(ag, stg, s_v3, cost_gold, 1.0)

        _, _, sgh1 = slice_inputs(gold_arr, gold_st, sig_gold_h1, g_s, g_e)
        s_h1 = run_simulation(ag, stg, sgh1, cost_gold, 1.0)
        gold_h1_sims[sp_lbl] = s_h1
        gold_h1_lows[sp_lbl] = get_daily_intraday_low_series(ag, stg, s_h1, cost_gold, 1.0)

        aj, stj, sgj = slice_inputs(jpy_arr, jpy_st, sig_jpy_base, j_s, j_e)
        s_jp = run_simulation(aj, stj, sgj, cost_jpy, 1.0)
        jpy_sims[sp_lbl] = s_jp
        jpy_lows[sp_lbl] = get_daily_intraday_low_series(aj, stj, s_jp, cost_jpy, 1.0)

    port_rows = []
    full_port_bundles: dict[str, PortfolioBundle] = {}

    for sp_lbl in ["2016-2021 Sub-Period", "2022-2026 Sub-Period*", "Full (2016-2026)"]:
        r_dax_no = dax_sims_by_split[("DAX_NoSL", sp_lbl)].daily_returns
        l_dax_no = dax_lows_by_split[("DAX_NoSL", sp_lbl)]
        r_dax_sl = dax_sims_by_split[(best_sl_name, sp_lbl)].daily_returns
        l_dax_sl = dax_lows_by_split[(best_sl_name, sp_lbl)]
        r_gv3 = gold_v3_sims[sp_lbl].daily_returns
        l_gv3 = gold_v3_lows[sp_lbl]
        r_gh1 = gold_h1_sims[sp_lbl].daily_returns
        l_gh1 = gold_h1_lows[sp_lbl]
        r_jpy = jpy_sims[sp_lbl].daily_returns
        l_jpy = jpy_lows[sp_lbl]

        bundles = [
            build_portfolio_bundle(
                "Baseline_3Sleeve_RP_1x", sp_lbl,
                {"DAX": r_dax_no, "Gold_H1": r_gh1, "USDJPY": r_jpy},
                {"DAX": l_dax_no, "Gold_H1": l_gh1, "USDJPY": l_jpy},
                mode="rolling_rp", vol_window=60, target_vol=None,
            ),
            build_portfolio_bundle(
                "Baseline_3Sleeve_RP_VT10", sp_lbl,
                {"DAX": r_dax_no, "Gold_H1": r_gh1, "USDJPY": r_jpy},
                {"DAX": l_dax_no, "Gold_H1": l_gh1, "USDJPY": l_jpy},
                mode="rolling_rp", vol_window=60, target_vol=0.10,
            ),
            build_portfolio_bundle(
                "Final_2Sleeve_EqualWeight", sp_lbl,
                {"DAX": r_dax_no, "Gold_V3": r_gv3},
                {"DAX": l_dax_no, "Gold_V3": l_gv3},
                mode="equal", vol_window=60, target_vol=None,
            ),
            build_portfolio_bundle(
                "Final_2Sleeve_RollingRP", sp_lbl,
                {"DAX": r_dax_no, "Gold_V3": r_gv3},
                {"DAX": l_dax_no, "Gold_V3": l_gv3},
                mode="rolling_rp_bounded", vol_window=60, target_vol=None,
            ),
            build_portfolio_bundle(
                "Final_2Sleeve_RollingRP_VT10", sp_lbl,
                {"DAX": r_dax_no, "Gold_V3": r_gv3},
                {"DAX": l_dax_no, "Gold_V3": l_gv3},
                mode="rolling_rp_bounded", vol_window=60, target_vol=0.10,
            ),
            build_portfolio_bundle(
                "Final_2Sleeve_CappedSL_RP", sp_lbl,
                {"DAX": r_dax_sl, "Gold_V3": r_gv3},
                {"DAX": l_dax_sl, "Gold_V3": l_gv3},
                mode="rolling_rp_bounded", vol_window=60, target_vol=None,
            ),
            build_portfolio_bundle(
                "Final_2Sleeve_CappedSL_RP_VT10", sp_lbl,
                {"DAX": r_dax_sl, "Gold_V3": r_gv3},
                {"DAX": l_dax_sl, "Gold_V3": l_gv3},
                mode="rolling_rp_bounded", vol_window=60, target_vol=0.10,
            ),
        ]
        for pb in bundles:
            port_rows.append(_portfolio_row(pb))
            if sp_lbl == "Full (2016-2026)":
                full_port_bundles[pb.name] = pb

    port_df = pd.DataFrame(port_rows)

    # Correlations (Full, 2016-2021, 2022-2026*, 2020 COVID, 2022 Bear/Rates)
    dax_no_full_r = dax_sims_by_split[("DAX_NoSL", "Full (2016-2026)")].daily_returns
    dax_sl_full_r = dax_sims_by_split[(best_sl_name, "Full (2016-2026)")].daily_returns
    gv3_full_r = gold_v3_sims["Full (2016-2026)"].daily_returns

    corr_rows = []
    for p_lbl, mask_fn in [
        ("Full (2016-2026)", lambda idx: np.ones(len(idx), dtype=bool)),
        ("2016-2021 Sub-Period", lambda idx: idx.year <= 2021),
        ("2022-2026 Sub-Period*", lambda idx: idx.year >= 2022),
        ("Crisis 2020 (COVID)", lambda idx: idx.year == 2020),
        ("Crisis 2022 (Bear/Rates)", lambda idx: idx.year == 2022),
    ]:
        al = pd.DataFrame({"dn": dax_no_full_r, "ds": dax_sl_full_r, "g": gv3_full_r}).fillna(0.0)
        sub = al.loc[mask_fn(al.index)]
        corr_rows.append(
            {
                "Period": p_lbl,
                "Days": int(len(sub)),
                "Corr_DAX_NoSL_vs_GoldV3": _safe_corr(sub["dn"], sub["g"]),
                f"Corr_{best_sl_name}_vs_GoldV3": _safe_corr(sub["ds"], sub["g"]),
            }
        )
    corr_df = pd.DataFrame(corr_rows)

    # Yearly tables for main portfolios
    yr_rp = _yearly_portfolio_table(
        full_port_bundles["Final_2Sleeve_RollingRP"], dax_no_full_r, gv3_full_r, "DAX", "Gold_V3"
    )
    yr_capped = _yearly_portfolio_table(
        full_port_bundles["Final_2Sleeve_CappedSL_RP"], dax_sl_full_r, gv3_full_r, "DAX", "Gold_V3"
    )

    # ------------------------------------------------------------------
    # SECTION 1.4 & 1.5: DAX Worst-5 Gap Audit & ATR(14)% Regime Terciles
    # (Strictly diagnostic — NO new filter derived or added.)
    # ------------------------------------------------------------------
    dax_nosl_full_sim = dax_sims_by_split[("DAX_NoSL", "Full (2016-2026)")]
    dax_nosl_tr = dax_nosl_full_sim.trades
    dax_ts = dax_arr["timestamps_ns"]
    dax_o = dax_arr["open"]
    dax_c = dax_arr["close"]
    entry_atr_pct_all = np.array(
        [
            float(dax_atr14[dax_bdi[int(t["entry_idx"])]] / dax_o[int(t["entry_idx"])] * 100.0)
            if np.isfinite(dax_atr14[dax_bdi[int(t["entry_idx"])]])
            else float("nan")
            for t in dax_nosl_tr
        ],
        dtype=np.float64,
    )

    worst5_order = np.argsort(dax_nosl_tr["net_return"])[:5]
    worst5_rows = []
    for rank, k in enumerate(worst5_order, 1):
        t = dax_nosl_tr[int(k)]
        i0, i1 = int(t["entry_idx"]), int(t["exit_idx"])
        raw_e = float(t["raw_entry_price"])
        e_ath = pd.Timestamp(int(t["entry_time_ns"]), unit="ns", tz="UTC").tz_convert(DEFAULT_SERVER_TZ)
        x_ath = pd.Timestamp(int(t["exit_time_ns"]), unit="ns", tz="UTC").tz_convert(DEFAULT_SERVER_TZ)
        gross_pct = float(t["gross_return"] * 100.0)
        net_pct = float(t["net_return"] * 100.0)

        dt_min = np.diff(dax_ts[i0 : i1 + 1]) / 60e9
        gap_idxs = np.flatnonzero(dt_min > 15.0)
        gap_pts = 0.0
        gap_windows: list[str] = []
        for g in gap_idxs:
            j = i0 + int(g) + 1
            gp = float(dax_o[j] - dax_c[j - 1])
            gap_pts += gp
            t_prev = pd.Timestamp(int(dax_ts[j - 1]), unit="ns", tz="UTC").tz_convert(DEFAULT_SERVER_TZ)
            t_next = pd.Timestamp(int(dax_ts[j]), unit="ns", tz="UTC").tz_convert(DEFAULT_SERVER_TZ)
            gap_windows.append(f"{t_prev.strftime('%H:%M')}->{t_next.strftime('%H:%M')} ({int(dt_min[g])}m)")

        cfd_gap_pct = (gap_pts / raw_e) * 100.0
        active_sess_pct = gross_pct - cfd_gap_pct

        # Also measure Mon 22:55/last-bar -> Tue >=09:00 cash-open bridge move
        sl_wd = dax_st.weekday[i0 : i1 + 1]
        sl_mod = dax_st.minute_of_day[i0 : i1 + 1]
        mon_pos = np.flatnonzero(sl_wd == 0)
        tue_0900_pos = np.flatnonzero((sl_wd == 1) & (sl_mod >= 540))
        if mon_pos.size > 0 and tue_0900_pos.size > 0:
            j_mon_last = i0 + int(mon_pos[-1])
            j_tue_open = i0 + int(tue_0900_pos[0])
            mon_tue_bridge_pct = float((dax_o[j_tue_open] - dax_c[j_mon_last]) / raw_e * 100.0)
        else:
            mon_tue_bridge_pct = float("nan")

        worst5_rows.append(
            {
                "Rank": rank,
                "Entry_Athens": e_ath.strftime("%Y-%m-%d %H:%M"),
                "Exit_Athens": x_ath.strftime("%Y-%m-%d %H:%M"),
                "Net_Ret%": net_pct,
                "Gross_Ret%": gross_pct,
                "CFD_Closed_Gap%": cfd_gap_pct,
                "Active_Session%": active_sess_pct,
                "MonCls_Tue09%": mon_tue_bridge_pct,
                "Entry_ATR14%": float(entry_atr_pct_all[int(k)]),
                "Gap_Window": "; ".join(gap_windows) if gap_windows else "None",
            }
        )
    dax_worst5_df = pd.DataFrame(worst5_rows)

    # Volatility Regime Terciles (causal prior-day Daily ATR(14)% — diagnostic only)
    valid_mask = np.isfinite(entry_atr_pct_all)
    q1, q2 = np.quantile(entry_atr_pct_all[valid_mask], [1.0 / 3.0, 2.0 / 3.0])
    tercile_defs = [
        ("Low Vol (T1)", valid_mask & (entry_atr_pct_all <= q1), f"<= {q1:.2f}%"),
        ("Mid Vol (T2)", valid_mask & (entry_atr_pct_all > q1) & (entry_atr_pct_all <= q2), f"{q1:.2f}%–{q2:.2f}%"),
        ("High Vol (T3)", valid_mask & (entry_atr_pct_all > q2), f"> {q2:.2f}%"),
    ]
    regime_rows = []
    for r_lbl, r_mask, r_rng in tercile_defs:
        sub_r = dax_nosl_tr["net_return"][r_mask]
        sub_mae = dax_nosl_tr["mae"][r_mask]
        wins = float(sub_r[sub_r > 0.0].sum())
        losses = float(abs(sub_r[sub_r < 0.0].sum()))
        pf = wins / losses if losses > 0.0 else (float("inf") if wins > 0.0 else 0.0)
        regime_rows.append(
            {
                "Regime": r_lbl,
                "ATR14%_Range": r_rng,
                "Trades": int(sub_r.size),
                "WR%": float((sub_r > 0.0).mean() * 100.0),
                "Avg_Net_bps": float(sub_r.mean() * 10_000.0),
                "PF": pf,
                "Sum_Ret%": float(sub_r.sum() * 100.0),
                "Worst_Trade%": float(sub_r.min() * 100.0),
                "Avg_MAE%": float(sub_mae.mean() * 100.0),
                "Worst_MAE%": float(sub_mae.min() * 100.0),
            }
        )
    dax_regime_df = pd.DataFrame(regime_rows)

    # Full 60-variant DSR / PSR / BH-FDR / Breakeven Slippage audit
    print("Running full 60-variant DSR / BH-FDR / Breakeven Slippage audit ...", flush=True)
    mt_audit = run_full_60_variant_audit(dax_arr, dax_st, gold_arr, gold_st, jpy_arr, jpy_st)
    mt_dsr_df = mt_audit["headline_df"].copy()
    for _c in ("PSR(0)", "DSR_fam", "DSR_repo", "p_raw", "q_BH_fam", "q_BH_repo"):
        mt_dsr_df[_c] = mt_dsr_df[_c].map(lambda x: f"{float(x):.4f}")
    mt_var_df = mt_audit["variance_summary_df"]

    # Multiple-testing summary across all 6 headline strategies
    mt_specs = [
        ("DAX_NoSL", N_FAMILY_DAX, dax_sims_by_split[("DAX_NoSL", "Full (2016-2026)")]),
        (best_sl_name, N_FAMILY_DAX, dax_sims_by_split[(best_sl_name, "Full (2016-2026)")]),
        ("Gold_Baseline_H1", N_FAMILY_GOLD, gold_h1_sims["Full (2016-2026)"]),
        ("Gold_V1_M1_NoTP", N_FAMILY_GOLD, sim_gold_v1_full),
        ("Gold_V3_M1_VolFilter", N_FAMILY_GOLD, gold_v3_sims["Full (2016-2026)"]),
        ("USDJPY_DRB_OCO_6h", N_FAMILY_USDJPY, jpy_sims["Full (2016-2026)"]),
    ]
    mt_rows = []
    for label, n_fam, sim in mt_specs:
        m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
        p_bf = bonferroni_adjust(m.p_value, n_fam)
        p_br = bonferroni_adjust(m.p_value, N_REPO_TOTAL)
        mt_rows.append(
            {
                "Strategy": label,
                "Trades": m.total_trades,
                "PF": m.profit_factor,
                "Max_UW": format_underwater_days(m.max_underwater_days, m.max_underwater_unrecovered),
                "t_stat": m.t_stat,
                "p_raw": f"{m.p_value:.4f}",
                "N_family": n_fam,
                "p_bonf_family": f"{p_bf:.4f}",
                "N_repo": N_REPO_TOTAL,
                "p_bonf_repo": f"{p_br:.4f}",
                "Statistical_Classification": classify_bonferroni_verdict(m.p_value, p_bf, p_br),
            }
        )
    mt_df = pd.DataFrame(mt_rows)

    # Portfolio Daily-Return Monte Carlo (IID vs Circular Block b=5, b=20)
    port_mc_rows = []
    for pname in (
        "Baseline_3Sleeve_RP_1x",
        "Final_2Sleeve_RollingRP",
        "Final_2Sleeve_CappedSL_RP",
        "Final_2Sleeve_RollingRP_VT10",
    ):
        pb = full_port_bundles[pname]
        drets = pb.daily_returns.to_numpy(dtype=np.float64)
        for lbl, bs in (("IID (b=1)", 1), ("Block (b=5)", 5), ("Block (b=20)", 20)):
            mr = run_monte_carlo_bootstrap(drets, n_iterations=1000, seed=42, block_size=bs)
            port_mc_rows.append(
                {
                    "Portfolio": pname,
                    "Resampling": lbl,
                    "Observed_DD%": mr.observed_max_dd * 100.0,
                    "Median_DD%": mr.median_dd * 100.0,
                    "P95_DD%": mr.p95_worst_dd * 100.0,
                    "Median_Ret%": mr.median_total_return * 100.0,
                    "Prob_Loss%": mr.prob_loss * 100.0,
                }
            )
    port_mc_df = pd.DataFrame(port_mc_rows)

    # ------------------------------------------------------------------
    # Write Charts & Markdown Report
    # ------------------------------------------------------------------
    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    p_dax = _REPORTS_DIR / "dax_tail_risk_sl.png"
    p_eq = _REPORTS_DIR / "final_portfolio_equity_dd.png"
    p_yr = _REPORTS_DIR / "final_portfolio_yearly.png"

    dax_sims_full = {k: dax_sims_by_split[(k, "Full (2016-2026)")] for k in dax_variants}
    _plot_dax_tail_risk(dax_sims_full, dax_full_df, p_dax)
    _plot_final_portfolio_equity_dd(
        dax_sims_full["DAX_NoSL"].daily_equity,
        gold_v3_sims["Full (2016-2026)"].daily_equity,
        full_port_bundles,
        split_ts,
        p_eq,
    )
    _plot_final_portfolio_yearly(yr_rp, yr_capped, p_yr)

    # Summary decision snippet
    prp = full_port_bundles["Final_2Sleeve_RollingRP"]
    pcapped = full_port_bundles["Final_2Sleeve_CappedSL_RP"]
    pbase = full_port_bundles["Baseline_3Sleeve_RP_1x"]
    md_lines = [
        "# Final Portfolio Study: DAX Tail-Risk Audit & `DAX + Gold V3`",
        "",
        f"- **DAX (`DEUIDXEUR`):** `{dax_n:,}` M1 bars (`{dax_range}`)",
        f"- **Gold (`XAUUSD`):** `{gold_n:,}` M1 bars (`{gold_range}`)",
        f"- **USD/JPY (`USDJPY`):** `{jpy_n:,}` M1 bars (`{jpy_range}`)",
        f"- **Broker Server TZ:** `{DEFAULT_SERVER_TZ}` (EET/EEST, DST-aware)",
        f"- **Execution Rules:** Real Dukascopy Bid/Ask fills, zero look-ahead (`shift(1)` checked for `DAX_SL_2xATR14` & `Gold V3`), conservative intra-bar SL-before-TP.",
        f"- **Sub-Period Note:** `2022–2026 Sub-Period*` is a **Sub-Period Stability Check (Not Blind OOS)** — `Gold V3` rules and `DAX` catastrophic stop selection were evaluated across the full 2016–2026 dataset.",
        f"- **Selected DAX Catastrophic Stop (`DAX_BestSL`):** **`{best_sl_name}`** (highest Full Calmar among stop variants improving both `Bar_MTM_DD%` and `Worst_Trade%` vs `DAX_NoSL`).",
        "",
        "## Executive Portfolio Decision",
        "",
        f"- **Baseline 3-Sleeve (`DAX + Gold H1 + USDJPY`, 1x RP):** Ret `{pbase.metrics.total_return * 100:.2f}%`, Sharpe `{pbase.metrics.sharpe:.2f}`, Calmar `{pbase.metrics.calmar:.2f}`, Bar MTM DD `{pbase.bar_mtm_dd * 100:.2f}%`, Max UW `{format_underwater_days(pbase.metrics.max_underwater_days, pbase.metrics.max_underwater_unrecovered)}`, Prof Years `{pbase.prof_years}`.",
        f"- **Final 2-Sleeve (`DAX_NoSL + Gold V3`, Bounded 20–80% 60d RP, 1x):** Ret **`{prp.metrics.total_return * 100:.2f}%`**, Sharpe **`{prp.metrics.sharpe:.2f}`**, Calmar **`{prp.metrics.calmar:.2f}`**, Bar MTM DD **`{prp.bar_mtm_dd * 100:.2f}%`**, Max UW `{format_underwater_days(prp.metrics.max_underwater_days, prp.metrics.max_underwater_unrecovered)}`, Prof Years **`{prp.prof_years}`**.",
        f"- **Final 2-Sleeve Capped SL (`{best_sl_name} + Gold V3`, Bounded 20–80% 60d RP, 1x):** Ret **`{pcapped.metrics.total_return * 100:.2f}%`**, Sharpe **`{pcapped.metrics.sharpe:.2f}`**, Calmar **`{pcapped.metrics.calmar:.2f}`**, Bar MTM DD **`{pcapped.bar_mtm_dd * 100:.2f}%`**, Max UW `{format_underwater_days(pcapped.metrics.max_underwater_days, pcapped.metrics.max_underwater_unrecovered)}`, Prof Years **`{pcapped.prof_years}`**.",
        "",
        "## 0. Multiple-Testing & Bonferroni Summary (Full `2016–2026`, `1.0x` Real Ask)",
        "",
        _df_to_md(mt_df, int_cols={"Trades", "N_family", "N_repo"}),
        "",
        "### 0.1 DSR, PSR, BH-FDR (`m=60`) & Breakeven Slippage",
        "",
        "_Full 60-variant appendix: [`reports/multiple_testing_audit.md`](multiple_testing_audit.md). `PSR/DSR` use non-annualized daily returns (`sim.daily_returns`) and raw Pearson kurtosis (Normal = `3.0`). `q_BH` uses the true `m=13 / 42 / 5` family pools and `m=60` repo pool._",
        "",
        _df_to_md(mt_dsr_df),
        "",
        "### 0.2 Empirical Sharpe Variance & Expected Max Null Sharpe (`SR_0`)",
        "",
        _df_to_md(mt_var_df, int_cols={"N_Trials"}),
        "",
        "### Variant Inventory",
        "",
        _df_to_md(build_variant_inventory_df(), int_cols={"Structural", "Param_Grid", "N_Total"}),
        "",
        "## 1. DAX 40 (`Turnaround Tuesday`) Tail-Risk & Catastrophic Stop Audit",
        "",
        "### 1.1 Sub-Period (`2016–2021`, `2022–2026*`) & Full Comparison (`1.0x` Cost)",
        "",
        _df_to_md(dax_df, int_cols={"Trades"}),
        "",
        "### 1.2 Cost Stress (`1.0x`, `1.5x`, `2.0x`): `DAX_NoSL` vs. `" + best_sl_name + "`",
        "",
        _df_to_md(dax_stress_df, int_cols={"Trades"}),
        "",
        "### 1.3 DAX Trade-Sequence Monte Carlo: IID vs. Circular Block (`b=5`, `b=10`)",
        "",
        _df_to_md(dax_mc_df),
        "",
        "### 1.4 Worst 5 `DAX_NoSL` Trades & Overnight Gap Decomposition (Diagnostic Only)",
        "",
        "_`CFD_Closed_Gap%` = sum of `open[j] - close[j-1]` across gaps `> 15 min` (market closure). `Active_Session% = Gross_Ret% - CFD_Closed_Gap%`. `MonCls_Tue09%` shows the broader Monday-close to Tuesday `09:00` cash-open bridge (for reference; includes overnight CFD trading)._",
        "",
        _df_to_md(dax_worst5_df, int_cols={"Rank"}),
        "",
        "### 1.5 `DAX_NoSL` Volatility Regime Terciles (`Daily ATR(14)%` [t-1] — Diagnostic Only, No New Filter)",
        "",
        _df_to_md(dax_regime_df, int_cols={"Trades"}),
        "",
        "![DAX Tail-Risk & Stop Comparison](dax_tail_risk_sl.png)",
        "",
        "## 2. Final Portfolio Comparison (`DAX + Gold V3` vs. Baseline 3-Sleeve)",
        "",
        "### 2.1 Daily Return Correlation (`DAX` vs. `Gold V3`)",
        "",
        _df_to_md(corr_df, int_cols={"Days"}),
        "",
        "### 2.2 Portfolio KPIs — Full Period (`2016–2026`, `1.0x` Cost)",
        "",
        _df_to_md(port_df[port_df["Split"] == "Full (2016-2026)"].reset_index(drop=True)),
        "",
        "### 2.3 Portfolio KPIs — `2016–2021 Sub-Period` (`1.0x` Cost)",
        "",
        _df_to_md(port_df[port_df["Split"] == "2016-2021 Sub-Period"].reset_index(drop=True)),
        "",
        "### 2.4 Portfolio KPIs — `2022–2026 Sub-Period*` (`1.0x` Cost, Not True OOS)",
        "",
        _df_to_md(port_df[port_df["Split"] == "2022-2026 Sub-Period*"].reset_index(drop=True)),
        "",
        "![Final Portfolio Equity & Drawdown](final_portfolio_equity_dd.png)",
        "",
        "### 2.5 Yearly Performance: `Final_2Sleeve_RollingRP` (`DAX_NoSL + Gold V3`, 1x)",
        "",
        _df_to_md(yr_rp, int_cols={"Year"}),
        "",
        f"### 2.6 Yearly Performance: `Final_2Sleeve_CappedSL_RP` (`{best_sl_name} + Gold V3`, 1x)",
        "",
        _df_to_md(yr_capped, int_cols={"Year"}),
        "",
        "### 2.7 Portfolio Daily-Return Monte Carlo: IID vs. Circular Block (`b=5`, `b=20`)",
        "",
        _df_to_md(port_mc_df),
        "",
        "![Final Portfolio Yearly Returns](final_portfolio_yearly.png)",
        "",
    ]

    report_path = _REPORTS_DIR / "final_portfolio_report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {report_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
