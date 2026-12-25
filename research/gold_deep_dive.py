"""Forensic Audit & Alpha Diagnostics for Gold (XAUUSD) Channel Breakout.

Reads ``data/parquet/XAUUSD_M1.parquet`` (2016-01 -> 2026-11) once, reuses the
existing Numba simulation mechanics & broker cost model without modifying
``strategies/channel_breakout.py`` or ``engine/simulator.py``, and produces:
  - ``reports/gold_deep_dive.md``
  - ``reports/gold_long_short_equity.png``
  - ``reports/gold_holding_session_edge.png``
  - ``reports/gold_ablation_is_oos.png``

All rules strictly preserve zero look-ahead bias and conservative SL-before-TP
intra-bar execution.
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

# Allow running directly as `python research/gold_deep_dive.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analytics.metrics import PerformanceMetrics, compute_metrics, format_underwater_days
from data.loader import dataframe_to_arrays, load_m1_parquet
from engine.costs import InstrumentCostSpec, get_cost_spec
from engine.simulator import (
    ACTION_MARKET_LONG,
    ACTION_MARKET_SHORT,
    EXIT_EOD,
    EXIT_SL,
    EXIT_TIME,
    EXIT_TP,
    EXIT_TRAILING_SL,
    SimulationResult,
    TRADE_DTYPE,
    _record_trade,
    _unrealized_net_return,
    build_effective_ask_arrays,
    run_simulation,
)
from engine.timezone import DEFAULT_SERVER_TZ, ServerTimeArrays, utc_ns_to_server_components
from strategies.base import SignalArrays, empty_signals
from strategies.channel_breakout import generate_signals as baseline_cb_signals

_NS_PER_HOUR = np.int64(3_600_000_000_000)
_DEFAULT_DATA_PATH = Path("data/parquet/XAUUSD_M1.parquet")
_DEFAULT_REPORTS_DIR = Path("reports")
_OOS_SPLIT_UTC = "2022-01-01 00:00:00"
_LOOKBACK_HOURS = 175
_SL_PCT = 0.005
_TP_PCT = 0.010
_TRAIL_ACT_PCT = 0.005


# ---------------------------------------------------------------------------
# Experimental Numba kernels (strictly causal, SL-before-TP preserved)
# ---------------------------------------------------------------------------


@numba.njit
def simulate_gold_experiment_core(
    timestamps_ns: np.ndarray,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    ask_open: np.ndarray,
    ask_high: np.ndarray,
    ask_low: np.ndarray,
    ask_close: np.ndarray,
    server_date_id: np.ndarray,
    server_weekday: np.ndarray,
    action_type: np.ndarray,
    buy_stop_price: np.ndarray,
    sell_stop_price: np.ndarray,
    long_sl_price: np.ndarray,
    long_tp_price: np.ndarray,
    short_sl_price: np.ndarray,
    short_tp_price: np.ndarray,
    trail_activation_dist: np.ndarray,
    trail_offset_dist: np.ndarray,
    force_exit: np.ndarray,
    cancel_pending: np.ndarray,
    slippage_price: float,
    commission_rate: float,
    swap_long_daily: float,
    swap_short_daily: float,
    swap_3x_weekday: int,
    be_lock_only: bool,
    stagnant_timeout_ns: np.int64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Experimental Bid/Ask kernel mirroring ``engine.simulator.simulate_core``."""
    n = timestamps_ns.shape[0]
    if n == 0:
        return (
            np.empty(0, dtype=TRADE_DTYPE),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            0.0,
        )

    n_days = 1
    for i in range(1, n):
        if server_date_id[i] != server_date_id[i - 1]:
            n_days += 1

    unique_dates = np.empty(n_days, dtype=np.int32)
    daily_equity = np.ones(n_days, dtype=np.float64)
    trades = np.empty(n, dtype=TRADE_DTYPE)
    n_trades = 0

    pos_dir = 0
    pos_entry_idx = 0
    pos_entry_time = np.int64(0)
    raw_entry = 0.0
    pos_sl = np.nan
    pos_tp = np.nan
    pos_trail_act = np.nan
    pos_trail_off = np.nan
    pos_peak = 0.0
    pos_trough = 0.0
    trail_active = False
    swap_cost = 0.0
    mae = 0.0
    mfe = 0.0

    has_buy_stop = False
    pend_buy_price = np.nan
    pend_buy_sl = np.nan
    pend_buy_tp = np.nan
    has_sell_stop = False
    pend_sell_price = np.nan
    pend_sell_sl = np.nan
    pend_sell_tp = np.nan
    pend_trail_act = np.nan
    pend_trail_off = np.nan

    realized_eq = 1.0
    peak_eq = 1.0
    bar_max_dd = 0.0

    day_idx = 0
    unique_dates[0] = server_date_id[0]

    for i in range(n):
        if i > 0 and server_date_id[i] != unique_dates[day_idx]:
            if pos_dir != 0 and server_date_id[i] > unique_dates[day_idx]:
                days_mult = 3.0 if server_weekday[i - 1] == swap_3x_weekday else 1.0
                swap_rate = swap_long_daily if pos_dir == 1 else swap_short_daily
                swap_cost -= swap_rate * raw_entry * days_mult

            day_idx += 1
            unique_dates[day_idx] = server_date_id[i]

        if cancel_pending[i] == 1:
            has_buy_stop = False
            has_sell_stop = False

        # Forced time exit OR stagnant-trade timeout exit at executable side open
        should_time_exit = False
        time_exit_px = 0.0
        if pos_dir != 0:
            time_exit_px = open_[i] if pos_dir == 1 else ask_open[i]
            if force_exit[i] == 1:
                should_time_exit = True
            elif stagnant_timeout_ns > 0 and not trail_active:
                if (timestamps_ns[i] - pos_entry_time) >= stagnant_timeout_ns:
                    if pos_dir * (time_exit_px - raw_entry) <= 0.0:
                        should_time_exit = True

        if should_time_exit:
            net_ret = _record_trade(
                trades,
                n_trades,
                pos_entry_idx,
                i,
                pos_entry_time,
                timestamps_ns[i],
                pos_dir,
                int(EXIT_TIME),
                raw_entry,
                time_exit_px,
                slippage_price,
                commission_rate,
                swap_cost,
                mae,
                mfe,
            )
            n_trades += 1
            realized_eq = max(0.0, realized_eq * (1.0 + net_ret))
            if realized_eq > peak_eq:
                peak_eq = realized_eq
            if peak_eq > 0.0:
                dd = (peak_eq - realized_eq) / peak_eq
                if dd > bar_max_dd:
                    bar_max_dd = dd
            pos_dir = 0
            trail_active = False
            swap_cost = 0.0

        entered_via_stop = False

        if pos_dir == 0:
            act = action_type[i]
            if act == 1:
                pos_dir = 1
                pos_entry_idx = i
                pos_entry_time = timestamps_ns[i]
                raw_entry = ask_open[i]
                pos_sl = long_sl_price[i]
                pos_tp = long_tp_price[i]
                pos_trail_act = trail_activation_dist[i]
                pos_trail_off = trail_offset_dist[i]
                pos_peak = raw_entry
                pos_trough = raw_entry
                trail_active = False
                swap_cost = 0.0
                mae = 0.0
                mfe = 0.0
                has_buy_stop = False
                has_sell_stop = False
            elif act == 2:
                pos_dir = -1
                pos_entry_idx = i
                pos_entry_time = timestamps_ns[i]
                raw_entry = open_[i]
                pos_sl = short_sl_price[i]
                pos_tp = short_tp_price[i]
                pos_trail_act = trail_activation_dist[i]
                pos_trail_off = trail_offset_dist[i]
                pos_peak = raw_entry
                pos_trough = raw_entry
                trail_active = False
                swap_cost = 0.0
                mae = 0.0
                mfe = 0.0
                has_buy_stop = False
                has_sell_stop = False
            elif act == 3:
                has_buy_stop = not math.isnan(buy_stop_price[i])
                pend_buy_price = buy_stop_price[i]
                pend_buy_sl = long_sl_price[i]
                pend_buy_tp = long_tp_price[i]
                has_sell_stop = not math.isnan(sell_stop_price[i])
                pend_sell_price = sell_stop_price[i]
                pend_sell_sl = short_sl_price[i]
                pend_sell_tp = short_tp_price[i]
                pend_trail_act = trail_activation_dist[i]
                pend_trail_off = trail_offset_dist[i]
            elif act == 4:
                has_buy_stop = not math.isnan(buy_stop_price[i])
                pend_buy_price = buy_stop_price[i]
                pend_buy_sl = long_sl_price[i]
                pend_buy_tp = long_tp_price[i]
                pend_trail_act = trail_activation_dist[i]
                pend_trail_off = trail_offset_dist[i]
            elif act == 5:
                has_sell_stop = not math.isnan(sell_stop_price[i])
                pend_sell_price = sell_stop_price[i]
                pend_sell_sl = short_sl_price[i]
                pend_sell_tp = short_tp_price[i]
                pend_trail_act = trail_activation_dist[i]
                pend_trail_off = trail_offset_dist[i]

        if pos_dir == 0 and (has_buy_stop or has_sell_stop):
            buy_hit = has_buy_stop and ask_high[i] >= pend_buy_price
            sell_hit = has_sell_stop and low[i] <= pend_sell_price
            fill_side = 0
            if buy_hit and sell_hit:
                d_buy = pend_buy_price - ask_open[i]
                if d_buy < 0.0:
                    d_buy = 0.0
                d_sell = open_[i] - pend_sell_price
                if d_sell < 0.0:
                    d_sell = 0.0
                fill_side = 1 if d_buy <= d_sell else -1
            elif buy_hit:
                fill_side = 1
            elif sell_hit:
                fill_side = -1

            if fill_side == 1:
                pos_dir = 1
                pos_entry_idx = i
                pos_entry_time = timestamps_ns[i]
                raw_entry = ask_open[i] if ask_open[i] > pend_buy_price else pend_buy_price
                pos_sl = pend_buy_sl
                pos_tp = pend_buy_tp
                pos_trail_act = pend_trail_act
                pos_trail_off = pend_trail_off
                pos_peak = raw_entry
                pos_trough = raw_entry
                trail_active = False
                swap_cost = 0.0
                mae = 0.0
                mfe = 0.0
                entered_via_stop = True
                has_buy_stop = False
                has_sell_stop = False
            elif fill_side == -1:
                pos_dir = -1
                pos_entry_idx = i
                pos_entry_time = timestamps_ns[i]
                raw_entry = open_[i] if open_[i] < pend_sell_price else pend_sell_price
                pos_sl = pend_sell_sl
                pos_tp = pend_sell_tp
                pos_trail_act = pend_trail_act
                pos_trail_off = pend_trail_off
                pos_peak = raw_entry
                pos_trough = raw_entry
                trail_active = False
                swap_cost = 0.0
                mae = 0.0
                mfe = 0.0
                entered_via_stop = True
                has_buy_stop = False
                has_sell_stop = False

        if pos_dir == 1:
            adv_ret = (low[i] - raw_entry) / raw_entry
            fav_ret = (high[i] - raw_entry) / raw_entry
            if adv_ret < mae:
                mae = adv_ret
            if fav_ret > mfe:
                mfe = fav_ret

            exited = False
            exit_reason = 0
            raw_exit = 0.0

            if not math.isnan(pos_sl) and low[i] <= pos_sl:
                raw_exit = pos_sl if entered_via_stop else (open_[i] if open_[i] < pos_sl else pos_sl)
                exit_reason = int(EXIT_TRAILING_SL) if trail_active else int(EXIT_SL)
                exited = True
            elif not math.isnan(pos_tp) and high[i] >= pos_tp:
                raw_exit = pos_tp if entered_via_stop else (open_[i] if open_[i] > pos_tp else pos_tp)
                exit_reason = int(EXIT_TP)
                exited = True

            if exited:
                net_ret = _record_trade(
                    trades, n_trades, pos_entry_idx, i, pos_entry_time, timestamps_ns[i],
                    1, exit_reason, raw_entry, raw_exit, slippage_price,
                    commission_rate, swap_cost, mae, mfe,
                )
                n_trades += 1
                realized_eq = max(0.0, realized_eq * (1.0 + net_ret))
                if realized_eq > peak_eq:
                    peak_eq = realized_eq
                if peak_eq > 0.0:
                    dd = (peak_eq - realized_eq) / peak_eq
                    if dd > bar_max_dd:
                        bar_max_dd = dd
                pos_dir = 0
                trail_active = False
                swap_cost = 0.0
                daily_equity[day_idx] = realized_eq
            else:
                unr_adv = _unrealized_net_return(
                    low[i], 1, raw_entry, slippage_price, commission_rate, swap_cost
                )
                eq_adv = max(0.0, realized_eq * (1.0 + unr_adv))
                unr_fav = _unrealized_net_return(
                    high[i], 1, raw_entry, slippage_price, commission_rate, swap_cost
                )
                eq_fav = max(0.0, realized_eq * (1.0 + unr_fav))
                if eq_fav > peak_eq:
                    peak_eq = eq_fav
                if peak_eq > 0.0:
                    dd = (peak_eq - eq_adv) / peak_eq
                    if dd > bar_max_dd:
                        bar_max_dd = dd
                unr_close = _unrealized_net_return(
                    close[i], 1, raw_entry, slippage_price, commission_rate, swap_cost
                )
                daily_equity[day_idx] = max(0.0, realized_eq * (1.0 + unr_close))

                if high[i] > pos_peak:
                    pos_peak = high[i]
                if not math.isnan(pos_trail_act) and pos_trail_act > 0.0:
                    if (pos_peak - raw_entry) >= pos_trail_act:
                        trail_active = True
                        if be_lock_only:
                            cand_sl = raw_entry
                        else:
                            off = pos_trail_off if (not math.isnan(pos_trail_off) and pos_trail_off > 0.0) else pos_trail_act
                            cand_sl = pos_peak - off
                        if math.isnan(pos_sl) or cand_sl > pos_sl:
                            pos_sl = cand_sl

        elif pos_dir == -1:
            adv_ret = (raw_entry - ask_high[i]) / raw_entry
            fav_ret = (raw_entry - ask_low[i]) / raw_entry
            if adv_ret < mae:
                mae = adv_ret
            if fav_ret > mfe:
                mfe = fav_ret

            exited = False
            exit_reason = 0
            raw_exit = 0.0

            if not math.isnan(pos_sl) and ask_high[i] >= pos_sl:
                raw_exit = pos_sl if entered_via_stop else (ask_open[i] if ask_open[i] > pos_sl else pos_sl)
                exit_reason = int(EXIT_TRAILING_SL) if trail_active else int(EXIT_SL)
                exited = True
            elif not math.isnan(pos_tp) and ask_low[i] <= pos_tp:
                raw_exit = pos_tp if entered_via_stop else (ask_open[i] if ask_open[i] < pos_tp else pos_tp)
                exit_reason = int(EXIT_TP)
                exited = True

            if exited:
                net_ret = _record_trade(
                    trades, n_trades, pos_entry_idx, i, pos_entry_time, timestamps_ns[i],
                    -1, exit_reason, raw_entry, raw_exit, slippage_price,
                    commission_rate, swap_cost, mae, mfe,
                )
                n_trades += 1
                realized_eq = max(0.0, realized_eq * (1.0 + net_ret))
                if realized_eq > peak_eq:
                    peak_eq = realized_eq
                if peak_eq > 0.0:
                    dd = (peak_eq - realized_eq) / peak_eq
                    if dd > bar_max_dd:
                        bar_max_dd = dd
                pos_dir = 0
                trail_active = False
                swap_cost = 0.0
                daily_equity[day_idx] = realized_eq
            else:
                unr_adv = _unrealized_net_return(
                    ask_high[i], -1, raw_entry, slippage_price, commission_rate, swap_cost
                )
                eq_adv = max(0.0, realized_eq * (1.0 + unr_adv))
                unr_fav = _unrealized_net_return(
                    ask_low[i], -1, raw_entry, slippage_price, commission_rate, swap_cost
                )
                eq_fav = max(0.0, realized_eq * (1.0 + unr_fav))
                if eq_fav > peak_eq:
                    peak_eq = eq_fav
                if peak_eq > 0.0:
                    dd = (peak_eq - eq_adv) / peak_eq
                    if dd > bar_max_dd:
                        bar_max_dd = dd
                unr_close = _unrealized_net_return(
                    ask_close[i], -1, raw_entry, slippage_price, commission_rate, swap_cost
                )
                daily_equity[day_idx] = max(0.0, realized_eq * (1.0 + unr_close))

                if ask_low[i] < pos_trough:
                    pos_trough = ask_low[i]
                if not math.isnan(pos_trail_act) and pos_trail_act > 0.0:
                    if (raw_entry - pos_trough) >= pos_trail_act:
                        trail_active = True
                        if be_lock_only:
                            cand_sl = raw_entry
                        else:
                            off = pos_trail_off if (not math.isnan(pos_trail_off) and pos_trail_off > 0.0) else pos_trail_act
                            cand_sl = pos_trough + off
                        if math.isnan(pos_sl) or cand_sl < pos_sl:
                            pos_sl = cand_sl
        else:
            daily_equity[day_idx] = realized_eq

    if pos_dir != 0:
        last_i = n - 1
        final_exit = close[last_i] if pos_dir == 1 else ask_close[last_i]
        net_ret = _record_trade(
            trades, n_trades, pos_entry_idx, last_i, pos_entry_time, timestamps_ns[last_i],
            pos_dir, int(EXIT_EOD), raw_entry, final_exit, slippage_price,
            commission_rate, swap_cost, mae, mfe,
        )
        n_trades += 1
        realized_eq = max(0.0, realized_eq * (1.0 + net_ret))
        if realized_eq > peak_eq:
            peak_eq = realized_eq
        if peak_eq > 0.0:
            dd = (peak_eq - realized_eq) / peak_eq
            if dd > bar_max_dd:
                bar_max_dd = dd
        daily_equity[day_idx] = realized_eq

    return trades[:n_trades].copy(), unique_dates, daily_equity, float(bar_max_dd)


def run_experiment_simulation(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays,
    signals: SignalArrays,
    cost_spec: InstrumentCostSpec,
    cost_multiplier: float = 1.0,
    be_lock_only: bool = False,
    stagnant_timeout_hours: float = 0.0,
) -> SimulationResult:
    """Wrapper matching ``engine.simulator.run_simulation`` for experimental modes."""
    if not be_lock_only and stagnant_timeout_hours <= 0.0:
        return run_simulation(arrays, server_time, signals, cost_spec, cost_multiplier=cost_multiplier)

    base_spread_price = float(cost_spec.spread_pts * cost_spec.point_size)
    _, slippage_price, comm_rate, swap_l, swap_s, swap_3x = (
        cost_spec.to_kernel_params(multiplier=cost_multiplier)
    )
    ask_o, ask_h, ask_l, ask_c = build_effective_ask_arrays(
        arrays, base_spread_price, cost_multiplier=cost_multiplier
    )
    timeout_ns = np.int64(round(stagnant_timeout_hours * 3_600_000_000_000.0))

    trades, unique_dates, daily_eq_arr, bar_max_dd = simulate_gold_experiment_core(
        arrays["timestamps_ns"],
        arrays["open"],
        arrays["high"],
        arrays["low"],
        arrays["close"],
        ask_o,
        ask_h,
        ask_l,
        ask_c,
        server_time.server_date_id,
        server_time.weekday,
        signals.action_type,
        signals.buy_stop_price,
        signals.sell_stop_price,
        signals.long_sl_price,
        signals.long_tp_price,
        signals.short_sl_price,
        signals.short_tp_price,
        signals.trail_activation_dist,
        signals.trail_offset_dist,
        signals.force_exit,
        signals.cancel_pending,
        slippage_price,
        comm_rate,
        swap_l,
        swap_s,
        swap_3x,
        be_lock_only,
        timeout_ns,
    )

    if unique_dates.size > 0:
        date_index = pd.to_datetime(unique_dates.astype(str), format="%Y%m%d")
        daily_equity = pd.Series(daily_eq_arr, index=date_index, name=cost_spec.symbol)
        prev_eq = np.empty_like(daily_eq_arr)
        prev_eq[0] = 1.0
        if daily_eq_arr.size > 1:
            prev_eq[1:] = daily_eq_arr[:-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            rets = np.where(prev_eq > 0.0, daily_eq_arr / prev_eq - 1.0, 0.0)
        daily_returns = pd.Series(rets, index=date_index, name=cost_spec.symbol)
    else:
        empty_idx = pd.DatetimeIndex([])
        daily_equity = pd.Series(dtype=np.float64, index=empty_idx, name=cost_spec.symbol)
        daily_returns = pd.Series(dtype=np.float64, index=empty_idx, name=cost_spec.symbol)

    return SimulationResult(
        trades=trades,
        unique_dates=unique_dates,
        daily_equity=daily_equity,
        daily_returns=daily_returns,
        bar_max_drawdown=bar_max_dd,
        cost_multiplier=cost_multiplier,
        symbol=cost_spec.symbol,
    )


@numba.njit
def _m1_breakout_signals_core(
    open_: np.ndarray,
    close: np.ndarray,
    bar_h1_idx: np.ndarray,
    ch_high: np.ndarray,
    ch_low: np.ndarray,
    sl_pct: float,
    tp_pct: float,
    trail_act_pct: float,
    trail_off_pct: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Generate zero-lookahead M1-close breakout signals against prior 175h H1 channel."""
    n = close.shape[0]
    action_type = np.zeros(n, dtype=np.int8)
    long_sl = np.full(n, np.nan, dtype=np.float64)
    long_tp = np.full(n, np.nan, dtype=np.float64)
    short_sl = np.full(n, np.nan, dtype=np.float64)
    short_tp = np.full(n, np.nan, dtype=np.float64)
    trail_act = np.full(n, np.nan, dtype=np.float64)
    trail_off = np.full(n, np.nan, dtype=np.float64)

    state = 0
    for i in range(n - 1):
        k = bar_h1_idx[i]
        ch_h = ch_high[k]
        ch_l = ch_low[k]
        if math.isnan(ch_h) or math.isnan(ch_l):
            continue

        c = close[i]
        entry_idx = i + 1
        if c > ch_h:
            if state != 1:
                px = open_[entry_idx]
                action_type[entry_idx] = 1
                long_sl[entry_idx] = px * (1.0 - sl_pct)
                if not math.isnan(tp_pct):
                    long_tp[entry_idx] = px * (1.0 + tp_pct)
                trail_act[entry_idx] = px * trail_act_pct
                trail_off[entry_idx] = px * trail_off_pct
                state = 1
        elif c < ch_l:
            if state != -1:
                px = open_[entry_idx]
                action_type[entry_idx] = 2
                short_sl[entry_idx] = px * (1.0 + sl_pct)
                if not math.isnan(tp_pct):
                    short_tp[entry_idx] = px * (1.0 - tp_pct)
                trail_act[entry_idx] = px * trail_act_pct
                trail_off[entry_idx] = px * trail_off_pct
                state = -1
        else:
            state = 0

    return action_type, long_sl, long_tp, short_sl, short_tp, trail_act, trail_off


# ---------------------------------------------------------------------------
# Causal H1 feature precomputation & signal helpers
# ---------------------------------------------------------------------------


@dataclass
class H1Features:
    h_starts: np.ndarray
    h_ends: np.ndarray
    bar_h1_idx: np.ndarray
    h1_high: np.ndarray
    h1_low: np.ndarray
    h1_close: np.ndarray
    ch_high: np.ndarray
    ch_low: np.ndarray
    h1_atr24: np.ndarray
    h1_atr_med30d: np.ndarray


def compute_causal_h1_features(
    arrays: dict[str, np.ndarray],
    lookback_hours: int = _LOOKBACK_HOURS,
    atr_window: int = 24,
    median_window_hours: int = 720,
    median_min_periods: int = 240,
) -> H1Features:
    """Aggregate M1 -> UTC H1 and precompute strictly causal H1 indicators."""
    ts_ns = arrays["timestamps_ns"]
    high = arrays["high"]
    low = arrays["low"]
    close = arrays["close"]
    n = ts_ns.shape[0]

    hour_id = ts_ns // _NS_PER_HOUR
    h_change = np.empty(n, dtype=np.bool_)
    h_change[0] = True
    h_change[1:] = hour_id[1:] != hour_id[:-1]

    bar_h1_idx = np.cumsum(h_change, dtype=np.int64) - 1
    h_starts = np.flatnonzero(h_change)
    h_ends = np.empty_like(h_starts)
    h_ends[:-1] = h_starts[1:] - 1
    h_ends[-1] = n - 1

    h1_high = np.maximum.reduceat(high, h_starts)
    h1_low = np.minimum.reduceat(low, h_starts)
    h1_close = close[h_ends]

    # Prior `lookback_hours` completed H1 channel (strictly shift(1))
    s_high = pd.Series(h1_high)
    s_low = pd.Series(h1_low)
    ch_high = s_high.rolling(lookback_hours, min_periods=lookback_hours).max().shift(1).to_numpy(dtype=np.float64)
    ch_low = s_low.rolling(lookback_hours, min_periods=lookback_hours).min().shift(1).to_numpy(dtype=np.float64)

    # Completed H1 True Range & ATR(24)
    tr = np.empty_like(h1_high)
    tr[0] = h1_high[0] - h1_low[0]
    prev_c = h1_close[:-1]
    tr[1:] = np.maximum(
        h1_high[1:] - h1_low[1:],
        np.maximum(np.abs(h1_high[1:] - prev_c), np.abs(h1_low[1:] - prev_c)),
    )
    h1_atr24_s = pd.Series(tr).rolling(atr_window, min_periods=atr_window).mean()
    h1_atr24 = h1_atr24_s.to_numpy(dtype=np.float64)
    h1_atr_med30d = (
        h1_atr24_s.rolling(median_window_hours, min_periods=median_min_periods)
        .median()
        .to_numpy(dtype=np.float64)
    )

    return H1Features(
        h_starts=h_starts,
        h_ends=h_ends,
        bar_h1_idx=np.ascontiguousarray(bar_h1_idx, dtype=np.int64),
        h1_high=h1_high,
        h1_low=h1_low,
        h1_close=h1_close,
        ch_high=ch_high,
        ch_low=ch_low,
        h1_atr24=h1_atr24,
        h1_atr_med30d=h1_atr_med30d,
    )


def clone_signals_with_exits(
    base_sig: SignalArrays,
    open_: np.ndarray,
    sl_pct: float = _SL_PCT,
    tp_pct: float | None = _TP_PCT,
    trail_act_pct: float = _TRAIL_ACT_PCT,
    trail_off_pct: float = _TRAIL_ACT_PCT,
    allow_long: bool = True,
    allow_short: bool = True,
) -> SignalArrays:
    """Clone entry indices from ``base_sig`` with customized SL/TP/trail/side."""
    n = len(base_sig)
    out = empty_signals(n)
    if allow_long:
        idx_l = np.flatnonzero(base_sig.action_type == ACTION_MARKET_LONG)
        if idx_l.size > 0:
            px = open_[idx_l]
            out.action_type[idx_l] = ACTION_MARKET_LONG
            out.long_sl_price[idx_l] = px * (1.0 - sl_pct)
            if tp_pct is not None:
                out.long_tp_price[idx_l] = px * (1.0 + tp_pct)
            out.trail_activation_dist[idx_l] = px * trail_act_pct
            out.trail_offset_dist[idx_l] = px * trail_off_pct
    if allow_short:
        idx_s = np.flatnonzero(base_sig.action_type == ACTION_MARKET_SHORT)
        if idx_s.size > 0:
            px = open_[idx_s]
            out.action_type[idx_s] = ACTION_MARKET_SHORT
            out.short_sl_price[idx_s] = px * (1.0 + sl_pct)
            if tp_pct is not None:
                out.short_tp_price[idx_s] = px * (1.0 - tp_pct)
            out.trail_activation_dist[idx_s] = px * trail_act_pct
            out.trail_offset_dist[idx_s] = px * trail_off_pct
    return out


def build_m1_breakout_signals(
    arrays: dict[str, np.ndarray],
    h1: H1Features,
    sl_pct: float = _SL_PCT,
    tp_pct: float | None = _TP_PCT,
    trail_act_pct: float = _TRAIL_ACT_PCT,
    trail_off_pct: float = _TRAIL_ACT_PCT,
) -> SignalArrays:
    """Build flat SignalArrays for M1-close breakout trigger."""
    n = arrays["close"].shape[0]
    tp_val = np.nan if tp_pct is None else float(tp_pct)
    act, l_sl, l_tp, s_sl, s_tp, t_act, t_off = _m1_breakout_signals_core(
        arrays["open"],
        arrays["close"],
        h1.bar_h1_idx,
        h1.ch_high,
        h1.ch_low,
        float(sl_pct),
        tp_val,
        float(trail_act_pct),
        float(trail_off_pct),
    )
    nan_arr = lambda: np.full(n, np.nan, dtype=np.float64)
    return SignalArrays(
        action_type=act,
        buy_stop_price=nan_arr(),
        sell_stop_price=nan_arr(),
        long_sl_price=l_sl,
        long_tp_price=l_tp,
        short_sl_price=s_sl,
        short_tp_price=s_tp,
        trail_activation_dist=t_act,
        trail_offset_dist=t_off,
        force_exit=np.zeros(n, dtype=np.int8),
        cancel_pending=np.zeros(n, dtype=np.int8),
    )


def build_h1_atr_signals(
    arrays: dict[str, np.ndarray],
    h1: H1Features,
    sl_mult: float = 1.5,
    tp_mult: float = 3.0,
    trail_act_mult: float = 1.5,
    trail_off_mult: float = 1.5,
) -> SignalArrays:
    """H1 channel breakout with completed H1 ATR(24)-scaled SL/TP/trailing."""
    open_ = arrays["open"]
    n = open_.shape[0]
    out = empty_signals(n)
    state = 0
    for k in range(_LOOKBACK_HOURS, h1.h_ends.shape[0]):
        entry_idx = int(h1.h_ends[k]) + 1
        if entry_idx >= n:
            break
        ch_h = h1.ch_high[k]
        ch_l = h1.ch_low[k]
        atr = h1.h1_atr24[k]
        if math.isnan(ch_h) or math.isnan(ch_l) or math.isnan(atr) or atr <= 0.0:
            continue
        c = h1.h1_close[k]
        if c > ch_h:
            if state != 1:
                px = float(open_[entry_idx])
                out.action_type[entry_idx] = ACTION_MARKET_LONG
                out.long_sl_price[entry_idx] = px - sl_mult * atr
                out.long_tp_price[entry_idx] = px + tp_mult * atr
                out.trail_activation_dist[entry_idx] = trail_act_mult * atr
                out.trail_offset_dist[entry_idx] = trail_off_mult * atr
                state = 1
        elif c < ch_l:
            if state != -1:
                px = float(open_[entry_idx])
                out.action_type[entry_idx] = ACTION_MARKET_SHORT
                out.short_sl_price[entry_idx] = px + sl_mult * atr
                out.short_tp_price[entry_idx] = px - tp_mult * atr
                out.trail_activation_dist[entry_idx] = trail_act_mult * atr
                out.trail_offset_dist[entry_idx] = trail_off_mult * atr
                state = -1
        else:
            state = 0
    return out


def build_h1_vol_regime_signals(
    arrays: dict[str, np.ndarray],
    h1: H1Features,
    sl_pct: float = _SL_PCT,
    tp_pct: float = _TP_PCT,
    trail_act_pct: float = _TRAIL_ACT_PCT,
    trail_off_pct: float = _TRAIL_ACT_PCT,
) -> SignalArrays:
    """Baseline breakout filtered to expanding vol: H1 ATR(24) > 30d median."""
    open_ = arrays["open"]
    n = open_.shape[0]
    out = empty_signals(n)
    state = 0
    for k in range(_LOOKBACK_HOURS, h1.h_ends.shape[0]):
        entry_idx = int(h1.h_ends[k]) + 1
        if entry_idx >= n:
            break
        ch_h = h1.ch_high[k]
        ch_l = h1.ch_low[k]
        atr = h1.h1_atr24[k]
        atr_med = h1.h1_atr_med30d[k]
        if math.isnan(ch_h) or math.isnan(ch_l):
            continue
        c = h1.h1_close[k]
        vol_ok = (not math.isnan(atr)) and (not math.isnan(atr_med)) and (atr > atr_med)
        if c > ch_h:
            if state != 1:
                if vol_ok:
                    px = float(open_[entry_idx])
                    out.action_type[entry_idx] = ACTION_MARKET_LONG
                    out.long_sl_price[entry_idx] = px * (1.0 - sl_pct)
                    out.long_tp_price[entry_idx] = px * (1.0 + tp_pct)
                    out.trail_activation_dist[entry_idx] = px * trail_act_pct
                    out.trail_offset_dist[entry_idx] = px * trail_off_pct
                state = 1  # Still consume breakout even if regime filtered out
        elif c < ch_l:
            if state != -1:
                if vol_ok:
                    px = float(open_[entry_idx])
                    out.action_type[entry_idx] = ACTION_MARKET_SHORT
                    out.short_sl_price[entry_idx] = px * (1.0 + sl_pct)
                    out.short_tp_price[entry_idx] = px * (1.0 - tp_pct)
                    out.trail_activation_dist[entry_idx] = px * trail_act_pct
                    out.trail_offset_dist[entry_idx] = px * trail_off_pct
                state = -1
        else:
            state = 0
    return out


def slice_inputs(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays,
    signals: SignalArrays,
    start_idx: int,
    end_idx: int,
) -> tuple[dict[str, np.ndarray], ServerTimeArrays, SignalArrays]:
    """Slice all flat arrays cleanly for independent IS / OOS simulation."""
    arr_s = {k: np.ascontiguousarray(v[start_idx:end_idx]) for k, v in arrays.items()}
    st_s = ServerTimeArrays(
        weekday=np.ascontiguousarray(server_time.weekday[start_idx:end_idx]),
        hour=np.ascontiguousarray(server_time.hour[start_idx:end_idx]),
        minute=np.ascontiguousarray(server_time.minute[start_idx:end_idx]),
        minute_of_day=np.ascontiguousarray(server_time.minute_of_day[start_idx:end_idx]),
        server_date_id=np.ascontiguousarray(server_time.server_date_id[start_idx:end_idx]),
        tz_name=server_time.tz_name,
    )
    sig_s = SignalArrays(
        action_type=np.ascontiguousarray(signals.action_type[start_idx:end_idx]),
        buy_stop_price=np.ascontiguousarray(signals.buy_stop_price[start_idx:end_idx]),
        sell_stop_price=np.ascontiguousarray(signals.sell_stop_price[start_idx:end_idx]),
        long_sl_price=np.ascontiguousarray(signals.long_sl_price[start_idx:end_idx]),
        long_tp_price=np.ascontiguousarray(signals.long_tp_price[start_idx:end_idx]),
        short_sl_price=np.ascontiguousarray(signals.short_sl_price[start_idx:end_idx]),
        short_tp_price=np.ascontiguousarray(signals.short_tp_price[start_idx:end_idx]),
        trail_activation_dist=np.ascontiguousarray(signals.trail_activation_dist[start_idx:end_idx]),
        trail_offset_dist=np.ascontiguousarray(signals.trail_offset_dist[start_idx:end_idx]),
        force_exit=np.ascontiguousarray(signals.force_exit[start_idx:end_idx]),
        cancel_pending=np.ascontiguousarray(signals.cancel_pending[start_idx:end_idx]),
    )
    return arr_s, st_s, sig_s


# ---------------------------------------------------------------------------
# Diagnostics helpers
# ---------------------------------------------------------------------------


def _pf_from_returns(rets: np.ndarray) -> float:
    wins = float(rets[rets > 0.0].sum())
    losses = float(np.abs(rets[rets < 0.0].sum()))
    if losses > 0.0:
        return wins / losses
    return float("inf") if wins > 0.0 else 0.0


def _profitable_years_label(metrics: PerformanceMetrics) -> tuple[int, int, str]:
    yt = metrics.yearly_table
    if yt.empty:
        return 0, 0, "0/0"
    n_pos = int((yt["return_pct"] > 0.0).sum())
    n_tot = int(len(yt))
    return n_pos, n_tot, f"{n_pos}/{n_tot}"


def _avg_swap_bps(trades: np.ndarray) -> float:
    if len(trades) == 0:
        return 0.0
    return float(np.mean(trades["swap_cost"] / trades["raw_entry_price"]) * 10_000.0)


def _avg_cost_breakdown_bps(trades: np.ndarray, cost_spec: InstrumentCostSpec) -> dict[str, float]:
    """Exact per-trade bps breakdown under Bid/Ask fill pricing.

    ``gross_return`` is fill-based (spread already embedded in Bid/Ask prices).
    Residual ``slippage = gross - net - commission - swap``.
    """
    if len(trades) == 0:
        return {"gross": 0.0, "slippage": 0.0, "commission": 0.0, "swap": 0.0, "net": 0.0}
    raw_e = trades["raw_entry_price"]
    gross_ret = trades["gross_return"]
    net_ret = trades["net_return"]
    comm_ret = trades["commission_cost"] / raw_e
    swap_ret = trades["swap_cost"] / raw_e
    slip_ret = gross_ret - net_ret - comm_ret - swap_ret
    return {
        "gross": float(np.mean(gross_ret) * 10_000.0),
        "slippage": float(np.mean(slip_ret) * 10_000.0),
        "commission": float(np.mean(comm_ret) * 10_000.0),
        "swap": float(np.mean(swap_ret) * 10_000.0),
        "net": float(np.mean(net_ret) * 10_000.0),
    }


def _compute_bucket_table(
    trades: np.ndarray,
    server_time: ServerTimeArrays,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Holding Duration and Europe/Athens Session breakdown tables."""
    if len(trades) == 0:
        return pd.DataFrame(), pd.DataFrame()

    dur_hours = (trades["exit_time_ns"] - trades["entry_time_ns"]) / 3.6e12
    gross_bps = trades["gross_return"] * 10_000.0
    net_ret = trades["net_return"]
    net_bps = net_ret * 10_000.0
    swap_bps = (trades["swap_cost"] / trades["raw_entry_price"]) * 10_000.0
    direction = trades["direction"]
    entry_hour = server_time.hour[trades["entry_idx"]]

    # 1. Holding Duration buckets
    dur_specs = [
        ("<4h", dur_hours < 4.0),
        ("4-12h", (dur_hours >= 4.0) & (dur_hours < 12.0)),
        ("12-24h", (dur_hours >= 12.0) & (dur_hours < 24.0)),
        ("24-72h", (dur_hours >= 24.0) & (dur_hours < 72.0)),
        (">72h", dur_hours >= 72.0),
    ]
    n_tot = len(trades)
    dur_rows = []
    for label, mask in dur_specs:
        cnt = int(mask.sum())
        if cnt == 0:
            dur_rows.append(
                {
                    "Bucket": label,
                    "Trades": 0,
                    "Share%": 0.0,
                    "WR%": 0.0,
                    "PF": 0.0,
                    "Avg_Gross_bps": 0.0,
                    "Avg_Net_bps": 0.0,
                    "Avg_Swap_bps": 0.0,
                    "Sum_Net_Ret%": 0.0,
                }
            )
            continue
        r = net_ret[mask]
        dur_rows.append(
            {
                "Bucket": label,
                "Trades": cnt,
                "Share%": cnt / n_tot * 100.0,
                "WR%": float((r > 0.0).mean() * 100.0),
                "PF": _pf_from_returns(r),
                "Avg_Gross_bps": float(gross_bps[mask].mean()),
                "Avg_Net_bps": float(net_bps[mask].mean()),
                "Avg_Swap_bps": float(swap_bps[mask].mean()),
                "Sum_Net_Ret%": float(r.sum() * 100.0),
            }
        )
    dur_df = pd.DataFrame(dur_rows)

    # 2. Europe/Athens Entry Session buckets
    sess_specs = [
        ("Asia (00-09)", entry_hour < 10),
        ("London (10-15)", (entry_hour >= 10) & (entry_hour < 16)),
        ("New York (16-23)", entry_hour >= 16),
    ]
    sess_rows = []
    for label, mask in sess_specs:
        cnt = int(mask.sum())
        if cnt == 0:
            sess_rows.append(
                {
                    "Session_EET": label,
                    "Trades": 0,
                    "WR%": 0.0,
                    "PF": 0.0,
                    "Avg_Gross_bps": 0.0,
                    "Avg_Net_bps": 0.0,
                    "Long_bps": 0.0,
                    "Short_bps": 0.0,
                }
            )
            continue
        r = net_ret[mask]
        l_mask = mask & (direction == 1)
        s_mask = mask & (direction == -1)
        sess_rows.append(
            {
                "Session_EET": label,
                "Trades": cnt,
                "WR%": float((r > 0.0).mean() * 100.0),
                "PF": _pf_from_returns(r),
                "Avg_Gross_bps": float(gross_bps[mask].mean()),
                "Avg_Net_bps": float(net_bps[mask].mean()),
                "Long_bps": float(net_bps[l_mask].mean()) if l_mask.any() else 0.0,
                "Short_bps": float(net_bps[s_mask].mean()) if s_mask.any() else 0.0,
            }
        )
    sess_df = pd.DataFrame(sess_rows)
    return dur_df, sess_df


def _df_to_md(df: pd.DataFrame, int_cols: set[str] | None = None) -> str:
    if df.empty:
        return "_No rows._"
    ints = int_cols or set()
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for row in df.to_dict(orient="records"):
        cells = []
        for c in cols:
            v = row[c]
            if c in ints and pd.notna(v):
                cells.append(str(int(round(float(v)))))
            elif isinstance(v, (float, np.floating)):
                if np.isinf(v):
                    cells.append("inf")
                elif np.isnan(v):
                    cells.append("-")
                elif c in ("p_val", "p_value"):
                    cells.append(f"{v:.4f}")
                else:
                    cells.append(f"{v:.2f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _plot_long_short_equity(
    sim_all: SimulationResult,
    sim_zero: SimulationResult,
    sim_long: SimulationResult,
    sim_short: SimulationResult,
    yearly_ls: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 7.6), gridspec_kw={"height_ratios": [1.35, 1.0]}
    )
    ax1.plot(sim_zero.daily_equity.index, sim_zero.daily_equity.values, label="All (Zero Cost)", linestyle=":", color="#4a5568", linewidth=1.4)
    ax1.plot(sim_all.daily_equity.index, sim_all.daily_equity.values, label="All (1.0x Cost)", color="#1a202c", linewidth=1.8)
    ax1.plot(sim_long.daily_equity.index, sim_long.daily_equity.values, label="Long-Only (1.0x Cost)", color="#2f855a", linewidth=1.6)
    ax1.plot(sim_short.daily_equity.index, sim_short.daily_equity.values, label="Short-Only (1.0x Cost)", color="#c53030", linewidth=1.6)
    ax1.axhline(1.0, color="gray", linewidth=0.8, linestyle="--")
    ax1.set_title("XAUUSD Channel Breakout (175h H1): Equity Decomposition (2016–2026)")
    ax1.set_ylabel("Equity (Base = 1.0)")
    ax1.legend(loc="best", ncol=2)
    ax1.grid(True, alpha=0.28)

    years = yearly_ls["Year"].to_numpy()
    x = np.arange(len(years))
    w = 0.36
    ax2.bar(x - w / 2, yearly_ls["Long_Ret%"], width=w, label="Long Return %", color="#2f855a", alpha=0.85)
    ax2.bar(x + w / 2, yearly_ls["Short_Ret%"], width=w, label="Short Return %", color="#c53030", alpha=0.85)
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(int(y)) for y in years])
    ax2.set_ylabel("Annual Return (%)")
    ax2.set_title("Annual Return Attribution: Long vs Short (1.0x Cost)")
    ax2.legend(loc="best")
    ax2.grid(True, axis="y", alpha=0.28)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_holding_session_edge(
    dur_df: pd.DataFrame,
    sess_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # Left: Holding duration buckets
    x1 = np.arange(len(dur_df))
    w = 0.36
    ax1.bar(x1 - w / 2, dur_df["Avg_Gross_bps"], width=w, label="Avg Gross (bps)", color="#4299e1", alpha=0.85)
    ax1.bar(x1 + w / 2, dur_df["Avg_Net_bps"], width=w, label="Avg Net (bps)", color="#1a365d", alpha=0.9)
    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"{b}\n(n={int(n)})" for b, n in zip(dur_df["Bucket"], dur_df["Trades"])])
    ax1.set_ylabel("Average Return per Trade (bps)")
    ax1.set_title("Edge by Holding Duration (1.0x Cost)")
    ax1.legend(loc="best", fontsize=8.5)
    ax1.grid(True, axis="y", alpha=0.28)

    # Right: Session edge (Europe/Athens)
    x2 = np.arange(len(sess_df))
    w2 = 0.25
    ax2.bar(x2 - w2, sess_df["Avg_Net_bps"], width=w2, label="All Net (bps)", color="#1a202c", alpha=0.9)
    ax2.bar(x2, sess_df["Long_bps"], width=w2, label="Long Net (bps)", color="#2f855a", alpha=0.85)
    ax2.bar(x2 + w2, sess_df["Short_bps"], width=w2, label="Short Net (bps)", color="#c53030", alpha=0.85)
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{s}\n(n={int(n)})" for s, n in zip(sess_df["Session_EET"], sess_df["Trades"])])
    ax2.set_ylabel("Average Net Return per Trade (bps)")
    ax2.set_title("Edge by Entry Session (Europe/Athens, 1.0x Cost)")
    ax2.legend(loc="best", fontsize=8.5)
    ax2.grid(True, axis="y", alpha=0.28)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_ablation_is_oos(
    ablation_df: pd.DataFrame,
    hyp_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(12.6, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])
    ax_sc = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_is = fig.add_subplot(gs[1, 0])
    ax_oos = fig.add_subplot(gs[1, 1])

    # Top-left: WR vs PF scatter (all 20 ablation runs)
    styles = [
        ("H1_close", "1.0x", "o", "#1a365d"),
        ("H1_close", "0.0x", "^", "#63b3ed"),
        ("M1_close", "1.0x", "s", "#9b2c2c"),
        ("M1_close", "0.0x", "D", "#fc8181"),
    ]
    for trig, cost_lbl, mk, col in styles:
        sub = ablation_df[(ablation_df["Trigger"] == trig) & (ablation_df["Cost"] == cost_lbl)]
        ax_sc.scatter(sub["WR%"], sub["PF"], label=f"{trig} ({cost_lbl})", marker=mk, color=col, s=58, alpha=0.9)
    ax_sc.axvline(58.0, color="#2f855a", linestyle="--", linewidth=1.2, label="Claim: 58% WR")
    ax_sc.axhline(1.39, color="#d69e2e", linestyle="--", linewidth=1.2, label="Claim: PF 1.39")
    ax_sc.set_xlabel("Win Rate (%)")
    ax_sc.set_ylabel("Profit Factor")
    ax_sc.set_title("Ablation Matrix: WR% vs PF vs Claimed Benchmark")
    ax_sc.legend(fontsize=7.5, loc="best")
    ax_sc.grid(True, alpha=0.28)

    # Top-right: 1.0x Cost PF by Trailing mode (H1 vs M1)
    ab1 = ablation_df[ablation_df["Cost"] == "1.0x"]
    modes = list(dict.fromkeys(ab1["Trailing"].tolist()))
    xh = np.arange(len(modes))
    w = 0.36
    pf_h1 = [float(ab1[(ab1["Trigger"] == "H1_close") & (ab1["Trailing"] == m)]["PF"].iloc[0]) for m in modes]
    pf_m1 = [float(ab1[(ab1["Trigger"] == "M1_close") & (ab1["Trailing"] == m)]["PF"].iloc[0]) for m in modes]
    ax_bar.bar(xh - w / 2, pf_h1, width=w, label="H1_close (1.0x)", color="#1a365d", alpha=0.9)
    ax_bar.bar(xh + w / 2, pf_m1, width=w, label="M1_close (1.0x)", color="#9b2c2c", alpha=0.88)
    ax_bar.axhline(1.0, color="black", linewidth=0.9)
    ax_bar.axhline(1.39, color="#d69e2e", linestyle="--", linewidth=1.2, label="Claim: PF 1.39")
    ax_bar.set_xticks(xh)
    ax_bar.set_xticklabels(modes, rotation=20, ha="right", fontsize=8)
    ax_bar.set_ylabel("Profit Factor (1.0x Cost)")
    ax_bar.set_title("Ablation: 1.0x Profit Factor by Trailing Mechanic")
    ax_bar.legend(fontsize=8, loc="best")
    ax_bar.grid(True, axis="y", alpha=0.28)

    # Bottom row: 2016–2021 vs 2022–2026 Sub-Period* Hypothesis Sharpe and PF (1.0x Cost)
    hyps = list(dict.fromkeys(hyp_df["Hypothesis"].tolist()))
    x_hyp = np.arange(len(hyps))
    sub1_df = hyp_df[hyp_df["Split"] == "2016-2021 Sub-Period"].set_index("Hypothesis").reindex(hyps)
    sub2_df = hyp_df[hyp_df["Split"] == "2022-2026 Sub-Period*"].set_index("Hypothesis").reindex(hyps)

    ax_is.bar(x_hyp - w / 2, sub1_df["Sharpe"], width=w, label="2016–2021 Sub-Period", color="#3182ce", alpha=0.88)
    ax_is.bar(x_hyp + w / 2, sub2_df["Sharpe"], width=w, label="2022–2026 Sub-Period*", color="#dd6b20", alpha=0.9)
    ax_is.axhline(0.0, color="black", linewidth=0.9)
    ax_is.set_xticks(x_hyp)
    ax_is.set_xticklabels(hyps, rotation=22, ha="right", fontsize=8)
    ax_is.set_ylabel("Sharpe Ratio (1.0x Cost)")
    ax_is.set_title("Structural Hypotheses: Sub-Period Sharpe (1.0x Cost; *Not True OOS)")
    ax_is.legend(fontsize=8, loc="best")
    ax_is.grid(True, axis="y", alpha=0.28)

    ax_oos.bar(x_hyp - w / 2, sub1_df["PF"], width=w, label="2016–2021 Sub-Period", color="#3182ce", alpha=0.88)
    ax_oos.bar(x_hyp + w / 2, sub2_df["PF"], width=w, label="2022–2026 Sub-Period*", color="#dd6b20", alpha=0.9)
    ax_oos.axhline(1.0, color="black", linewidth=0.9)
    ax_oos.set_xticks(x_hyp)
    ax_oos.set_xticklabels(hyps, rotation=22, ha="right", fontsize=8)
    ax_oos.set_ylabel("Profit Factor (1.0x Cost)")
    ax_oos.set_title("Structural Hypotheses: Sub-Period PF (1.0x Cost; *Not True OOS)")
    ax_oos.legend(fontsize=8, loc="best")
    ax_oos.grid(True, axis="y", alpha=0.28)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main audit pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    t0 = time.perf_counter()
    print(f"Loading {_DEFAULT_DATA_PATH} ...", flush=True)
    df = load_m1_parquet(_DEFAULT_DATA_PATH)
    arrays = dataframe_to_arrays(df)
    server_time = utc_ns_to_server_components(arrays["timestamps_ns"], DEFAULT_SERVER_TZ)
    n_bars = int(len(df))
    start_utc = str(df["timestamp"].iloc[0])
    end_utc = str(df["timestamp"].iloc[-1])
    del df  # Free DataFrame memory immediately; all downstream ops are flat NumPy

    print(f"Loaded {n_bars:,} M1 bars ({start_utc} -> {end_utc}) in {time.perf_counter() - t0:.1f}s", flush=True)

    # Precompute causal H1 features once
    h1 = compute_causal_h1_features(arrays, lookback_hours=_LOOKBACK_HOURS)
    full_cost = get_cost_spec("XAUUSD")

    # Baseline canonical signals from untouched strategies/channel_breakout.py
    base_sig = baseline_cb_signals(
        arrays,
        server_time,
        lookback_hours=_LOOKBACK_HOURS,
        sl_pct=_SL_PCT,
        tp_pct=_TP_PCT,
        trail_activation_pct=_TRAIL_ACT_PCT,
        trail_offset_pct=_TRAIL_ACT_PCT,
    )

    # Verify experimental Numba kernel matches production C++20/Numba kernel (atol=1e-12)
    sim_prod = run_simulation(arrays, server_time, base_sig, full_cost, cost_multiplier=1.0)
    base_sp = float(full_cost.spread_pts * full_cost.point_size)
    ao_chk, ah_chk, al_chk, ac_chk = build_effective_ask_arrays(arrays, base_sp, 1.0)
    sim_exp_chk = simulate_gold_experiment_core(
        arrays["timestamps_ns"], arrays["open"], arrays["high"], arrays["low"], arrays["close"],
        ao_chk, ah_chk, al_chk, ac_chk,
        server_time.server_date_id, server_time.weekday, base_sig.action_type,
        base_sig.buy_stop_price, base_sig.sell_stop_price,
        base_sig.long_sl_price, base_sig.long_tp_price,
        base_sig.short_sl_price, base_sig.short_tp_price,
        base_sig.trail_activation_dist, base_sig.trail_offset_dist,
        base_sig.force_exit, base_sig.cancel_pending,
        *full_cost.to_kernel_params(1.0)[1:],
        False, np.int64(0),
    )
    assert sim_prod.trades.shape == sim_exp_chk[0].shape
    for fld in ("entry_idx", "exit_idx", "entry_time_ns", "exit_time_ns", "direction", "exit_reason", "bars_held"):
        np.testing.assert_array_equal(sim_prod.trades[fld], sim_exp_chk[0][fld])
    for fld in ("raw_entry_price", "raw_exit_price", "entry_price", "exit_price", "commission_cost", "swap_cost", "gross_return", "net_return", "mae", "mfe"):
        np.testing.assert_allclose(sim_prod.trades[fld], sim_exp_chk[0][fld], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(sim_prod.daily_equity.to_numpy(), sim_exp_chk[2], rtol=0.0, atol=1e-12)
    assert math.isclose(sim_prod.bar_max_drawdown, sim_exp_chk[3], rel_tol=0.0, abs_tol=1e-12)
    print("Equivalence check passed (atol=1e-12): simulate_gold_experiment_core == engine.simulator.simulate_core", flush=True)

    # ------------------------------------------------------------------
    # SECTION 1: Baseline Diagnostics
    # ------------------------------------------------------------------
    print("Running Section 1: Baseline Diagnostics ...", flush=True)
    sig_long = clone_signals_with_exits(base_sig, arrays["open"], allow_long=True, allow_short=False)
    sig_short = clone_signals_with_exits(base_sig, arrays["open"], allow_long=False, allow_short=True)

    sim_all = sim_prod
    sim_long = run_simulation(arrays, server_time, sig_long, full_cost, cost_multiplier=1.0)
    sim_short = run_simulation(arrays, server_time, sig_short, full_cost, cost_multiplier=1.0)

    ls_rows = []
    for label, sim in [("All", sim_all), ("Long-Only", sim_long), ("Short-Only", sim_short)]:
        m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
        _, _, py_str = _profitable_years_label(m)
        ls_rows.append(
            {
                "Side": label,
                "Trades": m.total_trades,
                "WR%": m.win_rate * 100.0,
                "PF": m.profit_factor,
                "Total_Ret%": m.total_return * 100.0,
                "Avg_bps": m.avg_trade_return * 10_000.0,
                "Avg_Swap_bps": _avg_swap_bps(sim.trades),
                "Sharpe": m.sharpe,
                "MaxDD%": m.max_drawdown * 100.0,
                "Max_UW": format_underwater_days(m.max_underwater_days, m.max_underwater_unrecovered),
                "Prof_Years": py_str,
                "t_stat": m.t_stat,
                "p_val": m.p_value,
            }
        )
    ls_df = pd.DataFrame(ls_rows)

    m_all = compute_metrics(sim_all.trades, sim_all.daily_returns, bar_max_drawdown=sim_all.bar_max_drawdown)
    m_long = compute_metrics(sim_long.trades, sim_long.daily_returns, bar_max_drawdown=sim_long.bar_max_drawdown)
    m_short = compute_metrics(sim_short.trades, sim_short.daily_returns, bar_max_drawdown=sim_short.bar_max_drawdown)

    yearly_ls = pd.DataFrame(
        {
            "Year": m_all.yearly_table["year"].astype(int),
            "All_Ret%": m_all.yearly_table["return_pct"].to_numpy(),
            "All_Trades": m_all.yearly_table["trades"].astype(int).to_numpy(),
            "Long_Ret%": m_long.yearly_table["return_pct"].to_numpy(),
            "Long_Trades": m_long.yearly_table["trades"].astype(int).to_numpy(),
            "Short_Ret%": m_short.yearly_table["return_pct"].to_numpy(),
            "Short_Trades": m_short.yearly_table["trades"].astype(int).to_numpy(),
        }
    )

    # Cost Attribution scenarios
    cost_zero = InstrumentCostSpec("XAUUSD", 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 2)
    cost_sp_sl = InstrumentCostSpec("XAUUSD", 0.01, full_cost.spread_pts, full_cost.slippage_pts, 0.0, 0.0, 0.0, 2)
    cost_sp_sl_comm = InstrumentCostSpec(
        "XAUUSD", 0.01, full_cost.spread_pts, full_cost.slippage_pts, full_cost.commission, 0.0, 0.0, 2
    )
    cost_swap = InstrumentCostSpec(
        "XAUUSD", 0.01, 0.0, 0.0, 0.0, full_cost.swap_long_daily, full_cost.swap_short_daily, full_cost.swap_3x_weekday
    )

    arrays_no_spread = {k: v for k, v in arrays.items() if not k.startswith("ask_")}
    sim_zero = run_simulation(arrays, server_time, base_sig, full_cost, 0.0)
    cost_scenarios = [
        ("Zero Cost", cost_zero, sim_zero),
        ("Spread+Slippage Only", cost_sp_sl, run_simulation(arrays, server_time, base_sig, cost_sp_sl, 1.0)),
        ("Spread+Slip+Comm (No Swap)", cost_sp_sl_comm, run_simulation(arrays, server_time, base_sig, cost_sp_sl_comm, 1.0)),
        ("Swap Only", cost_swap, run_simulation(arrays_no_spread, server_time, base_sig, cost_swap, 1.0)),
        ("Full 1.0x Cost", full_cost, sim_all),
    ]
    cost_rows = []
    for label, cspec, sim in cost_scenarios:
        m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
        _, _, py_str = _profitable_years_label(m)
        bd = _avg_cost_breakdown_bps(sim.trades, cspec)
        cost_rows.append(
            {
                "Scenario": label,
                "Trades": m.total_trades,
                "WR%": m.win_rate * 100.0,
                "PF": m.profit_factor,
                "Total_Ret%": m.total_return * 100.0,
                "CAGR%": m.cagr * 100.0,
                "Sharpe": m.sharpe,
                "MaxDD%": m.max_drawdown * 100.0,
                "Fill_Gross_bps": bd["gross"],
                "Slip_bps": bd["slippage"],
                "Comm_bps": bd["commission"],
                "Swap_bps": bd["swap"],
                "Net_bps": bd["net"],
                "Prof_Years": py_str,
            }
        )
    cost_df = pd.DataFrame(cost_rows)

    # Holding Duration & Session Edge
    dur_df, sess_df = _compute_bucket_table(sim_all.trades, server_time)

    # Also exit reason breakdown for forensic insight
    reason_map = {int(EXIT_SL): "SL", int(EXIT_TP): "TP", int(EXIT_TRAILING_SL): "TRAILING_SL", int(EXIT_TIME): "TIME", int(EXIT_EOD): "EOD"}
    exit_rows = []
    for rcode, rname in reason_map.items():
        rmask = sim_all.trades["exit_reason"] == rcode
        cnt = int(rmask.sum())
        if cnt == 0:
            continue
        rr = sim_all.trades["net_return"][rmask]
        exit_rows.append(
            {
                "Exit_Reason": rname,
                "Trades": cnt,
                "Share%": cnt / len(sim_all.trades) * 100.0,
                "WR%": float((rr > 0.0).mean() * 100.0),
                "Avg_Net_bps": float(rr.mean() * 10_000.0),
                "Sum_Net_Ret%": float(rr.sum() * 100.0),
            }
        )
    exit_df = pd.DataFrame(exit_rows)

    # ------------------------------------------------------------------
    # SECTION 2: Replication Ablation Matrix (2 triggers x 5 trail x 2 cost)
    # ------------------------------------------------------------------
    print("Running Section 2: Replication Ablation Matrix (20 runs) ...", flush=True)
    m1_sig_std = build_m1_breakout_signals(arrays, h1, sl_pct=_SL_PCT, tp_pct=_TP_PCT, trail_act_pct=_TRAIL_ACT_PCT, trail_off_pct=_TRAIL_ACT_PCT)
    m1_sig_025 = clone_signals_with_exits(m1_sig_std, arrays["open"], tp_pct=_TP_PCT, trail_off_pct=0.0025)
    m1_sig_015 = clone_signals_with_exits(m1_sig_std, arrays["open"], tp_pct=_TP_PCT, trail_off_pct=0.0015)
    m1_sig_notp = clone_signals_with_exits(m1_sig_std, arrays["open"], tp_pct=None, trail_off_pct=0.005)

    h1_sig_025 = clone_signals_with_exits(base_sig, arrays["open"], tp_pct=_TP_PCT, trail_off_pct=0.0025)
    h1_sig_015 = clone_signals_with_exits(base_sig, arrays["open"], tp_pct=_TP_PCT, trail_off_pct=0.0015)
    h1_sig_notp = clone_signals_with_exits(base_sig, arrays["open"], tp_pct=None, trail_off_pct=0.005)

    ablation_configs = [
        ("H1_close", "be_lock", base_sig, True),
        ("H1_close", "trail_0.50%", base_sig, False),
        ("H1_close", "trail_0.25%", h1_sig_025, False),
        ("H1_close", "trail_0.15%", h1_sig_015, False),
        ("H1_close", "no_tp_trail_0.50%", h1_sig_notp, False),
        ("M1_close", "be_lock", m1_sig_std, True),
        ("M1_close", "trail_0.50%", m1_sig_std, False),
        ("M1_close", "trail_0.25%", m1_sig_025, False),
        ("M1_close", "trail_0.15%", m1_sig_015, False),
        ("M1_close", "no_tp_trail_0.50%", m1_sig_notp, False),
    ]

    ab_rows = []
    for trig, mode, sig, be_only in ablation_configs:
        for cost_mult, cost_lbl in [(1.0, "1.0x"), (0.0, "0.0x")]:
            sim = run_experiment_simulation(
                arrays, server_time, sig, full_cost,
                cost_multiplier=cost_mult, be_lock_only=be_only, stagnant_timeout_hours=0.0,
            )
            m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
            _, _, py_str = _profitable_years_label(m)
            ab_rows.append(
                {
                    "Trigger": trig,
                    "Trailing": mode,
                    "Cost": cost_lbl,
                    "Trades": m.total_trades,
                    "WR%": m.win_rate * 100.0,
                    "PF": m.profit_factor,
                    "Prof_Years": py_str,
                    "Total_Ret%": m.total_return * 100.0,
                    "Sharpe": m.sharpe,
                    "MaxDD%": m.max_drawdown * 100.0,
                    "Avg_bps": m.avg_trade_return * 10_000.0,
                    "t_stat": m.t_stat,
                    "p_val": m.p_value,
                }
            )
    ablation_df = pd.DataFrame(ab_rows)

    # ------------------------------------------------------------------
    # SECTION 3: Hypothesis Experiments (2016-2021 vs 2022-2026 Sub-Period*)
    # ------------------------------------------------------------------
    print("Running Section 3: Sub-Period Hypothesis Experiments ...", flush=True)
    split_ns = int(pd.Timestamp(_OOS_SPLIT_UTC, tz="UTC").as_unit("ns").value)
    split_idx = int(np.searchsorted(arrays["timestamps_ns"], split_ns, side="left"))

    sig_atr = build_h1_atr_signals(arrays, h1, sl_mult=1.5, tp_mult=3.0, trail_act_mult=1.5, trail_off_mult=1.5)
    sig_vol = build_h1_vol_regime_signals(arrays, h1)

    hyp_specs = [
        ("H0_Baseline", base_sig, False, 0.0),
        ("H1_ATR_Scaled", sig_atr, False, 0.0),
        ("H2_Vol_Regime", sig_vol, False, 0.0),
        ("H3a_Time24h_NoTP", h1_sig_notp, False, 24.0),
        ("H3b_Time48h_NoTP", h1_sig_notp, False, 48.0),
    ]

    hyp_rows = []
    for h_name, sig, be_only, t_hours in hyp_specs:
        for split_label, s_i, e_i in [
            ("2016-2021 Sub-Period", 0, split_idx),
            ("2022-2026 Sub-Period*", split_idx, n_bars),
        ]:
            arr_s, st_s, sig_s = slice_inputs(arrays, server_time, sig, s_i, e_i)
            sim_1x = run_experiment_simulation(
                arr_s, st_s, sig_s, full_cost,
                cost_multiplier=1.0, be_lock_only=be_only, stagnant_timeout_hours=t_hours,
            )
            sim_0x = run_experiment_simulation(
                arr_s, st_s, sig_s, full_cost,
                cost_multiplier=0.0, be_lock_only=be_only, stagnant_timeout_hours=t_hours,
            )
            m1 = compute_metrics(sim_1x.trades, sim_1x.daily_returns, bar_max_drawdown=sim_1x.bar_max_drawdown)
            m0 = compute_metrics(sim_0x.trades, sim_0x.daily_returns, bar_max_drawdown=sim_0x.bar_max_drawdown)
            _, _, py_str = _profitable_years_label(m1)
            hyp_rows.append(
                {
                    "Hypothesis": h_name,
                    "Split": split_label,
                    "Trades": m1.total_trades,
                    "WR%": m1.win_rate * 100.0,
                    "PF": m1.profit_factor,
                    "PF_0x": m0.profit_factor,
                    "Prof_Years": py_str,
                    "Total_Ret%": m1.total_return * 100.0,
                    "Sharpe": m1.sharpe,
                    "MaxDD%": m1.max_drawdown * 100.0,
                    "Max_UW": format_underwater_days(m1.max_underwater_days, m1.max_underwater_unrecovered),
                    "Avg_bps": m1.avg_trade_return * 10_000.0,
                    "Avg_Swap_bps": _avg_swap_bps(sim_1x.trades),
                    "t_stat": m1.t_stat,
                    "p_val": m1.p_value,
                }
            )
    hyp_df = pd.DataFrame(hyp_rows)

    # ------------------------------------------------------------------
    # Write Charts & Markdown Report
    # ------------------------------------------------------------------
    _DEFAULT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    p_ls = _DEFAULT_REPORTS_DIR / "gold_long_short_equity.png"
    p_hs = _DEFAULT_REPORTS_DIR / "gold_holding_session_edge.png"
    p_ab = _DEFAULT_REPORTS_DIR / "gold_ablation_is_oos.png"

    _plot_long_short_equity(sim_all, sim_zero, sim_long, sim_short, yearly_ls, p_ls)
    _plot_holding_session_edge(dur_df, sess_df, p_hs)
    _plot_ablation_is_oos(ablation_df, hyp_df, p_ab)

    overlap_note = (
        f"Yes (`{len(sim_long.trades)} + {len(sim_short.trades)} = {len(sim_long.trades) + len(sim_short.trades)}` vs `{len(sim_all.trades)}` combined)"
        if (len(sim_long.trades) + len(sim_short.trades) != len(sim_all.trades))
        else f"No exact overlap (`{len(sim_long.trades)} + {len(sim_short.trades)} = {len(sim_all.trades)}`)"
    )

    best_ab_1x = ablation_df[ablation_df["Cost"] == "1.0x"].sort_values("PF", ascending=False).iloc[0]
    best_ab_0x = ablation_df[ablation_df["Cost"] == "0.0x"].sort_values("PF", ascending=False).iloc[0]
    sub1_best = hyp_df[hyp_df["Split"] == "2016-2021 Sub-Period"].sort_values("Sharpe", ascending=False).iloc[0]
    sub2_best = hyp_df[hyp_df["Split"] == "2022-2026 Sub-Period*"].sort_values("Sharpe", ascending=False).iloc[0]
    base_bd = _avg_cost_breakdown_bps(sim_all.trades, full_cost)

    md_lines = [
        "# Gold (`XAUUSD`) Channel Breakout — Forensic Audit & Alpha Diagnostics",
        "",
        f"- **Dataset:** `data/parquet/XAUUSD_M1.parquet` (`{n_bars:,}` M1 bars, `{start_utc}` → `{end_utc}`)",
        f"- **Broker Server TZ:** `{DEFAULT_SERVER_TZ}` (EET/EEST, DST-aware)",
        f"- **Baseline Rules:** `175h` completed H1 channel (`shift(1)`), `0.5% SL / 1.0% TP`, `+0.5%` trailing activation",
        f"- **Baseline Cost Model (`1.0x`):** Real Dukascopy Bid/Ask spreads when `ask_*` columns are present (fallback `{full_cost.spread_pts} pts` / `${full_cost.spread_pts * full_cost.point_size:.2f}`), Slippage `{full_cost.slippage_pts} pts`/side (`${full_cost.slippage_pts * full_cost.point_size:.2f}`), Commission `{full_cost.commission * 10_000:.2f} bps` round-trip, Swap Long `{full_cost.swap_long_daily * 10_000:.2f} bps/day` / Short `{full_cost.swap_short_daily * 10_000:.2f} bps/day` (`3x` Wed)",
        f"- **Execution Rule:** Zero look-ahead, conservative intra-bar SL-before-TP. Experimental kernel equivalence vs `engine.simulator.simulate_core`: **PASSED (`atol=1e-12` numerical parity)**.",
        "",
        "## Key Forensic Takeaways",
        "",
        f"- **Long vs Short asymmetry:** Combined baseline `{m_all.total_trades}` trades (`WR {m_all.win_rate * 100:.2f}%`, `PF {m_all.profit_factor:.2f}`, `Ret {m_all.total_return * 100:.2f}%`, `Sharpe {m_all.sharpe:.2f}`). Long-Only: `PF {m_long.profit_factor:.2f}` / `{m_long.total_return * 100:.2f}%`; Short-Only: `PF {m_short.profit_factor:.2f}` / `{m_short.total_return * 100:.2f}%`. Side-overlap note: {overlap_note}.",
        f"- **Cost drag breakdown (baseline avg per trade):** Fill-based Gross (incl. spread) `{base_bd['gross']:.2f} bps` → Slip `-{base_bd['slippage']:.2f} bps`, Comm `-{base_bd['commission']:.2f} bps`, Swap `-{base_bd['swap']:.2f} bps` → Net `{base_bd['net']:.2f} bps`.",
        f"- **Ablation vs claimed `58% WR / PF 1.39 / 10-of-11`:** Best `1.0x` variant is `{best_ab_1x['Trigger']} / {best_ab_1x['Trailing']}` (`WR {best_ab_1x['WR%']:.2f}%`, `PF {best_ab_1x['PF']:.2f}`, `{best_ab_1x['Prof_Years']}` profitable years, `Sharpe {best_ab_1x['Sharpe']:.2f}`). Best `0.0x` variant is `{best_ab_0x['Trigger']} / {best_ab_0x['Trailing']}` (`WR {best_ab_0x['WR%']:.2f}%`, `PF {best_ab_0x['PF']:.2f}`, `{best_ab_0x['Prof_Years']}` profitable years).",
        f"- **Sub-period structural hypotheses:** Best `2016–2021` Sharpe is `{sub1_best['Hypothesis']}` (`Sharpe {sub1_best['Sharpe']:.2f}`, `PF {sub1_best['PF']:.2f}`); best `2022–2026 Sub-Period*` Sharpe is `{sub2_best['Hypothesis']}` (`Sharpe {sub2_best['Sharpe']:.2f}`, `PF {sub2_best['PF']:.2f}`).",
        "",
        "## 1. Baseline Diagnostics (`175h H1`, `0.5% SL / 1.0% TP`)",
        "",
        "### 1.1 Long vs. Short Decomposition (`1.0x` Cost)",
        "",
        _df_to_md(ls_df, int_cols={"Trades"}),
        "",
        "### 1.2 Annual Return Attribution: All vs. Long vs. Short (`1.0x` Cost)",
        "",
        _df_to_md(yearly_ls, int_cols={"Year", "All_Trades", "Long_Trades", "Short_Trades"}),
        "",
        "![Long vs Short Equity](gold_long_short_equity.png)",
        "",
        "### 1.3 Cost Attribution (Exact Per-Trade bps Breakdown)",
        "",
        "_Note: Spread is embedded directly inside executable Bid/Ask fill prices (`Fill_Gross_bps`). `Fill_Gross_bps - Slip_bps - Comm_bps - Swap_bps = Net_bps` exactly without double-counting spread._",
        "",
        _df_to_md(cost_df, int_cols={"Trades"}),
        "",
        "### 1.4 Exit Reason Breakdown (`1.0x` Baseline)",
        "",
        _df_to_md(exit_df, int_cols={"Trades"}),
        "",
        "### 1.5 Holding Duration Edge (`1.0x` Baseline)",
        "",
        _df_to_md(dur_df, int_cols={"Trades"}),
        "",
        "### 1.6 Entry Session Edge (`Europe/Athens`, `1.0x` Baseline)",
        "",
        _df_to_md(sess_df, int_cols={"Trades"}),
        "",
        "![Holding Duration & Session Edge](gold_holding_session_edge.png)",
        "",
        "## 2. Replication Ablation Matrix (`H1_close` vs. `M1_close` × Trailing × Cost)",
        "",
        "_Comparing against the external benchmark claim (`58% WR / PF 1.39 / 10-of-11 profitable years`)._",
        "",
        _df_to_md(ablation_df, int_cols={"Trades"}),
        "",
        "## 3. Structural Hypothesis Experiments (`2016–2021` vs. `2022–2026 Sub-Period*`)",
        "",
        "_*2022–2026 Sub-Period is NOT a true out-of-sample holdout; diagnostic choices were inspected across the full 2016–2026 sample._",
        "",
        "- **`H0_Baseline`:** `175h H1`, `0.5% SL / 1.0% TP / +0.5% trail`",
        "- **`H1_ATR_Scaled`:** Completed H1 `ATR(24)` exits: `SL = 1.5*ATR`, `TP = 3.0*ATR`, `trail_act = 1.5*ATR`, `trail_off = 1.5*ATR`",
        "- **`H2_Vol_Regime`:** Baseline exits, take breakout only when H1 `ATR(24) > rolling 30d median(ATR(24))`",
        "- **`H3a_Time24h_NoTP`:** `SL = 0.5%`, `TP = None`, `trail 0.5%`, close stagnant/unprofitable trades after `24h`",
        "- **`H3b_Time48h_NoTP`:** `SL = 0.5%`, `TP = None`, `trail 0.5%`, close stagnant/unprofitable trades after `48h`",
        "",
        _df_to_md(hyp_df, int_cols={"Trades"}),
        "",
        "![Ablation & Sub-Period Comparison](gold_ablation_is_oos.png)",
        "",
    ]

    report_path = _DEFAULT_REPORTS_DIR / "gold_deep_dive.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s -> {report_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
