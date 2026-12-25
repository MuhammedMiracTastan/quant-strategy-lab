"""Phase-2 (C++20 / pybind11) compatible M1 backtest simulation kernel.

Bid/Ask execution model
-----------------------
Signals and indicators remain on the Bid stream. Order triggers, fills,
trailing stops, and mark-to-market valuations use the exact executable side:
  - Long entry: Ask | Long exit / trailing / MTM: Bid
  - Short entry: Bid | Short exit / trailing / MTM: Ask
  - Buy Stop triggers/fills on Ask | Sell Stop triggers/fills on Bid
  - Effective Ask with cost multiplier ``m`` and crossed-quote guard:
        Ask_m = Bid + m * max(Ask - Bid, 0)
    (falls back to ``Bid + m * spread_price`` when ``ask_*`` columns are absent).
Spread is embedded in the Bid/Ask prices and is NEVER deducted a second time.
Slippage, commission, and swap apply identically on top.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numba
import numpy as np
import pandas as pd

from engine.costs import InstrumentCostSpec
from engine.timezone import ServerTimeArrays

if TYPE_CHECKING:
    from strategies.base import SignalArrays

BackendType = Literal["auto", "cpp", "numba", "python"]

try:
    from engine import _cpp_simulator as _cpp_sim  # type: ignore[attr-defined]

    HAS_CPP_BACKEND = True
except ImportError:
    _cpp_sim = None
    HAS_CPP_BACKEND = False

# Action codes passed via signal array `action_type` (int8)
ACTION_NONE = np.int8(0)
ACTION_MARKET_LONG = np.int8(1)
ACTION_MARKET_SHORT = np.int8(2)
ACTION_OCO_STOP = np.int8(3)
ACTION_BUY_STOP = np.int8(4)
ACTION_SELL_STOP = np.int8(5)

# Exit reason codes stored in trade record `exit_reason` (int8)
EXIT_SL = np.int8(1)
EXIT_TP = np.int8(2)
EXIT_TRAILING_SL = np.int8(3)
EXIT_TIME = np.int8(4)
EXIT_EOD = np.int8(5)

EXIT_REASON_NAMES: dict[int, str] = {
    int(EXIT_SL): "SL",
    int(EXIT_TP): "TP",
    int(EXIT_TRAILING_SL): "TRAILING_SL",
    int(EXIT_TIME): "TIME",
    int(EXIT_EOD): "EOD",
}

TRADE_DTYPE = np.dtype(
    [
        ("entry_idx", np.int64),
        ("exit_idx", np.int64),
        ("entry_time_ns", np.int64),
        ("exit_time_ns", np.int64),
        ("direction", np.int8),
        ("exit_reason", np.int8),
        ("raw_entry_price", np.float64),
        ("raw_exit_price", np.float64),
        ("entry_price", np.float64),
        ("exit_price", np.float64),
        ("commission_cost", np.float64),
        ("swap_cost", np.float64),
        ("gross_return", np.float64),
        ("net_return", np.float64),
        ("mae", np.float64),
        ("mfe", np.float64),
        ("bars_held", np.int64),
    ],
    align=False,
)


def build_effective_ask_arrays(
    arrays: dict[str, np.ndarray],
    base_spread_price: float,
    cost_multiplier: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build contiguous effective Ask OHLC arrays with crossed-quote protection.

    Uses ``Ask_m = Bid + m * max(Ask - Bid, 0)`` when ``ask_*`` columns are
    present, or ``Ask_m = Bid + m * base_spread_price`` otherwise.
    """
    m = float(cost_multiplier)
    out: list[np.ndarray] = []
    has_all_ask = all(f"ask_{c}" in arrays for c in ("open", "high", "low", "close"))
    for c in ("open", "high", "low", "close"):
        bid = np.ascontiguousarray(arrays[c], dtype=np.float64)
        if has_all_ask:
            ask_raw = np.ascontiguousarray(arrays[f"ask_{c}"], dtype=np.float64)
            eff_spread = np.maximum(ask_raw - bid, 0.0)
            ask_m = bid + m * eff_spread
        else:
            ask_m = bid + m * float(base_spread_price)
        out.append(np.ascontiguousarray(ask_m, dtype=np.float64))
    return out[0], out[1], out[2], out[3]


@numba.njit
def _record_trade(
    trades: np.ndarray,
    idx: int,
    entry_idx: int,
    exit_idx: int,
    entry_time_ns: int,
    exit_time_ns: int,
    direction: int,
    exit_reason: int,
    raw_entry: float,
    raw_exit: float,
    slippage_price: float,
    commission_rate: float,
    swap_cost: float,
    mae: float,
    mfe: float,
) -> float:
    """Apply slippage/commission/swap (spread already in Bid/Ask fills) and record trade."""
    if direction == 1:
        eff_entry = raw_entry + slippage_price
        eff_exit = raw_exit - slippage_price
    else:
        eff_entry = raw_entry - slippage_price
        eff_exit = raw_exit + slippage_price

    commission_cost = commission_rate * raw_entry
    # Fill-based gross return (spread already embedded in raw_entry/raw_exit)
    gross_ret = direction * (raw_exit - raw_entry) / raw_entry
    net_pnl_price = direction * (eff_exit - eff_entry) - commission_cost - swap_cost
    net_ret = net_pnl_price / raw_entry

    trades[idx]["entry_idx"] = entry_idx
    trades[idx]["exit_idx"] = exit_idx
    trades[idx]["entry_time_ns"] = entry_time_ns
    trades[idx]["exit_time_ns"] = exit_time_ns
    trades[idx]["direction"] = np.int8(direction)
    trades[idx]["exit_reason"] = np.int8(exit_reason)
    trades[idx]["raw_entry_price"] = raw_entry
    trades[idx]["raw_exit_price"] = raw_exit
    trades[idx]["entry_price"] = eff_entry
    trades[idx]["exit_price"] = eff_exit
    trades[idx]["commission_cost"] = commission_cost
    trades[idx]["swap_cost"] = swap_cost
    trades[idx]["gross_return"] = gross_ret
    trades[idx]["net_return"] = net_ret
    trades[idx]["mae"] = mae
    trades[idx]["mfe"] = mfe
    trades[idx]["bars_held"] = exit_idx - entry_idx + 1
    return net_ret


@numba.njit
def _unrealized_net_return(
    exit_side_price: float,
    direction: int,
    raw_entry: float,
    slippage_price: float,
    commission_rate: float,
    swap_cost: float,
) -> float:
    """Compute MTM net return at executable exit-side price (Bid for Long, Ask for Short)."""
    if direction == 1:
        eff_entry = raw_entry + slippage_price
        eff_exit = exit_side_price - slippage_price
    else:
        eff_entry = raw_entry - slippage_price
        eff_exit = exit_side_price + slippage_price
    commission_cost = commission_rate * raw_entry
    return (direction * (eff_exit - eff_entry) - commission_cost - swap_cost) / raw_entry


@numba.njit
def simulate_core(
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run conservative Bid/Ask M1 event-driven simulation on flat NumPy arrays.

    Intra-bar rule: SL is ALWAYS checked before TP on the same M1 bar.
    Trailing stop activates strictly after SL/TP checks for the bar,
    tracking Bid high (Long) and Ask low (Short).
    """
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
    pos_entry_time = 0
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

        # 1. Cancel pending stop orders if requested
        if cancel_pending[i] == 1:
            has_buy_stop = False
            has_sell_stop = False

        # 2. Time-based forced exit at executable side open (Bid for Long, Ask for Short)
        if pos_dir != 0 and force_exit[i] == 1:
            raw_exit = open_[i] if pos_dir == 1 else ask_open[i]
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
                raw_exit,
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

        # 3. Handle new entry/order signals when flat
        if pos_dir == 0:
            act = action_type[i]
            if act == 1:  # ACTION_MARKET_LONG -> enter at Ask open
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
            elif act == 2:  # ACTION_MARKET_SHORT -> enter at Bid open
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
            elif act == 3:  # ACTION_OCO_STOP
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
            elif act == 4:  # ACTION_BUY_STOP
                has_buy_stop = not math.isnan(buy_stop_price[i])
                pend_buy_price = buy_stop_price[i]
                pend_buy_sl = long_sl_price[i]
                pend_buy_tp = long_tp_price[i]
                pend_trail_act = trail_activation_dist[i]
                pend_trail_off = trail_offset_dist[i]
            elif act == 5:  # ACTION_SELL_STOP
                has_sell_stop = not math.isnan(sell_stop_price[i])
                pend_sell_price = sell_stop_price[i]
                pend_sell_sl = short_sl_price[i]
                pend_sell_tp = short_tp_price[i]
                pend_trail_act = trail_activation_dist[i]
                pend_trail_off = trail_offset_dist[i]

        # 4. Pending Stop / OCO fills (Buy Stop on Ask, Sell Stop on Bid)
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

        # 5. Active position bar management (SL always checked BEFORE TP)
        if pos_dir == 1:
            # Long exits, trailing, and MTM use Bid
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
                if entered_via_stop:
                    raw_exit = pos_sl
                else:
                    raw_exit = open_[i] if open_[i] < pos_sl else pos_sl
                exit_reason = int(EXIT_TRAILING_SL) if trail_active else int(EXIT_SL)
                exited = True
            elif not math.isnan(pos_tp) and high[i] >= pos_tp:
                if entered_via_stop:
                    raw_exit = pos_tp
                else:
                    raw_exit = open_[i] if open_[i] > pos_tp else pos_tp
                exit_reason = int(EXIT_TP)
                exited = True

            if exited:
                net_ret = _record_trade(
                    trades,
                    n_trades,
                    pos_entry_idx,
                    i,
                    pos_entry_time,
                    timestamps_ns[i],
                    1,
                    exit_reason,
                    raw_entry,
                    raw_exit,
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
                        off = pos_trail_off if (not math.isnan(pos_trail_off) and pos_trail_off > 0.0) else pos_trail_act
                        cand_sl = pos_peak - off
                        if math.isnan(pos_sl) or cand_sl > pos_sl:
                            pos_sl = cand_sl

        elif pos_dir == -1:
            # Short exits, trailing, and MTM use Ask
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
                if entered_via_stop:
                    raw_exit = pos_sl
                else:
                    raw_exit = ask_open[i] if ask_open[i] > pos_sl else pos_sl
                exit_reason = int(EXIT_TRAILING_SL) if trail_active else int(EXIT_SL)
                exited = True
            elif not math.isnan(pos_tp) and ask_low[i] <= pos_tp:
                if entered_via_stop:
                    raw_exit = pos_tp
                else:
                    raw_exit = ask_open[i] if ask_open[i] < pos_tp else pos_tp
                exit_reason = int(EXIT_TP)
                exited = True

            if exited:
                net_ret = _record_trade(
                    trades,
                    n_trades,
                    pos_entry_idx,
                    i,
                    pos_entry_time,
                    timestamps_ns[i],
                    -1,
                    exit_reason,
                    raw_entry,
                    raw_exit,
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
                        off = pos_trail_off if (not math.isnan(pos_trail_off) and pos_trail_off > 0.0) else pos_trail_act
                        cand_sl = pos_trough + off
                        if math.isnan(pos_sl) or cand_sl < pos_sl:
                            pos_sl = cand_sl
        else:
            daily_equity[day_idx] = realized_eq

    # Close any open position at final bar close (Bid for Long, Ask for Short)
    if pos_dir != 0:
        last_i = n - 1
        final_exit = close[last_i] if pos_dir == 1 else ask_close[last_i]
        net_ret = _record_trade(
            trades,
            n_trades,
            pos_entry_idx,
            last_i,
            pos_entry_time,
            timestamps_ns[last_i],
            pos_dir,
            int(EXIT_EOD),
            raw_entry,
            final_exit,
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
        daily_equity[day_idx] = realized_eq

    return trades[:n_trades].copy(), unique_dates, daily_equity, float(bar_max_dd)


@dataclass
class SimulationResult:
    """Output wrapper returned by ``run_simulation``."""

    trades: np.ndarray
    unique_dates: np.ndarray
    daily_equity: pd.Series
    daily_returns: pd.Series
    bar_max_drawdown: float
    cost_multiplier: float
    symbol: str
    backend: str = "numba"


def resolve_backend(backend: BackendType = "auto") -> str:
    """Resolve requested simulation backend to one of {'cpp', 'numba', 'python'}."""
    mode = backend.lower().strip()
    if mode == "auto":
        return "cpp" if HAS_CPP_BACKEND else "numba"
    if mode == "cpp":
        if not HAS_CPP_BACKEND:
            raise RuntimeError(
                "C++20 backend requested ('cpp'), but 'engine._cpp_simulator' is not built. "
                "Compile it with `python setup.py build_ext --inplace`."
            )
        return "cpp"
    if mode in ("numba", "python"):
        return mode
    raise ValueError(f"Unknown backend {backend!r}. Expected one of 'auto', 'cpp', 'numba', 'python'.")


def run_simulation(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays,
    signals: SignalArrays,
    cost_spec: InstrumentCostSpec,
    cost_multiplier: float = 1.0,
    backend: BackendType = "auto",
) -> SimulationResult:
    """Execute simulation kernel with exact Bid/Ask triggering and fills."""
    resolved = resolve_backend(backend)
    base_spread_price = float(cost_spec.spread_pts * cost_spec.point_size)
    _, slippage_price, comm_rate, swap_l, swap_s, swap_3x = (
        cost_spec.to_kernel_params(multiplier=cost_multiplier)
    )
    ask_o, ask_h, ask_l, ask_c = build_effective_ask_arrays(
        arrays, base_spread_price, cost_multiplier=cost_multiplier
    )

    kernel_args = (
        np.ascontiguousarray(arrays["timestamps_ns"], dtype=np.int64),
        np.ascontiguousarray(arrays["open"], dtype=np.float64),
        np.ascontiguousarray(arrays["high"], dtype=np.float64),
        np.ascontiguousarray(arrays["low"], dtype=np.float64),
        np.ascontiguousarray(arrays["close"], dtype=np.float64),
        ask_o,
        ask_h,
        ask_l,
        ask_c,
        np.ascontiguousarray(server_time.server_date_id, dtype=np.int32),
        np.ascontiguousarray(server_time.weekday, dtype=np.int8),
        np.ascontiguousarray(signals.action_type, dtype=np.int8),
        np.ascontiguousarray(signals.buy_stop_price, dtype=np.float64),
        np.ascontiguousarray(signals.sell_stop_price, dtype=np.float64),
        np.ascontiguousarray(signals.long_sl_price, dtype=np.float64),
        np.ascontiguousarray(signals.long_tp_price, dtype=np.float64),
        np.ascontiguousarray(signals.short_sl_price, dtype=np.float64),
        np.ascontiguousarray(signals.short_tp_price, dtype=np.float64),
        np.ascontiguousarray(signals.trail_activation_dist, dtype=np.float64),
        np.ascontiguousarray(signals.trail_offset_dist, dtype=np.float64),
        np.ascontiguousarray(signals.force_exit, dtype=np.int8),
        np.ascontiguousarray(signals.cancel_pending, dtype=np.int8),
        slippage_price,
        comm_rate,
        swap_l,
        swap_s,
        swap_3x,
    )

    if resolved == "cpp":
        trades, unique_dates, daily_eq_arr, bar_max_dd = _cpp_sim.simulate_core(*kernel_args)
    elif resolved == "numba":
        trades, unique_dates, daily_eq_arr, bar_max_dd = simulate_core(*kernel_args)
    else:
        trades, unique_dates, daily_eq_arr, bar_max_dd = simulate_core.py_func(*kernel_args)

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
        backend=resolved,
    )
