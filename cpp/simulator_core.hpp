#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace quant_sim {

// Action codes matching engine/simulator.py
constexpr int8_t ACTION_NONE = 0;
constexpr int8_t ACTION_MARKET_LONG = 1;
constexpr int8_t ACTION_MARKET_SHORT = 2;
constexpr int8_t ACTION_OCO_STOP = 3;
constexpr int8_t ACTION_BUY_STOP = 4;
constexpr int8_t ACTION_SELL_STOP = 5;

// Exit reason codes matching engine/simulator.py
constexpr int8_t EXIT_SL = 1;
constexpr int8_t EXIT_TP = 2;
constexpr int8_t EXIT_TRAILING_SL = 3;
constexpr int8_t EXIT_TIME = 4;
constexpr int8_t EXIT_EOD = 5;

// Naturally-aligned internal record for cache-friendly hot-loop writes.
struct TradeRecord {
    int64_t entry_idx;
    int64_t exit_idx;
    int64_t entry_time_ns;
    int64_t exit_time_ns;
    double raw_entry_price;
    double raw_exit_price;
    double entry_price;
    double exit_price;
    double commission_cost;
    double swap_cost;
    double gross_return;
    double net_return;
    double mae;
    double mfe;
    int64_t bars_held;
    int8_t direction;
    int8_t exit_reason;
};

// Packed record matching NumPy TRADE_DTYPE (align=False, exact size = 122 bytes).
#pragma pack(push, 1)
struct PackedTradeRecord {
    int64_t entry_idx;
    int64_t exit_idx;
    int64_t entry_time_ns;
    int64_t exit_time_ns;
    int8_t direction;
    int8_t exit_reason;
    double raw_entry_price;
    double raw_exit_price;
    double entry_price;
    double exit_price;
    double commission_cost;
    double swap_cost;
    double gross_return;
    double net_return;
    double mae;
    double mfe;
    int64_t bars_held;
};
#pragma pack(pop)

static_assert(sizeof(PackedTradeRecord) == 122, "PackedTradeRecord must match NumPy TRADE_DTYPE (122 bytes)");

// Spread is already embedded in raw_entry/raw_exit (Long: Ask in, Bid out; Short: Bid in, Ask out).
inline double record_trade(
    std::vector<TradeRecord>& trades,
    int64_t entry_idx,
    int64_t exit_idx,
    int64_t entry_time_ns,
    int64_t exit_time_ns,
    int8_t direction,
    int8_t exit_reason,
    double raw_entry,
    double raw_exit,
    double slippage_price,
    double commission_rate,
    double swap_cost,
    double mae,
    double mfe) noexcept
{
    double eff_entry = 0.0;
    double eff_exit = 0.0;
    if (direction == 1) {
        eff_entry = raw_entry + slippage_price;
        eff_exit = raw_exit - slippage_price;
    } else {
        eff_entry = raw_entry - slippage_price;
        eff_exit = raw_exit + slippage_price;
    }

    const double ddir = static_cast<double>(direction);
    const double commission_cost = commission_rate * raw_entry;
    const double gross_ret = ddir * (raw_exit - raw_entry) / raw_entry;
    const double net_pnl_price = ddir * (eff_exit - eff_entry) - commission_cost - swap_cost;
    const double net_ret = net_pnl_price / raw_entry;

    trades.push_back(TradeRecord{
        entry_idx,
        exit_idx,
        entry_time_ns,
        exit_time_ns,
        raw_entry,
        raw_exit,
        eff_entry,
        eff_exit,
        commission_cost,
        swap_cost,
        gross_ret,
        net_ret,
        mae,
        mfe,
        exit_idx - entry_idx + 1,
        direction,
        exit_reason,
    });
    return net_ret;
}

inline double unrealized_net_return(
    double exit_side_price,
    int8_t direction,
    double raw_entry,
    double slippage_price,
    double commission_rate,
    double swap_cost) noexcept
{
    double eff_entry = 0.0;
    double eff_exit = 0.0;
    if (direction == 1) {
        eff_entry = raw_entry + slippage_price;
        eff_exit = exit_side_price - slippage_price;
    } else {
        eff_entry = raw_entry - slippage_price;
        eff_exit = exit_side_price + slippage_price;
    }
    const double commission_cost = commission_rate * raw_entry;
    return (static_cast<double>(direction) * (eff_exit - eff_entry) - commission_cost - swap_cost) / raw_entry;
}

struct SimOutput {
    std::vector<TradeRecord> trades;
    std::vector<int32_t> unique_dates;
    std::vector<double> daily_equity;
    double bar_max_dd = 0.0;
};

struct SimInputs {
    int64_t n = 0;
    const int64_t* timestamps_ns = nullptr;
    const double* open_ = nullptr;
    const double* high = nullptr;
    const double* low = nullptr;
    const double* close = nullptr;
    const double* ask_open = nullptr;
    const double* ask_high = nullptr;
    const double* ask_low = nullptr;
    const double* ask_close = nullptr;
    const int32_t* server_date_id = nullptr;
    const int8_t* server_weekday = nullptr;
    const int8_t* action_type = nullptr;
    const double* buy_stop_price = nullptr;
    const double* sell_stop_price = nullptr;
    const double* long_sl_price = nullptr;
    const double* long_tp_price = nullptr;
    const double* short_sl_price = nullptr;
    const double* short_tp_price = nullptr;
    const double* trail_activation_dist = nullptr;
    const double* trail_offset_dist = nullptr;
    const int8_t* force_exit = nullptr;
    const int8_t* cancel_pending = nullptr;
    double slippage_price = 0.0;
    double commission_rate = 0.0;
    double swap_long_daily = 0.0;
    double swap_short_daily = 0.0;
    int swap_3x_weekday = 2;
    bool be_lock_only = false;
    int64_t stagnant_timeout_ns = 0;
};

inline SimOutput simulate_bars(const SimInputs& in) {
    SimOutput out;
    const int64_t n = in.n;
    if (n <= 0) {
        return out;
    }

    int64_t n_days = 1;
    for (int64_t i = 1; i < n; ++i) {
        if (in.server_date_id[i] != in.server_date_id[i - 1]) {
            ++n_days;
        }
    }

    out.unique_dates.resize(static_cast<size_t>(n_days));
    out.daily_equity.assign(static_cast<size_t>(n_days), 1.0);
    out.trades.reserve(static_cast<size_t>(std::min<int64_t>(std::max<int64_t>(n / 1000, 1024), 65536)));

    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

    int8_t pos_dir = 0;
    int64_t pos_entry_idx = 0;
    int64_t pos_entry_time = 0;
    double raw_entry = 0.0;
    double pos_sl = kNaN;
    double pos_tp = kNaN;
    double pos_trail_act = kNaN;
    double pos_trail_off = kNaN;
    double pos_peak = 0.0;
    double pos_trough = 0.0;
    bool trail_active = false;
    double swap_cost = 0.0;
    double mae = 0.0;
    double mfe = 0.0;

    bool has_buy_stop = false;
    double pend_buy_price = kNaN;
    double pend_buy_sl = kNaN;
    double pend_buy_tp = kNaN;
    bool has_sell_stop = false;
    double pend_sell_price = kNaN;
    double pend_sell_sl = kNaN;
    double pend_sell_tp = kNaN;
    double pend_trail_act = kNaN;
    double pend_trail_off = kNaN;

    double realized_eq = 1.0;
    double peak_eq = 1.0;
    double bar_max_dd = 0.0;

    size_t day_idx = 0;
    int32_t cur_date = in.server_date_id[0];
    int32_t* __restrict u_dates = out.unique_dates.data();
    double* __restrict d_eq = out.daily_equity.data();
    u_dates[0] = cur_date;
    double cur_day_eq = 1.0;

    // IEEE-754 NaN test avoiding CRT fpclassify overhead under MSVC /fp:precise
    auto is_nan = [](double x) noexcept -> bool { return x != x; };

    const int64_t* __restrict ts = in.timestamps_ns;
    const double* __restrict open_ = in.open_;
    const double* __restrict high = in.high;
    const double* __restrict low = in.low;
    const double* __restrict close = in.close;
    const double* __restrict a_open = in.ask_open;
    const double* __restrict a_high = in.ask_high;
    const double* __restrict a_low = in.ask_low;
    const double* __restrict a_close = in.ask_close;
    const int32_t* __restrict s_date = in.server_date_id;
    const int8_t* __restrict s_wd = in.server_weekday;
    const int8_t* __restrict act_arr = in.action_type;
    const double* __restrict bs_arr = in.buy_stop_price;
    const double* __restrict ss_arr = in.sell_stop_price;
    const double* __restrict lsl_arr = in.long_sl_price;
    const double* __restrict ltp_arr = in.long_tp_price;
    const double* __restrict ssl_arr = in.short_sl_price;
    const double* __restrict stp_arr = in.short_tp_price;
    const double* __restrict tact_arr = in.trail_activation_dist;
    const double* __restrict toff_arr = in.trail_offset_dist;
    const int8_t* __restrict fx_arr = in.force_exit;
    const int8_t* __restrict cp_arr = in.cancel_pending;

    const double slip_p = in.slippage_price;
    const double comm_r = in.commission_rate;
    const double swap_l = in.swap_long_daily;
    const double swap_s = in.swap_short_daily;
    const int swap_3x = in.swap_3x_weekday;
    const bool be_only = in.be_lock_only;
    const int64_t stag_ns = in.stagnant_timeout_ns;

    for (int64_t i = 0; i < n; ++i) {
        const int32_t d_i = s_date[i];
        if (d_i != cur_date) {
            d_eq[day_idx] = cur_day_eq;
            if (pos_dir != 0 && d_i > cur_date) {
                const double days_mult = (static_cast<int>(s_wd[i - 1]) == swap_3x) ? 3.0 : 1.0;
                const double swap_rate = (pos_dir == 1) ? swap_l : swap_s;
                swap_cost -= swap_rate * raw_entry * days_mult;
            }
            ++day_idx;
            cur_date = d_i;
            u_dates[day_idx] = cur_date;
        }

        // 1. Cancel pending orders if requested
        if (cp_arr[i] == 1) {
            has_buy_stop = false;
            has_sell_stop = false;
        }

        // 2. Time-based forced exit (or optional stagnant timeout) at executable side open
        bool should_time_exit = false;
        double time_exit_px = 0.0;
        if (pos_dir != 0) {
            time_exit_px = (pos_dir == 1) ? open_[i] : a_open[i];
            if (fx_arr[i] == 1) {
                should_time_exit = true;
            } else if (stag_ns > 0 && !trail_active) {
                if ((ts[i] - pos_entry_time) >= stag_ns) {
                    if (static_cast<double>(pos_dir) * (time_exit_px - raw_entry) <= 0.0) {
                        should_time_exit = true;
                    }
                }
            }
        }

        if (should_time_exit) {
            const double net_ret = record_trade(
                out.trades, pos_entry_idx, i, pos_entry_time, ts[i],
                pos_dir, EXIT_TIME, raw_entry, time_exit_px,
                slip_p, comm_r, swap_cost, mae, mfe);
            realized_eq = std::max(0.0, realized_eq * (1.0 + net_ret));
            if (realized_eq > peak_eq) peak_eq = realized_eq;
            if (peak_eq > 0.0) {
                const double dd = (peak_eq - realized_eq) / peak_eq;
                if (dd > bar_max_dd) bar_max_dd = dd;
            }
            pos_dir = 0;
            trail_active = false;
            swap_cost = 0.0;
        }

        bool entered_via_stop = false;

        // 3. Entry / pending stop arming when flat
        if (pos_dir == 0) {
            const int8_t act = act_arr[i];
            if (act != ACTION_NONE) {
                if (act == ACTION_MARKET_LONG) {
                    pos_dir = 1;
                    pos_entry_idx = i;
                    pos_entry_time = ts[i];
                    raw_entry = a_open[i];
                    pos_sl = lsl_arr[i];
                    pos_tp = ltp_arr[i];
                    pos_trail_act = tact_arr[i];
                    pos_trail_off = toff_arr[i];
                    pos_peak = raw_entry;
                    pos_trough = raw_entry;
                    trail_active = false;
                    swap_cost = 0.0;
                    mae = 0.0;
                    mfe = 0.0;
                    has_buy_stop = false;
                    has_sell_stop = false;
                } else if (act == ACTION_MARKET_SHORT) {
                    pos_dir = -1;
                    pos_entry_idx = i;
                    pos_entry_time = ts[i];
                    raw_entry = open_[i];
                    pos_sl = ssl_arr[i];
                    pos_tp = stp_arr[i];
                    pos_trail_act = tact_arr[i];
                    pos_trail_off = toff_arr[i];
                    pos_peak = raw_entry;
                    pos_trough = raw_entry;
                    trail_active = false;
                    swap_cost = 0.0;
                    mae = 0.0;
                    mfe = 0.0;
                    has_buy_stop = false;
                    has_sell_stop = false;
                } else if (act == ACTION_OCO_STOP) {
                    has_buy_stop = !is_nan(bs_arr[i]);
                    pend_buy_price = bs_arr[i];
                    pend_buy_sl = lsl_arr[i];
                    pend_buy_tp = ltp_arr[i];
                    has_sell_stop = !is_nan(ss_arr[i]);
                    pend_sell_price = ss_arr[i];
                    pend_sell_sl = ssl_arr[i];
                    pend_sell_tp = stp_arr[i];
                    pend_trail_act = tact_arr[i];
                    pend_trail_off = toff_arr[i];
                } else if (act == ACTION_BUY_STOP) {
                    has_buy_stop = !is_nan(bs_arr[i]);
                    pend_buy_price = bs_arr[i];
                    pend_buy_sl = lsl_arr[i];
                    pend_buy_tp = ltp_arr[i];
                    pend_trail_act = tact_arr[i];
                    pend_trail_off = toff_arr[i];
                } else if (act == ACTION_SELL_STOP) {
                    has_sell_stop = !is_nan(ss_arr[i]);
                    pend_sell_price = ss_arr[i];
                    pend_sell_sl = ssl_arr[i];
                    pend_sell_tp = stp_arr[i];
                    pend_trail_act = tact_arr[i];
                    pend_trail_off = toff_arr[i];
                }
            }
        }

        // 4. Pending Stop / OCO fills (Buy Stop on Ask, Sell Stop on Bid)
        if (pos_dir == 0 && (has_buy_stop || has_sell_stop)) {
            const bool buy_hit = has_buy_stop && a_high[i] >= pend_buy_price;
            const bool sell_hit = has_sell_stop && low[i] <= pend_sell_price;

            int8_t fill_side = 0;
            if (buy_hit && sell_hit) {
                double d_buy = pend_buy_price - a_open[i];
                if (d_buy < 0.0) d_buy = 0.0;
                double d_sell = open_[i] - pend_sell_price;
                if (d_sell < 0.0) d_sell = 0.0;
                fill_side = (d_buy <= d_sell) ? 1 : -1;
            } else if (buy_hit) {
                fill_side = 1;
            } else if (sell_hit) {
                fill_side = -1;
            }

            if (fill_side == 1) {
                pos_dir = 1;
                pos_entry_idx = i;
                pos_entry_time = ts[i];
                raw_entry = (a_open[i] > pend_buy_price) ? a_open[i] : pend_buy_price;
                pos_sl = pend_buy_sl;
                pos_tp = pend_buy_tp;
                pos_trail_act = pend_trail_act;
                pos_trail_off = pend_trail_off;
                pos_peak = raw_entry;
                pos_trough = raw_entry;
                trail_active = false;
                swap_cost = 0.0;
                mae = 0.0;
                mfe = 0.0;
                entered_via_stop = true;
                has_buy_stop = false;
                has_sell_stop = false;
            } else if (fill_side == -1) {
                pos_dir = -1;
                pos_entry_idx = i;
                pos_entry_time = ts[i];
                raw_entry = (open_[i] < pend_sell_price) ? open_[i] : pend_sell_price;
                pos_sl = pend_sell_sl;
                pos_tp = pend_sell_tp;
                pos_trail_act = pend_trail_act;
                pos_trail_off = pend_trail_off;
                pos_peak = raw_entry;
                pos_trough = raw_entry;
                trail_active = false;
                swap_cost = 0.0;
                mae = 0.0;
                mfe = 0.0;
                entered_via_stop = true;
                has_buy_stop = false;
                has_sell_stop = false;
            }
        }

        // 5. Active position management (SL strictly BEFORE TP)
        if (pos_dir == 1) {
            // Long exits, trailing, and MTM use Bid
            const double adv_ret = (low[i] - raw_entry) / raw_entry;
            const double fav_ret = (high[i] - raw_entry) / raw_entry;
            if (adv_ret < mae) mae = adv_ret;
            if (fav_ret > mfe) mfe = fav_ret;

            bool exited = false;
            int8_t exit_reason = 0;
            double raw_exit = 0.0;

            if (!is_nan(pos_sl) && low[i] <= pos_sl) {
                raw_exit = entered_via_stop ? pos_sl : ((open_[i] < pos_sl) ? open_[i] : pos_sl);
                exit_reason = trail_active ? EXIT_TRAILING_SL : EXIT_SL;
                exited = true;
            } else if (!is_nan(pos_tp) && high[i] >= pos_tp) {
                raw_exit = entered_via_stop ? pos_tp : ((open_[i] > pos_tp) ? open_[i] : pos_tp);
                exit_reason = EXIT_TP;
                exited = true;
            }

            if (exited) {
                const double net_ret = record_trade(
                    out.trades, pos_entry_idx, i, pos_entry_time, ts[i],
                    1, exit_reason, raw_entry, raw_exit,
                    slip_p, comm_r, swap_cost, mae, mfe);
                realized_eq = std::max(0.0, realized_eq * (1.0 + net_ret));
                if (realized_eq > peak_eq) peak_eq = realized_eq;
                if (peak_eq > 0.0) {
                    const double dd = (peak_eq - realized_eq) / peak_eq;
                    if (dd > bar_max_dd) bar_max_dd = dd;
                }
                pos_dir = 0;
                trail_active = false;
                swap_cost = 0.0;
                cur_day_eq = realized_eq;
            } else {
                const double unr_adv = unrealized_net_return(low[i], 1, raw_entry, slip_p, comm_r, swap_cost);
                const double eq_adv = std::max(0.0, realized_eq * (1.0 + unr_adv));
                const double unr_fav = unrealized_net_return(high[i], 1, raw_entry, slip_p, comm_r, swap_cost);
                const double eq_fav = std::max(0.0, realized_eq * (1.0 + unr_fav));
                if (eq_fav > peak_eq) peak_eq = eq_fav;
                if (peak_eq > 0.0) {
                    const double dd = (peak_eq - eq_adv) / peak_eq;
                    if (dd > bar_max_dd) bar_max_dd = dd;
                }
                const double unr_close = unrealized_net_return(close[i], 1, raw_entry, slip_p, comm_r, swap_cost);
                cur_day_eq = std::max(0.0, realized_eq * (1.0 + unr_close));

                if (high[i] > pos_peak) pos_peak = high[i];
                if (!is_nan(pos_trail_act) && pos_trail_act > 0.0) {
                    if ((pos_peak - raw_entry) >= pos_trail_act) {
                        trail_active = true;
                        double cand_sl = 0.0;
                        if (be_only) {
                            cand_sl = raw_entry;
                        } else {
                            const double off = (!is_nan(pos_trail_off) && pos_trail_off > 0.0)
                                ? pos_trail_off
                                : pos_trail_act;
                            cand_sl = pos_peak - off;
                        }
                        if (is_nan(pos_sl) || cand_sl > pos_sl) {
                            pos_sl = cand_sl;
                        }
                    }
                }
            }
        } else if (pos_dir == -1) {
            // Short exits, trailing, and MTM use Ask
            const double adv_ret = (raw_entry - a_high[i]) / raw_entry;
            const double fav_ret = (raw_entry - a_low[i]) / raw_entry;
            if (adv_ret < mae) mae = adv_ret;
            if (fav_ret > mfe) mfe = fav_ret;

            bool exited = false;
            int8_t exit_reason = 0;
            double raw_exit = 0.0;

            if (!is_nan(pos_sl) && a_high[i] >= pos_sl) {
                raw_exit = entered_via_stop ? pos_sl : ((a_open[i] > pos_sl) ? a_open[i] : pos_sl);
                exit_reason = trail_active ? EXIT_TRAILING_SL : EXIT_SL;
                exited = true;
            } else if (!is_nan(pos_tp) && a_low[i] <= pos_tp) {
                raw_exit = entered_via_stop ? pos_tp : ((a_open[i] < pos_tp) ? a_open[i] : pos_tp);
                exit_reason = EXIT_TP;
                exited = true;
            }

            if (exited) {
                const double net_ret = record_trade(
                    out.trades, pos_entry_idx, i, pos_entry_time, ts[i],
                    -1, exit_reason, raw_entry, raw_exit,
                    slip_p, comm_r, swap_cost, mae, mfe);
                realized_eq = std::max(0.0, realized_eq * (1.0 + net_ret));
                if (realized_eq > peak_eq) peak_eq = realized_eq;
                if (peak_eq > 0.0) {
                    const double dd = (peak_eq - realized_eq) / peak_eq;
                    if (dd > bar_max_dd) bar_max_dd = dd;
                }
                pos_dir = 0;
                trail_active = false;
                swap_cost = 0.0;
                cur_day_eq = realized_eq;
            } else {
                const double unr_adv = unrealized_net_return(a_high[i], -1, raw_entry, slip_p, comm_r, swap_cost);
                const double eq_adv = std::max(0.0, realized_eq * (1.0 + unr_adv));
                const double unr_fav = unrealized_net_return(a_low[i], -1, raw_entry, slip_p, comm_r, swap_cost);
                const double eq_fav = std::max(0.0, realized_eq * (1.0 + unr_fav));
                if (eq_fav > peak_eq) peak_eq = eq_fav;
                if (peak_eq > 0.0) {
                    const double dd = (peak_eq - eq_adv) / peak_eq;
                    if (dd > bar_max_dd) bar_max_dd = dd;
                }
                const double unr_close = unrealized_net_return(a_close[i], -1, raw_entry, slip_p, comm_r, swap_cost);
                cur_day_eq = std::max(0.0, realized_eq * (1.0 + unr_close));

                if (a_low[i] < pos_trough) pos_trough = a_low[i];
                if (!is_nan(pos_trail_act) && pos_trail_act > 0.0) {
                    if ((raw_entry - pos_trough) >= pos_trail_act) {
                        trail_active = true;
                        double cand_sl = 0.0;
                        if (be_only) {
                            cand_sl = raw_entry;
                        } else {
                            const double off = (!is_nan(pos_trail_off) && pos_trail_off > 0.0)
                                ? pos_trail_off
                                : pos_trail_act;
                            cand_sl = pos_trough + off;
                        }
                        if (is_nan(pos_sl) || cand_sl < pos_sl) {
                            pos_sl = cand_sl;
                        }
                    }
                }
            }
        } else {
            cur_day_eq = realized_eq;
        }
    }

    d_eq[day_idx] = cur_day_eq;

    // Close any open position at final bar close (Bid for Long, Ask for Short)
    if (pos_dir != 0) {
        const int64_t last_i = n - 1;
        const double final_exit = (pos_dir == 1) ? close[last_i] : a_close[last_i];
        const double net_ret = record_trade(
            out.trades, pos_entry_idx, last_i, pos_entry_time, ts[last_i],
            pos_dir, EXIT_EOD, raw_entry, final_exit,
            slip_p, comm_r, swap_cost, mae, mfe);
        realized_eq = std::max(0.0, realized_eq * (1.0 + net_ret));
        if (realized_eq > peak_eq) peak_eq = realized_eq;
        if (peak_eq > 0.0) {
            const double dd = (peak_eq - realized_eq) / peak_eq;
            if (dd > bar_max_dd) bar_max_dd = dd;
        }
        d_eq[day_idx] = realized_eq;
    }

    out.bar_max_dd = bar_max_dd;
    return out;
}

}  // namespace quant_sim
