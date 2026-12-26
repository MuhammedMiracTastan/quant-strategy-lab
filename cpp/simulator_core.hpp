#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(_MSC_VER)
#  define QUANT_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#  define QUANT_RESTRICT __restrict__
#else
#  define QUANT_RESTRICT
#endif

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
    std::vector<PackedTradeRecord>& trades,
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

    trades.push_back(PackedTradeRecord{
        entry_idx,
        exit_idx,
        entry_time_ns,
        exit_time_ns,
        direction,
        exit_reason,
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
    std::vector<PackedTradeRecord> trades;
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

    const size_t init_days = static_cast<size_t>(std::min<int64_t>(std::max<int64_t>(n / 500, 64), 8192));
    out.unique_dates.reserve(init_days);
    out.daily_equity.reserve(init_days);
    out.trades.reserve(static_cast<size_t>(std::min<int64_t>(std::max<int64_t>(n / 1000, 1024), 65536)));

    constexpr double kInf = std::numeric_limits<double>::infinity();
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

    // IEEE-754 NaN test avoiding CRT fpclassify overhead under MSVC /fp:precise
    auto is_nan = [](double x) noexcept -> bool { return x != x; };

    int8_t pos_dir = 0;
    int64_t pos_entry_idx = 0;
    int64_t pos_entry_time = 0;
    double raw_entry = 0.0;
    double eff_sl = -kInf;
    double eff_tp = kInf;
    double pos_trail_act = 0.0;
    double trail_eff_off = 0.0;
    bool has_trail = false;
    double pos_min_px = 0.0;
    double pos_max_px = 0.0;
    bool trail_active = false;
    double swap_cost = 0.0;
    double mae = 0.0;
    double mfe = 0.0;
    double fav_thresh_px = -kInf;
    double adv_thresh_px = kInf;

    bool has_buy_stop = false;
    double pend_buy_price = kNaN;
    double pend_buy_sl = kNaN;
    double pend_buy_tp = kNaN;
    double eff_buy_stop = kInf;
    bool has_sell_stop = false;
    double pend_sell_price = kNaN;
    double pend_sell_sl = kNaN;
    double pend_sell_tp = kNaN;
    double eff_sell_stop = -kInf;
    bool has_pending = false;
    double pend_trail_act = kNaN;
    double pend_trail_off = kNaN;

    double realized_eq = 1.0;
    double peak_eq = 1.0;
    double bar_max_dd = 0.0;

    const int64_t* QUANT_RESTRICT ts = in.timestamps_ns;
    const double* QUANT_RESTRICT open_ = in.open_;
    const double* QUANT_RESTRICT high = in.high;
    const double* QUANT_RESTRICT low = in.low;
    const double* QUANT_RESTRICT close = in.close;
    const double* QUANT_RESTRICT a_open = in.ask_open;
    const double* QUANT_RESTRICT a_high = in.ask_high;
    const double* QUANT_RESTRICT a_low = in.ask_low;
    const double* QUANT_RESTRICT a_close = in.ask_close;
    const int32_t* QUANT_RESTRICT s_date = in.server_date_id;
    const int8_t* QUANT_RESTRICT s_wd = in.server_weekday;
    const int8_t* QUANT_RESTRICT act_arr = in.action_type;
    const double* QUANT_RESTRICT bs_arr = in.buy_stop_price;
    const double* QUANT_RESTRICT ss_arr = in.sell_stop_price;
    const double* QUANT_RESTRICT lsl_arr = in.long_sl_price;
    const double* QUANT_RESTRICT ltp_arr = in.long_tp_price;
    const double* QUANT_RESTRICT ssl_arr = in.short_sl_price;
    const double* QUANT_RESTRICT stp_arr = in.short_tp_price;
    const double* QUANT_RESTRICT tact_arr = in.trail_activation_dist;
    const double* QUANT_RESTRICT toff_arr = in.trail_offset_dist;
    const int8_t* QUANT_RESTRICT fx_arr = in.force_exit;
    const int8_t* QUANT_RESTRICT cp_arr = in.cancel_pending;

    // Loop-invariant flags hoisted out of the M1 loop
    const double slip_p = in.slippage_price;
    const double two_slip = 2.0 * slip_p;
    const double comm_r = in.commission_rate;
    const double swap_l = in.swap_long_daily;
    const double swap_s = in.swap_short_daily;
    const bool has_swap = (swap_l != 0.0 || swap_s != 0.0);
    const int swap_3x = in.swap_3x_weekday;
    const bool be_only = in.be_lock_only;
    const int64_t stag_ns = in.stagnant_timeout_ns;
    const bool has_stagnant = (stag_ns > 0);

    int32_t cur_date = s_date[0];
    out.unique_dates.push_back(cur_date);

    auto sync_pending = [&]() noexcept {
        has_pending = has_buy_stop || has_sell_stop;
        eff_buy_stop = has_buy_stop ? pend_buy_price : kInf;
        eff_sell_stop = has_sell_stop ? pend_sell_price : -kInf;
    };

    auto update_mtm_thresholds = [&]() noexcept {
        if (pos_dir == 0) {
            return;
        }
        if (!(raw_entry > 0.0) || !(realized_eq > 0.0) || is_nan(peak_eq) || is_nan(swap_cost)) {
            if (pos_dir == 1) {
                fav_thresh_px = -kInf;
                adv_thresh_px = kInf;
            } else {
                fav_thresh_px = kInf;
                adv_thresh_px = -kInf;
            }
            return;
        }
        const double total_cost = two_slip + comm_r * raw_entry + swap_cost;
        const double pad = 1e-9 * std::abs(raw_entry) + 1e-12;
        if (pos_dir == 1) {
            fav_thresh_px = raw_entry * (peak_eq / realized_eq) + total_cost - pad;
            adv_thresh_px = (peak_eq <= 0.0 || bar_max_dd >= 1.0)
                ? -kInf
                : (raw_entry * (peak_eq * (1.0 - bar_max_dd) / realized_eq) + total_cost + pad);
        } else {
            fav_thresh_px = 2.0 * raw_entry - total_cost - raw_entry * (peak_eq / realized_eq) + pad;
            adv_thresh_px = (peak_eq <= 0.0 || bar_max_dd >= 1.0)
                ? kInf
                : (2.0 * raw_entry - total_cost - raw_entry * (peak_eq * (1.0 - bar_max_dd) / realized_eq) - pad);
        }
    };

    auto enter_position = [&](int8_t dir, int64_t idx, double entry_px,
                              double raw_sl, double raw_tp, double raw_tact, double raw_toff) noexcept {
        pos_dir = dir;
        pos_entry_idx = idx;
        pos_entry_time = ts[idx];
        raw_entry = entry_px;
        eff_sl = is_nan(raw_sl) ? (dir == 1 ? -kInf : kInf) : raw_sl;
        eff_tp = is_nan(raw_tp) ? (dir == 1 ? kInf : -kInf) : raw_tp;
        has_trail = (!is_nan(raw_tact) && raw_tact > 0.0);
        pos_trail_act = has_trail ? raw_tact : 0.0;
        trail_eff_off = has_trail
            ? ((!is_nan(raw_toff) && raw_toff > 0.0) ? raw_toff : raw_tact)
            : 0.0;
        pos_min_px = entry_px;
        pos_max_px = entry_px;
        trail_active = false;
        swap_cost = 0.0;
        mae = 0.0;
        mfe = 0.0;
        has_buy_stop = false;
        has_sell_stop = false;
        sync_pending();
        update_mtm_thresholds();
    };

    for (int64_t i = 0; i < n; ++i) {
        // Fast-paths for quiet bars (0-ULP exact)
        if (pos_dir == 0 && !has_pending) [[likely]] {
            const uint64_t cd32 = static_cast<uint32_t>(cur_date);
            const uint64_t cd64 = cd32 | (cd32 << 32);
            while (i + 16 <= n) {
                uint64_t a0 = 0;
                uint64_t a1 = 0;
                std::memcpy(&a0, act_arr + i, 8);
                std::memcpy(&a1, act_arr + i + 8, 8);
                if ((a0 | a1) != 0) break;
                uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                uint64_t d4 = 0, d5 = 0, d6 = 0, d7 = 0;
                std::memcpy(&d0, s_date + i, 8);
                std::memcpy(&d1, s_date + i + 2, 8);
                std::memcpy(&d2, s_date + i + 4, 8);
                std::memcpy(&d3, s_date + i + 6, 8);
                std::memcpy(&d4, s_date + i + 8, 8);
                std::memcpy(&d5, s_date + i + 10, 8);
                std::memcpy(&d6, s_date + i + 12, 8);
                std::memcpy(&d7, s_date + i + 14, 8);
                const uint64_t diff = (d0 ^ cd64) | (d1 ^ cd64) | (d2 ^ cd64) | (d3 ^ cd64)
                                    | (d4 ^ cd64) | (d5 ^ cd64) | (d6 ^ cd64) | (d7 ^ cd64);
                if (diff != 0) break;
                i += 16;
            }
            while (i < n && act_arr[i] == ACTION_NONE && s_date[i] == cur_date) {
                ++i;
            }
            if (i >= n) break;
        } else if (pos_dir == 0) {
            while (i < n && s_date[i] == cur_date && cp_arr[i] == 0
                   && act_arr[i] == ACTION_NONE
                   && a_high[i] < eff_buy_stop && low[i] > eff_sell_stop) {
                ++i;
            }
            if (i >= n) break;
        } else if (!has_stagnant || trail_active) {
            if (pos_dir == 1) {
                const double quiet_lo = std::max(eff_sl, std::max(pos_min_px, adv_thresh_px));
                const double quiet_hi = std::min(eff_tp, std::min(pos_max_px, fav_thresh_px));
                while (i < n && s_date[i] == cur_date && fx_arr[i] == 0
                       && low[i] > quiet_lo && high[i] < quiet_hi) {
                    ++i;
                }
                if (i >= n) break;
            } else {
                const double quiet_hi = std::min(eff_sl, std::min(pos_max_px, adv_thresh_px));
                const double quiet_lo = std::max(eff_tp, std::max(pos_min_px, fav_thresh_px));
                while (i < n && s_date[i] == cur_date && fx_arr[i] == 0
                       && a_high[i] < quiet_hi && a_low[i] > quiet_lo) {
                    ++i;
                }
                if (i >= n) break;
            }
        }

        const int32_t d_i = s_date[i];
        if (d_i != cur_date) [[unlikely]] {
            // Lazy day-end equity computed exactly once per calendar transition
            if (pos_dir == 0) {
                out.daily_equity.push_back(realized_eq);
            } else {
                const double prev_close_side = (pos_dir == 1) ? close[i - 1] : a_close[i - 1];
                const double unr_close = unrealized_net_return(
                    prev_close_side, pos_dir, raw_entry, slip_p, comm_r, swap_cost);
                out.daily_equity.push_back(std::max(0.0, realized_eq * (1.0 + unr_close)));
                if (has_swap && d_i > cur_date) {
                    const double days_mult = (static_cast<int>(s_wd[i - 1]) == swap_3x) ? 3.0 : 1.0;
                    const double swap_rate = (pos_dir == 1) ? swap_l : swap_s;
                    swap_cost -= swap_rate * raw_entry * days_mult;
                    update_mtm_thresholds();
                }
            }
            cur_date = d_i;
            out.unique_dates.push_back(cur_date);
        }

        // 1. Cancel pending orders if requested
        if (has_pending && cp_arr[i] == 1) {
            has_buy_stop = false;
            has_sell_stop = false;
            sync_pending();
        }

        // 2. Time-based forced exit (or optional stagnant timeout) at executable side open
        if (pos_dir != 0) {
            bool should_time_exit = false;
            double time_exit_px = 0.0;
            if (fx_arr[i] == 1) {
                time_exit_px = (pos_dir == 1) ? open_[i] : a_open[i];
                should_time_exit = true;
            } else if (has_stagnant && !trail_active) {
                if ((ts[i] - pos_entry_time) >= stag_ns) {
                    time_exit_px = (pos_dir == 1) ? open_[i] : a_open[i];
                    if (static_cast<double>(pos_dir) * (time_exit_px - raw_entry) <= 0.0) {
                        should_time_exit = true;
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
        }

        bool entered_via_stop = false;

        // 3. Entry / pending stop arming when flat
        if (pos_dir == 0) {
            const int8_t act = act_arr[i];
            if (act != ACTION_NONE) {
                if (act == ACTION_MARKET_LONG) {
                    enter_position(1, i, a_open[i], lsl_arr[i], ltp_arr[i], tact_arr[i], toff_arr[i]);
                } else if (act == ACTION_MARKET_SHORT) {
                    enter_position(-1, i, open_[i], ssl_arr[i], stp_arr[i], tact_arr[i], toff_arr[i]);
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
                    sync_pending();
                } else if (act == ACTION_BUY_STOP) {
                    has_buy_stop = !is_nan(bs_arr[i]);
                    pend_buy_price = bs_arr[i];
                    pend_buy_sl = lsl_arr[i];
                    pend_buy_tp = ltp_arr[i];
                    pend_trail_act = tact_arr[i];
                    pend_trail_off = toff_arr[i];
                    sync_pending();
                } else if (act == ACTION_SELL_STOP) {
                    has_sell_stop = !is_nan(ss_arr[i]);
                    pend_sell_price = ss_arr[i];
                    pend_sell_sl = ssl_arr[i];
                    pend_sell_tp = stp_arr[i];
                    pend_trail_act = tact_arr[i];
                    pend_trail_off = toff_arr[i];
                    sync_pending();
                }
            }
        }

        // 4. Pending Stop / OCO fills (Buy Stop on Ask, Sell Stop on Bid)
        if (pos_dir == 0 && has_pending) {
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
                const double fill_px = (a_open[i] > pend_buy_price) ? a_open[i] : pend_buy_price;
                enter_position(1, i, fill_px, pend_buy_sl, pend_buy_tp, pend_trail_act, pend_trail_off);
                entered_via_stop = true;
            } else if (fill_side == -1) {
                const double fill_px = (open_[i] < pend_sell_price) ? open_[i] : pend_sell_price;
                enter_position(-1, i, fill_px, pend_sell_sl, pend_sell_tp, pend_trail_act, pend_trail_off);
                entered_via_stop = true;
            }
        }

        // 5. Active position management (SL strictly BEFORE TP)
        if (pos_dir == 1) {
            // Long exits, trailing, and MTM use Bid
            const double lo = low[i];
            const double hi = high[i];
            const bool new_adv = (lo < pos_min_px);
            const bool new_fav = (hi > pos_max_px);
            if (new_adv) {
                pos_min_px = lo;
                mae = (lo - raw_entry) / raw_entry;
            }
            if (new_fav) {
                pos_max_px = hi;
                mfe = (hi - raw_entry) / raw_entry;
            }

            bool exited = false;
            int8_t exit_reason = 0;
            double raw_exit = 0.0;

            if (lo <= eff_sl) {
                raw_exit = entered_via_stop ? eff_sl : ((open_[i] < eff_sl) ? open_[i] : eff_sl);
                exit_reason = trail_active ? EXIT_TRAILING_SL : EXIT_SL;
                exited = true;
            } else if (hi >= eff_tp) {
                raw_exit = entered_via_stop ? eff_tp : ((open_[i] > eff_tp) ? open_[i] : eff_tp);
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
            } else {
                bool mtm_dirty = false;
                if (hi >= fav_thresh_px) {
                    const double unr_fav = unrealized_net_return(hi, 1, raw_entry, slip_p, comm_r, swap_cost);
                    const double eq_fav = std::max(0.0, realized_eq * (1.0 + unr_fav));
                    if (eq_fav > peak_eq) {
                        peak_eq = eq_fav;
                        mtm_dirty = true;
                    }
                }
                if (mtm_dirty) {
                    update_mtm_thresholds();
                }
                if (lo <= adv_thresh_px && peak_eq > 0.0) {
                    const double unr_adv = unrealized_net_return(lo, 1, raw_entry, slip_p, comm_r, swap_cost);
                    const double eq_adv = std::max(0.0, realized_eq * (1.0 + unr_adv));
                    const double dd = (peak_eq - eq_adv) / peak_eq;
                    if (dd > bar_max_dd) {
                        bar_max_dd = dd;
                        update_mtm_thresholds();
                    }
                }
                if (new_fav && has_trail && (pos_max_px - raw_entry) >= pos_trail_act) {
                    trail_active = true;
                    const double cand_sl = be_only ? raw_entry : (pos_max_px - trail_eff_off);
                    if (cand_sl > eff_sl) {
                        eff_sl = cand_sl;
                    }
                }
            }
        } else if (pos_dir == -1) {
            // Short exits, trailing, and MTM use Ask
            const double hi = a_high[i];
            const double lo = a_low[i];
            const bool new_adv = (hi > pos_max_px);
            const bool new_fav = (lo < pos_min_px);
            if (new_adv) {
                pos_max_px = hi;
                mae = (raw_entry - hi) / raw_entry;
            }
            if (new_fav) {
                pos_min_px = lo;
                mfe = (raw_entry - lo) / raw_entry;
            }

            bool exited = false;
            int8_t exit_reason = 0;
            double raw_exit = 0.0;

            if (hi >= eff_sl) {
                raw_exit = entered_via_stop ? eff_sl : ((a_open[i] > eff_sl) ? a_open[i] : eff_sl);
                exit_reason = trail_active ? EXIT_TRAILING_SL : EXIT_SL;
                exited = true;
            } else if (lo <= eff_tp) {
                raw_exit = entered_via_stop ? eff_tp : ((a_open[i] < eff_tp) ? a_open[i] : eff_tp);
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
            } else {
                bool mtm_dirty = false;
                if (lo <= fav_thresh_px) {
                    const double unr_fav = unrealized_net_return(lo, -1, raw_entry, slip_p, comm_r, swap_cost);
                    const double eq_fav = std::max(0.0, realized_eq * (1.0 + unr_fav));
                    if (eq_fav > peak_eq) {
                        peak_eq = eq_fav;
                        mtm_dirty = true;
                    }
                }
                if (mtm_dirty) {
                    update_mtm_thresholds();
                }
                if (hi >= adv_thresh_px && peak_eq > 0.0) {
                    const double unr_adv = unrealized_net_return(hi, -1, raw_entry, slip_p, comm_r, swap_cost);
                    const double eq_adv = std::max(0.0, realized_eq * (1.0 + unr_adv));
                    const double dd = (peak_eq - eq_adv) / peak_eq;
                    if (dd > bar_max_dd) {
                        bar_max_dd = dd;
                        update_mtm_thresholds();
                    }
                }
                if (new_fav && has_trail && (raw_entry - pos_min_px) >= pos_trail_act) {
                    trail_active = true;
                    const double cand_sl = be_only ? raw_entry : (pos_min_px + trail_eff_off);
                    if (cand_sl < eff_sl) {
                        eff_sl = cand_sl;
                    }
                }
            }
        }
    }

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
    }

    out.daily_equity.push_back(realized_eq);
    out.bar_max_dd = bar_max_dd;
    return out;
}

}  // namespace quant_sim
