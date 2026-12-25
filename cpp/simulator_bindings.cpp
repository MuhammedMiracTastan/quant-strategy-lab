#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>

#include "simulator_core.hpp"

namespace py = pybind11;
using namespace quant_sim;

using ArrI64 = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using ArrI32 = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;
using ArrI8 = py::array_t<int8_t, py::array::c_style | py::array::forcecast>;
using ArrF64 = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

void check_len(const py::buffer_info& bi, py::ssize_t expected, const char* name) {
    if (bi.ndim != 1 || bi.shape[0] != expected) {
        throw std::invalid_argument(std::string("Array '") + name + "' must be 1D with matching length.");
    }
}

py::tuple pack_output(const SimOutput& out) {
    const py::ssize_t n_trades = static_cast<py::ssize_t>(out.trades.size());
    py::array_t<PackedTradeRecord> trades_arr(n_trades);
    if (n_trades > 0) {
        auto* dst = trades_arr.mutable_data();
        for (py::ssize_t i = 0; i < n_trades; ++i) {
            const TradeRecord& t = out.trades[static_cast<size_t>(i)];
            dst[i] = PackedTradeRecord{
                t.entry_idx,
                t.exit_idx,
                t.entry_time_ns,
                t.exit_time_ns,
                t.direction,
                t.exit_reason,
                t.raw_entry_price,
                t.raw_exit_price,
                t.entry_price,
                t.exit_price,
                t.commission_cost,
                t.swap_cost,
                t.gross_return,
                t.net_return,
                t.mae,
                t.mfe,
                t.bars_held,
            };
        }
    }

    const py::ssize_t n_days = static_cast<py::ssize_t>(out.unique_dates.size());
    py::array_t<int32_t> dates_arr(n_days);
    py::array_t<double> eq_arr(n_days);
    if (n_days > 0) {
        std::memcpy(dates_arr.mutable_data(), out.unique_dates.data(), static_cast<size_t>(n_days) * sizeof(int32_t));
        std::memcpy(eq_arr.mutable_data(), out.daily_equity.data(), static_cast<size_t>(n_days) * sizeof(double));
    }

    return py::make_tuple(std::move(trades_arr), std::move(dates_arr), std::move(eq_arr), out.bar_max_dd);
}

py::tuple run_impl(
    const ArrI64& timestamps_ns,
    const ArrF64& open_,
    const ArrF64& high,
    const ArrF64& low,
    const ArrF64& close,
    const ArrF64& ask_open,
    const ArrF64& ask_high,
    const ArrF64& ask_low,
    const ArrF64& ask_close,
    const ArrI32& server_date_id,
    const ArrI8& server_weekday,
    const ArrI8& action_type,
    const ArrF64& buy_stop_price,
    const ArrF64& sell_stop_price,
    const ArrF64& long_sl_price,
    const ArrF64& long_tp_price,
    const ArrF64& short_sl_price,
    const ArrF64& short_tp_price,
    const ArrF64& trail_activation_dist,
    const ArrF64& trail_offset_dist,
    const ArrI8& force_exit,
    const ArrI8& cancel_pending,
    double slippage_price,
    double commission_rate,
    double swap_long_daily,
    double swap_short_daily,
    int swap_3x_weekday,
    bool be_lock_only,
    int64_t stagnant_timeout_ns)
{
    auto b_ts = timestamps_ns.request();
    const py::ssize_t n = b_ts.shape[0];
    check_len(b_ts, n, "timestamps_ns");
    check_len(open_.request(), n, "open_");
    check_len(high.request(), n, "high");
    check_len(low.request(), n, "low");
    check_len(close.request(), n, "close");
    check_len(ask_open.request(), n, "ask_open");
    check_len(ask_high.request(), n, "ask_high");
    check_len(ask_low.request(), n, "ask_low");
    check_len(ask_close.request(), n, "ask_close");
    check_len(server_date_id.request(), n, "server_date_id");
    check_len(server_weekday.request(), n, "server_weekday");
    check_len(action_type.request(), n, "action_type");
    check_len(buy_stop_price.request(), n, "buy_stop_price");
    check_len(sell_stop_price.request(), n, "sell_stop_price");
    check_len(long_sl_price.request(), n, "long_sl_price");
    check_len(long_tp_price.request(), n, "long_tp_price");
    check_len(short_sl_price.request(), n, "short_sl_price");
    check_len(short_tp_price.request(), n, "short_tp_price");
    check_len(trail_activation_dist.request(), n, "trail_activation_dist");
    check_len(trail_offset_dist.request(), n, "trail_offset_dist");
    check_len(force_exit.request(), n, "force_exit");
    check_len(cancel_pending.request(), n, "cancel_pending");

    SimInputs in;
    in.n = static_cast<int64_t>(n);
    in.timestamps_ns = timestamps_ns.data();
    in.open_ = open_.data();
    in.high = high.data();
    in.low = low.data();
    in.close = close.data();
    in.ask_open = ask_open.data();
    in.ask_high = ask_high.data();
    in.ask_low = ask_low.data();
    in.ask_close = ask_close.data();
    in.server_date_id = server_date_id.data();
    in.server_weekday = server_weekday.data();
    in.action_type = action_type.data();
    in.buy_stop_price = buy_stop_price.data();
    in.sell_stop_price = sell_stop_price.data();
    in.long_sl_price = long_sl_price.data();
    in.long_tp_price = long_tp_price.data();
    in.short_sl_price = short_sl_price.data();
    in.short_tp_price = short_tp_price.data();
    in.trail_activation_dist = trail_activation_dist.data();
    in.trail_offset_dist = trail_offset_dist.data();
    in.force_exit = force_exit.data();
    in.cancel_pending = cancel_pending.data();
    in.slippage_price = slippage_price;
    in.commission_rate = commission_rate;
    in.swap_long_daily = swap_long_daily;
    in.swap_short_daily = swap_short_daily;
    in.swap_3x_weekday = swap_3x_weekday;
    in.be_lock_only = be_lock_only;
    in.stagnant_timeout_ns = stagnant_timeout_ns;

    SimOutput out;
    {
        py::gil_scoped_release release;
        out = simulate_bars(in);
    }
    return pack_output(out);
}

std::string compiler_info() {
#if defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_VER) + " (C++20 /O2 /fp:precise)";
#elif defined(__clang__)
    return std::string("Clang ") + __clang_version__ + " (C++20 -O3)";
#elif defined(__GNUC__)
    return std::string("GCC ") + __VERSION__ + " (C++20 -O3)";
#else
    return "Unknown C++20 compiler";
#endif
}

}  // namespace

PYBIND11_MODULE(_cpp_simulator, m) {
    m.doc() = "C++20 zero-copy Bid/Ask M1 backtest simulation kernel (pybind11).";

    PYBIND11_NUMPY_DTYPE(
        PackedTradeRecord,
        entry_idx,
        exit_idx,
        entry_time_ns,
        exit_time_ns,
        direction,
        exit_reason,
        raw_entry_price,
        raw_exit_price,
        entry_price,
        exit_price,
        commission_cost,
        swap_cost,
        gross_return,
        net_return,
        mae,
        mfe,
        bars_held);

    m.def(
        "simulate_core",
        [](const ArrI64& timestamps_ns,
           const ArrF64& open_,
           const ArrF64& high,
           const ArrF64& low,
           const ArrF64& close,
           const ArrF64& ask_open,
           const ArrF64& ask_high,
           const ArrF64& ask_low,
           const ArrF64& ask_close,
           const ArrI32& server_date_id,
           const ArrI8& server_weekday,
           const ArrI8& action_type,
           const ArrF64& buy_stop_price,
           const ArrF64& sell_stop_price,
           const ArrF64& long_sl_price,
           const ArrF64& long_tp_price,
           const ArrF64& short_sl_price,
           const ArrF64& short_tp_price,
           const ArrF64& trail_activation_dist,
           const ArrF64& trail_offset_dist,
           const ArrI8& force_exit,
           const ArrI8& cancel_pending,
           double slippage_price,
           double commission_rate,
           double swap_long_daily,
           double swap_short_daily,
           int swap_3x_weekday) {
            return run_impl(
                timestamps_ns, open_, high, low, close,
                ask_open, ask_high, ask_low, ask_close,
                server_date_id, server_weekday, action_type,
                buy_stop_price, sell_stop_price,
                long_sl_price, long_tp_price, short_sl_price, short_tp_price,
                trail_activation_dist, trail_offset_dist,
                force_exit, cancel_pending,
                slippage_price, commission_rate,
                swap_long_daily, swap_short_daily, swap_3x_weekday,
                false, 0);
        },
        "Run conservative Bid/Ask M1 event-driven simulation on contiguous NumPy arrays.");

    m.def(
        "simulate_extended_core",
        &run_impl,
        "Run extended Bid/Ask M1 simulation supporting be_lock_only and stagnant_timeout_ns.");

    m.def("compiler_info", &compiler_info, "Return C++ compiler version and optimization flags.");
}
