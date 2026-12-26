#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "batch_engine.hpp"
#include "simulator_core.hpp"

namespace py = pybind11;
using namespace quant_sim;

using ArrI64 = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using ArrI32 = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;
using ArrI8 = py::array_t<int8_t, py::array::c_style | py::array::forcecast>;
using ArrF64 = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

template <typename Arr>
inline void check_len_fast(const Arr& arr, py::ssize_t expected, const char* name) {
    if (arr.ndim() != 1 || arr.shape(0) != expected) {
        throw std::invalid_argument(std::string("Array '") + name + "' must be 1D with matching length.");
    }
}

template <typename T>
py::array_t<T> vector_to_numpy_zerocopy(std::vector<T>&& vec) {
    if (vec.empty()) {
        return py::array_t<T>(0);
    }
    auto* heap_vec = new std::vector<T>(std::move(vec));
    py::capsule owner(heap_vec, [](void* p) noexcept {
        delete static_cast<std::vector<T>*>(p);
    });
    const py::ssize_t sz = static_cast<py::ssize_t>(heap_vec->size());
    return py::array_t<T>({sz}, {static_cast<py::ssize_t>(sizeof(T))}, heap_vec->data(), owner);
}

py::tuple pack_output(SimOutput&& out) {
    return py::make_tuple(
        vector_to_numpy_zerocopy(std::move(out.trades)),
        vector_to_numpy_zerocopy(std::move(out.unique_dates)),
        vector_to_numpy_zerocopy(std::move(out.daily_equity)),
        out.bar_max_dd);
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
    if (timestamps_ns.ndim() != 1) {
        throw std::invalid_argument("Array 'timestamps_ns' must be 1D.");
    }
    const py::ssize_t n = timestamps_ns.shape(0);
    check_len_fast(open_, n, "open_");
    check_len_fast(high, n, "high");
    check_len_fast(low, n, "low");
    check_len_fast(close, n, "close");
    check_len_fast(ask_open, n, "ask_open");
    check_len_fast(ask_high, n, "ask_high");
    check_len_fast(ask_low, n, "ask_low");
    check_len_fast(ask_close, n, "ask_close");
    check_len_fast(server_date_id, n, "server_date_id");
    check_len_fast(server_weekday, n, "server_weekday");
    check_len_fast(action_type, n, "action_type");
    check_len_fast(buy_stop_price, n, "buy_stop_price");
    check_len_fast(sell_stop_price, n, "sell_stop_price");
    check_len_fast(long_sl_price, n, "long_sl_price");
    check_len_fast(long_tp_price, n, "long_tp_price");
    check_len_fast(short_sl_price, n, "short_sl_price");
    check_len_fast(short_tp_price, n, "short_tp_price");
    check_len_fast(trail_activation_dist, n, "trail_activation_dist");
    check_len_fast(trail_offset_dist, n, "trail_offset_dist");
    check_len_fast(force_exit, n, "force_exit");
    check_len_fast(cancel_pending, n, "cancel_pending");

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
    return pack_output(std::move(out));
}

struct HeldTaskArrays {
    ArrI8 action_type;
    ArrF64 buy_stop_price;
    ArrF64 sell_stop_price;
    ArrF64 long_sl_price;
    ArrF64 long_tp_price;
    ArrF64 short_sl_price;
    ArrF64 short_tp_price;
    ArrF64 trail_activation_dist;
    ArrF64 trail_offset_dist;
    ArrI8 force_exit;
    ArrI8 cancel_pending;
};

py::list simulate_batch_impl(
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
    const py::sequence& tasks,
    int num_threads)
{
    if (timestamps_ns.ndim() != 1) {
        throw std::invalid_argument("Array 'timestamps_ns' must be 1D.");
    }
    const py::ssize_t n = timestamps_ns.shape(0);
    check_len_fast(open_, n, "open_");
    check_len_fast(high, n, "high");
    check_len_fast(low, n, "low");
    check_len_fast(close, n, "close");
    check_len_fast(ask_open, n, "ask_open");
    check_len_fast(ask_high, n, "ask_high");
    check_len_fast(ask_low, n, "ask_low");
    check_len_fast(ask_close, n, "ask_close");
    check_len_fast(server_date_id, n, "server_date_id");
    check_len_fast(server_weekday, n, "server_weekday");

    SharedMarketInputs shared;
    shared.n = static_cast<int64_t>(n);
    shared.timestamps_ns = timestamps_ns.data();
    shared.open_ = open_.data();
    shared.high = high.data();
    shared.low = low.data();
    shared.close = close.data();
    shared.ask_open = ask_open.data();
    shared.ask_high = ask_high.data();
    shared.ask_low = ask_low.data();
    shared.ask_close = ask_close.data();
    shared.server_date_id = server_date_id.data();
    shared.server_weekday = server_weekday.data();

    const size_t k = static_cast<size_t>(py::len(tasks));
    // Pin coerced NumPy buffers for the entire duration of the GIL-free parallel batch
    std::vector<HeldTaskArrays> held;
    std::vector<BatchTaskSpec> specs;
    held.reserve(k);
    specs.reserve(k);

    for (size_t i = 0; i < k; ++i) {
        py::sequence t = tasks[i].cast<py::sequence>();
        const size_t tlen = static_cast<size_t>(py::len(t));
        if (tlen != 16 && tlen != 18) {
            throw std::invalid_argument(
                "Each batch task tuple must have 16 items (standard) or 18 items (extended).");
        }

        HeldTaskArrays h;
        h.action_type = ArrI8::ensure(t[0]);
        h.buy_stop_price = ArrF64::ensure(t[1]);
        h.sell_stop_price = ArrF64::ensure(t[2]);
        h.long_sl_price = ArrF64::ensure(t[3]);
        h.long_tp_price = ArrF64::ensure(t[4]);
        h.short_sl_price = ArrF64::ensure(t[5]);
        h.short_tp_price = ArrF64::ensure(t[6]);
        h.trail_activation_dist = ArrF64::ensure(t[7]);
        h.trail_offset_dist = ArrF64::ensure(t[8]);
        h.force_exit = ArrI8::ensure(t[9]);
        h.cancel_pending = ArrI8::ensure(t[10]);

        check_len_fast(h.action_type, n, "task.action_type");
        check_len_fast(h.buy_stop_price, n, "task.buy_stop_price");
        check_len_fast(h.sell_stop_price, n, "task.sell_stop_price");
        check_len_fast(h.long_sl_price, n, "task.long_sl_price");
        check_len_fast(h.long_tp_price, n, "task.long_tp_price");
        check_len_fast(h.short_sl_price, n, "task.short_sl_price");
        check_len_fast(h.short_tp_price, n, "task.short_tp_price");
        check_len_fast(h.trail_activation_dist, n, "task.trail_activation_dist");
        check_len_fast(h.trail_offset_dist, n, "task.trail_offset_dist");
        check_len_fast(h.force_exit, n, "task.force_exit");
        check_len_fast(h.cancel_pending, n, "task.cancel_pending");

        BatchTaskSpec s;
        s.action_type = h.action_type.data();
        s.buy_stop_price = h.buy_stop_price.data();
        s.sell_stop_price = h.sell_stop_price.data();
        s.long_sl_price = h.long_sl_price.data();
        s.long_tp_price = h.long_tp_price.data();
        s.short_sl_price = h.short_sl_price.data();
        s.short_tp_price = h.short_tp_price.data();
        s.trail_activation_dist = h.trail_activation_dist.data();
        s.trail_offset_dist = h.trail_offset_dist.data();
        s.force_exit = h.force_exit.data();
        s.cancel_pending = h.cancel_pending.data();
        s.slippage_price = t[11].cast<double>();
        s.commission_rate = t[12].cast<double>();
        s.swap_long_daily = t[13].cast<double>();
        s.swap_short_daily = t[14].cast<double>();
        s.swap_3x_weekday = t[15].cast<int>();
        if (tlen == 18) {
            s.be_lock_only = t[16].cast<bool>();
            s.stagnant_timeout_ns = t[17].cast<int64_t>();
        }

        held.push_back(std::move(h));
        specs.push_back(s);
    }

    std::vector<AlignedSimSlot> slots;
    {
        py::gil_scoped_release release;
        slots = simulate_batch_core(shared, specs, num_threads);
    }

    py::list results;
    for (size_t i = 0; i < slots.size(); ++i) {
        results.append(pack_output(std::move(slots[i].output)));
    }
    return results;
}

py::tuple block_bootstrap_batch_impl(
    const ArrF64& returns,
    int64_t n_iterations,
    int64_t block_size,
    uint64_t seed,
    bool circular,
    int num_threads)
{
    if (returns.ndim() != 1) {
        throw std::invalid_argument("Array 'returns' must be 1D.");
    }
    if (block_size < 1) {
        throw std::invalid_argument("block_size must be >= 1.");
    }
    if (n_iterations < 0) {
        throw std::invalid_argument("n_iterations must be >= 0.");
    }

    py::array_t<double> dds_arr(static_cast<py::ssize_t>(n_iterations));
    py::array_t<double> rets_arr(static_cast<py::ssize_t>(n_iterations));

    const double* ret_ptr = returns.data();
    const int64_t n_in = static_cast<int64_t>(returns.shape(0));
    double* dd_ptr = (n_iterations > 0) ? dds_arr.mutable_data() : nullptr;
    double* eq_ptr = (n_iterations > 0) ? rets_arr.mutable_data() : nullptr;

    {
        py::gil_scoped_release release;
        block_bootstrap_batch_into(
            ret_ptr, n_in, n_iterations, block_size, seed, circular, num_threads, dd_ptr, eq_ptr);
    }

    return py::make_tuple(std::move(dds_arr), std::move(rets_arr));
}

int get_hardware_concurrency() noexcept {
    return static_cast<int>(std::thread::hardware_concurrency());
}

std::string compiler_info() {
#if defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_VER) + " (C++20 /O2 /fp:precise /W4)";
#elif defined(__clang__)
    return std::string("Clang ") + __clang_version__ + " (C++20 -O3 -fno-fast-math)";
#elif defined(__GNUC__)
    return std::string("GCC ") + __VERSION__ + " (C++20 -O3 -fno-fast-math)";
#else
    return "Unknown C++20 compiler";
#endif
}

}  // namespace

PYBIND11_MODULE(_cpp_simulator, m) {
    m.doc() = "C++20 zero-copy Bid/Ask M1 backtest simulation kernel & std::jthread batch engine (pybind11).";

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

    m.def(
        "simulate_batch",
        &simulate_batch_impl,
        py::arg("timestamps_ns"),
        py::arg("open_"),
        py::arg("high"),
        py::arg("low"),
        py::arg("close"),
        py::arg("ask_open"),
        py::arg("ask_high"),
        py::arg("ask_low"),
        py::arg("ask_close"),
        py::arg("server_date_id"),
        py::arg("server_weekday"),
        py::arg("tasks"),
        py::arg("num_threads") = 0,
        "Run K simulation tasks concurrently over shared read-only Bid/Ask M1 arrays using C++20 std::jthread.");

    m.def(
        "block_bootstrap_batch",
        &block_bootstrap_batch_impl,
        py::arg("returns"),
        py::arg("n_iterations") = 10000,
        py::arg("block_size") = 5,
        py::arg("seed") = 42,
        py::arg("circular") = true,
        py::arg("num_threads") = 0,
        "Run deterministic circular/moving block bootstrap Monte Carlo using C++20 std::jthread and SplitMix64.");

    m.def("hardware_concurrency", &get_hardware_concurrency, "Return std::thread::hardware_concurrency().");
    m.def("compiler_info", &compiler_info, "Return C++ compiler version and optimization flags.");
}
