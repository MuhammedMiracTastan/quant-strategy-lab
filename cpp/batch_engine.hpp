#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

#include "simulator_core.hpp"

namespace quant_sim {

inline size_t resolve_num_threads(int num_threads, size_t n_tasks) noexcept {
    if (n_tasks <= 1) {
        return 1;
    }
    size_t t = 1;
    if (num_threads <= 0) {
        const unsigned int hw = std::thread::hardware_concurrency();
        t = (hw > 0) ? static_cast<size_t>(hw) : 1;
    } else {
        t = static_cast<size_t>(num_threads);
    }
    return std::min<size_t>(std::max<size_t>(t, 1), std::min<size_t>(n_tasks, 256));
}

struct SharedMarketInputs {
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
};

struct BatchTaskSpec {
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

// Cache-line-isolated output slot preventing false sharing across std::jthread workers.
#if defined(_MSC_VER)
#  pragma warning(push)
#  pragma warning(disable : 4324)
#endif
struct alignas(64) AlignedSimSlot {
    SimOutput output;
};
#if defined(_MSC_VER)
#  pragma warning(pop)
#endif

inline std::vector<AlignedSimSlot> simulate_batch_core(
    const SharedMarketInputs& shared,
    const std::vector<BatchTaskSpec>& tasks,
    int num_threads = 0)
{
    const size_t k = tasks.size();
    std::vector<AlignedSimSlot> slots(k);
    if (k == 0) {
        return slots;
    }

    auto run_one = [&](size_t idx) {
        const BatchTaskSpec& t = tasks[idx];
        SimInputs in;
        in.n = shared.n;
        in.timestamps_ns = shared.timestamps_ns;
        in.open_ = shared.open_;
        in.high = shared.high;
        in.low = shared.low;
        in.close = shared.close;
        in.ask_open = shared.ask_open;
        in.ask_high = shared.ask_high;
        in.ask_low = shared.ask_low;
        in.ask_close = shared.ask_close;
        in.server_date_id = shared.server_date_id;
        in.server_weekday = shared.server_weekday;
        in.action_type = t.action_type;
        in.buy_stop_price = t.buy_stop_price;
        in.sell_stop_price = t.sell_stop_price;
        in.long_sl_price = t.long_sl_price;
        in.long_tp_price = t.long_tp_price;
        in.short_sl_price = t.short_sl_price;
        in.short_tp_price = t.short_tp_price;
        in.trail_activation_dist = t.trail_activation_dist;
        in.trail_offset_dist = t.trail_offset_dist;
        in.force_exit = t.force_exit;
        in.cancel_pending = t.cancel_pending;
        in.slippage_price = t.slippage_price;
        in.commission_rate = t.commission_rate;
        in.swap_long_daily = t.swap_long_daily;
        in.swap_short_daily = t.swap_short_daily;
        in.swap_3x_weekday = t.swap_3x_weekday;
        in.be_lock_only = t.be_lock_only;
        in.stagnant_timeout_ns = t.stagnant_timeout_ns;
        slots[idx].output = simulate_bars(in);
    };

    const size_t n_threads = resolve_num_threads(num_threads, k);
    if (n_threads <= 1) {
        for (size_t i = 0; i < k; ++i) {
            run_one(i);
        }
        return slots;
    }

    // Lock-free dynamic work stealing with cache-line-aligned per-slot writes
    std::atomic<size_t> next_idx{0};
    std::vector<std::jthread> workers;
    workers.reserve(n_threads);
    for (size_t w = 0; w < n_threads; ++w) {
        workers.emplace_back([&]() {
            for (;;) {
                const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= k) {
                    break;
                }
                run_one(idx);
            }
        });
    }
    // std::jthread joins automatically on destruction before slots is returned
    return slots;
}

// Deterministic SplitMix64 PRNG (100% portable, no __uint128_t required)
inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Unbiased Lemire-free modulo rejection sampling for [0, bound)
inline int64_t bounded_rand(uint64_t& state, uint64_t bound) noexcept {
    if (bound <= 1ULL) {
        return 0;
    }
    const uint64_t threshold = (~bound + 1ULL) % bound;
    for (;;) {
        const uint64_t r = splitmix64_next(state);
        if (r >= threshold) {
            return static_cast<int64_t>(r % bound);
        }
    }
}

inline void block_bootstrap_batch_into(
    const double* QUANT_RESTRICT returns,
    int64_t n_in,
    int64_t n_iterations,
    int64_t block_size,
    uint64_t seed,
    bool circular,
    int num_threads,
    double* QUANT_RESTRICT out_dds,
    double* QUANT_RESTRICT out_rets)
{
    if (block_size < 1) {
        throw std::invalid_argument("block_size must be >= 1.");
    }
    if (n_iterations < 0) {
        throw std::invalid_argument("n_iterations must be >= 0.");
    }
    if (n_iterations == 0) {
        return;
    }

    std::vector<double> gross;
    if (n_in > 0 && returns != nullptr) {
        gross.reserve(static_cast<size_t>(n_in));
        for (int64_t i = 0; i < n_in; ++i) {
            const double r = returns[i];
            if (std::isfinite(r)) {
                gross.push_back(std::max(1.0 + r, 1e-12));
            }
        }
    }

    if (gross.empty()) {
        std::fill_n(out_dds, static_cast<size_t>(n_iterations), 0.0);
        std::fill_n(out_rets, static_cast<size_t>(n_iterations), 0.0);
        return;
    }

    const int64_t n_tr = static_cast<int64_t>(gross.size());
    const int64_t b = std::min<int64_t>(block_size, n_tr);

    // For circular block bootstrap, append wrapped tail so every block read is contiguous (no % in inner loop)
    std::vector<double> gross_ring;
    const double* QUANT_RESTRICT src_data = nullptr;
    uint64_t max_start_bound = 0;
    if (circular) {
        gross_ring.resize(static_cast<size_t>(n_tr + b));
        for (int64_t j = 0; j < n_tr + b; ++j) {
            gross_ring[static_cast<size_t>(j)] = gross[static_cast<size_t>(j < n_tr ? j : j - n_tr)];
        }
        src_data = gross_ring.data();
        max_start_bound = static_cast<uint64_t>(n_tr);
    } else {
        src_data = gross.data();
        max_start_bound = static_cast<uint64_t>(std::max<int64_t>(1, n_tr - b + 1));
    }

    auto run_range = [&](int64_t it_begin, int64_t it_end) noexcept {
        for (int64_t it = it_begin; it < it_end; ++it) {
            // Per-iteration deterministic seed guarantees identical outputs across any thread count
            uint64_t rng = seed ^ (static_cast<uint64_t>(it) * 0x9e3779b97f4a7c15ULL + 0x243f6a8885a308d3ULL);
            (void)splitmix64_next(rng);

            double eq = 1.0;
            double peak = 1.0;
            double max_dd = 0.0;
            int64_t pos = 0;
            while (pos < n_tr) {
                const int64_t start = bounded_rand(rng, max_start_bound);
                const int64_t rem = n_tr - pos;
                const int64_t take = (rem < b) ? rem : b;
                const double* QUANT_RESTRICT blk = src_data + start;
                for (int64_t k = 0; k < take; ++k) {
                    eq *= blk[k];
                    if (eq > peak) {
                        peak = eq;
                    } else {
                        const double dd = (peak - eq) / peak;
                        if (dd > max_dd) {
                            max_dd = dd;
                        }
                    }
                }
                pos += take;
            }
            out_dds[it] = max_dd;
            out_rets[it] = eq - 1.0;
        }
    };

    const size_t n_threads = resolve_num_threads(num_threads, static_cast<size_t>(n_iterations));
    if (n_threads <= 1) {
        run_range(0, n_iterations);
        return;
    }

    // Align chunk boundaries to multiples of 8 doubles (64 bytes) to eliminate false sharing
    constexpr int64_t kCacheDoubles = 8;
    const int64_t raw_chunk = (n_iterations + static_cast<int64_t>(n_threads) - 1) / static_cast<int64_t>(n_threads);
    const int64_t chunk = ((raw_chunk + kCacheDoubles - 1) / kCacheDoubles) * kCacheDoubles;

    std::vector<std::jthread> workers;
    workers.reserve(n_threads);
    for (size_t w = 0; w < n_threads; ++w) {
        const int64_t begin = static_cast<int64_t>(w) * chunk;
        if (begin >= n_iterations) {
            break;
        }
        const int64_t end = std::min<int64_t>(begin + chunk, n_iterations);
        workers.emplace_back([&, begin, end]() noexcept {
            run_range(begin, end);
        });
    }
}

}  // namespace quant_sim
