// Standalone native C++20 verification suite for ASan, UBSan, TSan, and MSVC /W4 /WX.
// Covers SWAR 16-bar tail boundaries, quiet-bar/MTM fast-scan invariants, exact Bid/Ask
// fills, multi-threaded simulate_batch_core, and deterministic block_bootstrap_batch_into.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "../batch_engine.hpp"
#include "../simulator_core.hpp"

using namespace quant_sim;

#define REQUIRE(cond)                                                                         \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);            \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (false)

namespace {

bool approx_eq(double a, double b, double atol = 1e-12) noexcept {
    return std::fabs(a - b) <= atol;
}

struct SyntheticSeries {
    int64_t n = 0;
    std::vector<int64_t> ts;
    std::vector<double> bo, bh, bl, bc;
    std::vector<double> ao, ah, al, ac;
    std::vector<int32_t> date_id;
    std::vector<int8_t> weekday;

    explicit SyntheticSeries(int64_t len, double base_px = 100.0, double spread = 0.20)
        : n(len),
          ts(static_cast<size_t>(len)),
          bo(static_cast<size_t>(len)),
          bh(static_cast<size_t>(len)),
          bl(static_cast<size_t>(len)),
          bc(static_cast<size_t>(len)),
          ao(static_cast<size_t>(len)),
          ah(static_cast<size_t>(len)),
          al(static_cast<size_t>(len)),
          ac(static_cast<size_t>(len)),
          date_id(static_cast<size_t>(len)),
          weekday(static_cast<size_t>(len))
    {
        constexpr int64_t kHourNs = 3'600'000'000'000LL;
        double px = base_px;
        for (int64_t i = 0; i < len; ++i) {
            const size_t idx = static_cast<size_t>(i);
            ts[idx] = 1'736'236'800'000'000'000LL + i * kHourNs;  // starts Tue 2025-01-07
            const double delta = 0.15 * std::sin(static_cast<double>(i) * 0.7) + 0.05 * ((i % 3) - 1);
            const double o = px;
            const double c = px + delta;
            const double h = std::max(o, c) + 0.35;
            const double l = std::min(o, c) - 0.35;
            bo[idx] = o;
            bh[idx] = h;
            bl[idx] = l;
            bc[idx] = c;
            ao[idx] = o + spread;
            ah[idx] = h + spread;
            al[idx] = l + spread;
            ac[idx] = c + spread;
            const int day_off = static_cast<int>(i / 16);  // crosses day boundaries exactly at 16-bar SWAR edge
            date_id[idx] = 20250107 + day_off;
            weekday[idx] = static_cast<int8_t>((1 + day_off) % 7);  // Wed = 2 -> 3x swap
            px = c;
        }
    }

    SharedMarketInputs shared() const noexcept {
        SharedMarketInputs s;
        s.n = n;
        s.timestamps_ns = ts.data();
        s.open_ = bo.data();
        s.high = bh.data();
        s.low = bl.data();
        s.close = bc.data();
        s.ask_open = ao.data();
        s.ask_high = ah.data();
        s.ask_low = al.data();
        s.ask_close = ac.data();
        s.server_date_id = date_id.data();
        s.server_weekday = weekday.data();
        return s;
    }
};

struct SignalBuffers {
    std::vector<int8_t> act, fx, cp;
    std::vector<double> bs, ss, lsl, ltp, ssl, stp, tact, toff;

    explicit SignalBuffers(int64_t len)
        : act(static_cast<size_t>(len), ACTION_NONE),
          fx(static_cast<size_t>(len), 0),
          cp(static_cast<size_t>(len), 0),
          bs(static_cast<size_t>(len), std::numeric_limits<double>::quiet_NaN()),
          ss(static_cast<size_t>(len), std::numeric_limits<double>::quiet_NaN()),
          lsl(static_cast<size_t>(len), std::numeric_limits<double>::quiet_NaN()),
          ltp(static_cast<size_t>(len), std::numeric_limits<double>::quiet_NaN()),
          ssl(static_cast<size_t>(len), std::numeric_limits<double>::quiet_NaN()),
          stp(static_cast<size_t>(len), std::numeric_limits<double>::quiet_NaN()),
          tact(static_cast<size_t>(len), std::numeric_limits<double>::quiet_NaN()),
          toff(static_cast<size_t>(len), std::numeric_limits<double>::quiet_NaN())
    {}

    BatchTaskSpec spec(double slip, double comm, double sw_l, double sw_s, int sw_3x,
                       bool be_only = false, int64_t stag_ns = 0) const noexcept {
        BatchTaskSpec t;
        t.action_type = act.data();
        t.buy_stop_price = bs.data();
        t.sell_stop_price = ss.data();
        t.long_sl_price = lsl.data();
        t.long_tp_price = ltp.data();
        t.short_sl_price = ssl.data();
        t.short_tp_price = stp.data();
        t.trail_activation_dist = tact.data();
        t.trail_offset_dist = toff.data();
        t.force_exit = fx.data();
        t.cancel_pending = cp.data();
        t.slippage_price = slip;
        t.commission_rate = comm;
        t.swap_long_daily = sw_l;
        t.swap_short_daily = sw_s;
        t.swap_3x_weekday = sw_3x;
        t.be_lock_only = be_only;
        t.stagnant_timeout_ns = stag_ns;
        return t;
    }

    SimInputs to_sim_inputs(const SharedMarketInputs& sh, double slip, double comm,
                            double sw_l, double sw_s, int sw_3x,
                            bool be_only = false, int64_t stag_ns = 0) const noexcept {
        SimInputs in;
        in.n = sh.n;
        in.timestamps_ns = sh.timestamps_ns;
        in.open_ = sh.open_;
        in.high = sh.high;
        in.low = sh.low;
        in.close = sh.close;
        in.ask_open = sh.ask_open;
        in.ask_high = sh.ask_high;
        in.ask_low = sh.ask_low;
        in.ask_close = sh.ask_close;
        in.server_date_id = sh.server_date_id;
        in.server_weekday = sh.server_weekday;
        in.action_type = act.data();
        in.buy_stop_price = bs.data();
        in.sell_stop_price = ss.data();
        in.long_sl_price = lsl.data();
        in.long_tp_price = ltp.data();
        in.short_sl_price = ssl.data();
        in.short_tp_price = stp.data();
        in.trail_activation_dist = tact.data();
        in.trail_offset_dist = toff.data();
        in.force_exit = fx.data();
        in.cancel_pending = cp.data();
        in.slippage_price = slip;
        in.commission_rate = comm;
        in.swap_long_daily = sw_l;
        in.swap_short_daily = sw_s;
        in.swap_3x_weekday = sw_3x;
        in.be_lock_only = be_only;
        in.stagnant_timeout_ns = stag_ns;
        return in;
    }
};

void assert_sim_exact(const SimOutput& a, const SimOutput& b) {
    REQUIRE(a.trades.size() == b.trades.size());
    for (size_t i = 0; i < a.trades.size(); ++i) {
        const auto& x = a.trades[i];
        const auto& y = b.trades[i];
        REQUIRE(x.entry_idx == y.entry_idx);
        REQUIRE(x.exit_idx == y.exit_idx);
        REQUIRE(x.entry_time_ns == y.entry_time_ns);
        REQUIRE(x.exit_time_ns == y.exit_time_ns);
        REQUIRE(x.direction == y.direction);
        REQUIRE(x.exit_reason == y.exit_reason);
        REQUIRE(x.bars_held == y.bars_held);
        REQUIRE(approx_eq(x.raw_entry_price, y.raw_entry_price, 0.0));
        REQUIRE(approx_eq(x.raw_exit_price, y.raw_exit_price, 0.0));
        REQUIRE(approx_eq(x.entry_price, y.entry_price, 0.0));
        REQUIRE(approx_eq(x.exit_price, y.exit_price, 0.0));
        REQUIRE(approx_eq(x.commission_cost, y.commission_cost, 0.0));
        REQUIRE(approx_eq(x.swap_cost, y.swap_cost, 0.0));
        REQUIRE(approx_eq(x.gross_return, y.gross_return, 0.0));
        REQUIRE(approx_eq(x.net_return, y.net_return, 0.0));
        REQUIRE(approx_eq(x.mae, y.mae, 0.0));
        REQUIRE(approx_eq(x.mfe, y.mfe, 0.0));
    }
    REQUIRE(a.unique_dates == b.unique_dates);
    REQUIRE(a.daily_equity.size() == b.daily_equity.size());
    for (size_t i = 0; i < a.daily_equity.size(); ++i) {
        REQUIRE(approx_eq(a.daily_equity[i], b.daily_equity[i], 0.0));
    }
    REQUIRE(approx_eq(a.bar_max_dd, b.bar_max_dd, 0.0));
}

void test_swar_boundaries() {
    const int64_t lengths[] = {0, 1, 15, 16, 17, 31, 32, 33, 64, 65};
    for (int64_t len : lengths) {
        SyntheticSeries ser(len, 100.0, 0.10);
        SignalBuffers sig(len);
        const SimOutput flat_out = simulate_bars(sig.to_sim_inputs(ser.shared(), 0.02, 0.0001, -0.0002, -0.0001, 2));
        if (len == 0) {
            REQUIRE(flat_out.trades.empty());
            REQUIRE(flat_out.unique_dates.empty());
            REQUIRE(flat_out.daily_equity.empty());
            REQUIRE(flat_out.bar_max_dd == 0.0);
        } else {
            REQUIRE(flat_out.trades.empty());
            const size_t expected_days = static_cast<size_t>((len - 1) / 16 + 1);
            REQUIRE(flat_out.unique_dates.size() == expected_days);
            REQUIRE(flat_out.daily_equity.size() == expected_days);
            REQUIRE(flat_out.daily_equity.back() == 1.0);
            // Trigger entry at last bar and verify clean EOD close
            const size_t last = static_cast<size_t>(len - 1);
            sig.act[last] = ACTION_MARKET_LONG;
            sig.lsl[last] = ser.ao[last] - 5.0;
            const SimOutput eod_out = simulate_bars(sig.to_sim_inputs(ser.shared(), 0.02, 0.0001, -0.0002, -0.0001, 2));
            REQUIRE(eod_out.trades.size() == 1);
            REQUIRE(eod_out.trades[0].exit_reason == EXIT_EOD);
            REQUIRE(eod_out.trades[0].exit_idx == len - 1);
        }
    }
}

void test_bid_ask_and_conservative_rules() {
    // 1. Short gap-up SL: ask_open >= sl while bid_open < sl -> fills at ask_open
    SyntheticSeries ser(4, 100.0, 0.50);
    // Keep entry bar 0 strictly below ssl (100.1) so position carries into gap-up bar 1
    ser.bo[0] = 99.5;
    ser.bh[0] = 99.55;
    ser.bl[0] = 99.4;
    ser.bc[0] = 99.5;
    ser.ao[0] = 99.8;
    ser.ah[0] = 99.85;
    ser.al[0] = 99.7;
    ser.ac[0] = 99.8;
    ser.bo[1] = 99.8;
    ser.bh[1] = 100.0;
    ser.bl[1] = 99.5;
    ser.bc[1] = 99.7;
    ser.ao[1] = 100.3;
    ser.ah[1] = 100.5;
    ser.al[1] = 100.0;
    ser.ac[1] = 100.2;

    SignalBuffers sig(4);
    sig.act[0] = ACTION_MARKET_SHORT;
    sig.ssl[0] = 100.1;  // between bid_open (99.8) and ask_open (100.3)
    sig.stp[0] = 98.0;
    const SimOutput out_gap = simulate_bars(sig.to_sim_inputs(ser.shared(), 0.0, 0.0, 0.0, 0.0, 2));
    REQUIRE(out_gap.trades.size() == 1);
    REQUIRE(out_gap.trades[0].exit_reason == EXIT_SL);
    REQUIRE(approx_eq(out_gap.trades[0].raw_exit_price, 100.3, 1e-12));

    // 2. Same-bar SL before TP (Long)
    SyntheticSeries ser2(5, 100.0, 0.10);
    ser2.bo[2] = 100.0;
    ser2.bh[2] = 103.0;
    ser2.bl[2] = 97.0;
    ser2.bc[2] = 102.0;
    ser2.ao[2] = 100.1;
    ser2.ah[2] = 103.1;
    ser2.al[2] = 97.1;
    ser2.ac[2] = 102.1;

    SignalBuffers sig2(5);
    sig2.act[1] = ACTION_MARKET_LONG;
    sig2.lsl[1] = 99.0;
    sig2.ltp[1] = 101.0;
    const SimOutput out_sl = simulate_bars(sig2.to_sim_inputs(ser2.shared(), 0.0, 0.0, 0.0, 0.0, 2));
    REQUIRE(out_sl.trades.size() == 1);
    REQUIRE(out_sl.trades[0].exit_reason == EXIT_SL);
    REQUIRE(approx_eq(out_sl.trades[0].raw_exit_price, 99.0, 1e-12));

    // 3. Buy stop triggers on Ask high (not Bid high)
    SyntheticSeries ser3(4, 100.0, 0.50);
    // Keep bar 0 strictly below buy_stop (100.4) so it activates on bar 1
    ser3.bo[0] = 99.4;
    ser3.bh[0] = 99.5;
    ser3.bl[0] = 99.3;
    ser3.bc[0] = 99.4;
    ser3.ao[0] = 99.9;
    ser3.ah[0] = 100.0;
    ser3.al[0] = 99.8;
    ser3.ac[0] = 99.9;
    ser3.bo[1] = 100.0;
    ser3.bh[1] = 100.2;
    ser3.bl[1] = 99.9;
    ser3.bc[1] = 100.1;
    ser3.ao[1] = 100.5;
    ser3.ah[1] = 100.7;
    ser3.al[1] = 100.4;
    ser3.ac[1] = 100.6;
    SignalBuffers sig3(4);
    sig3.act[0] = ACTION_BUY_STOP;
    sig3.bs[0] = 100.4;  // above bid_high (100.2), below ask_open (100.5)
    sig3.lsl[0] = 99.0;
    const SimOutput out_bs = simulate_bars(sig3.to_sim_inputs(ser3.shared(), 0.0, 0.0, 0.0, 0.0, 2));
    REQUIRE(out_bs.trades.size() == 1);
    REQUIRE(out_bs.trades[0].entry_idx == 1);
    REQUIRE(approx_eq(out_bs.trades[0].raw_entry_price, 100.5, 1e-12));

    // 4. Multi-day open position triggers Wed 3x swap & lazy day-end equity
    SyntheticSeries ser4(48, 100.0, 0.10);
    SignalBuffers sig4(48);
    sig4.act[0] = ACTION_MARKET_LONG;
    sig4.lsl[0] = 80.0;
    sig4.ltp[0] = 140.0;
    const SimOutput out_sw = simulate_bars(sig4.to_sim_inputs(ser4.shared(), 0.0, 0.0, -0.001, 0.0, 2));
    REQUIRE(out_sw.trades.size() == 1);
    REQUIRE(out_sw.unique_dates.size() == 3);  // Tue, Wed (3x), Thu
    REQUIRE(out_sw.daily_equity.size() == 3);
    REQUIRE(out_sw.trades[0].swap_cost > 0.0);  // negative rate -> positive cost
    // Tue->Wed (1x) + Wed->Thu (3x) = 4x daily rate
    REQUIRE(approx_eq(out_sw.trades[0].swap_cost, 4.0 * 0.001 * out_sw.trades[0].raw_entry_price, 1e-12));
}

void test_multithreaded_simulate_batch() {
    constexpr int64_t kBars = 256;
    constexpr size_t kTasks = 24;
    SyntheticSeries ser(kBars, 100.0, 0.12);
    const SharedMarketInputs sh = ser.shared();

    std::vector<SignalBuffers> bufs;
    std::vector<BatchTaskSpec> specs;
    bufs.reserve(kTasks);
    specs.reserve(kTasks);

    for (size_t k = 0; k < kTasks; ++k) {
        bufs.emplace_back(kBars);
        auto& b = bufs.back();
        const size_t e = (k * 7 + 3) % (kBars - 30);
        if (k % 3 == 0) {
            b.act[e] = ACTION_MARKET_LONG;
            b.lsl[e] = ser.ao[e] - 1.5;
            b.ltp[e] = ser.ao[e] + 2.5;
            b.tact[e] = 0.5;
            b.toff[e] = 0.3;
        } else if (k % 3 == 1) {
            b.act[e] = ACTION_MARKET_SHORT;
            b.ssl[e] = ser.bo[e] + 1.5;
            b.stp[e] = ser.bo[e] - 2.5;
            b.tact[e] = 0.5;
            b.toff[e] = 0.3;
        } else {
            b.act[e] = ACTION_OCO_STOP;
            b.bs[e] = ser.ah[e] + 0.3;
            b.ss[e] = ser.bl[e] - 0.3;
            b.lsl[e] = ser.bl[e] - 1.0;
            b.ssl[e] = ser.ah[e] + 1.0;
            b.cp[e + 12] = 1;
        }
        b.fx[std::min<size_t>(e + 25, kBars - 1)] = 1;
        const bool be_only = (k % 4 == 0);
        const int64_t stag_ns = (k % 5 == 0) ? (8LL * 3'600'000'000'000LL) : 0LL;
        specs.push_back(b.spec(0.02, 0.0001, -0.0002, -0.0001, 2, be_only, stag_ns));
    }

    const auto s1 = simulate_batch_core(sh, specs, 1);
    const auto s4 = simulate_batch_core(sh, specs, 4);
    const auto s8 = simulate_batch_core(sh, specs, 8);
    REQUIRE(s1.size() == kTasks);
    REQUIRE(s4.size() == kTasks);
    REQUIRE(s8.size() == kTasks);
    for (size_t k = 0; k < kTasks; ++k) {
        assert_sim_exact(s1[k].output, s4[k].output);
        assert_sim_exact(s1[k].output, s8[k].output);
    }
}

void test_multithreaded_block_bootstrap() {
    constexpr int64_t kRet = 200;
    constexpr int64_t kIter = 2000;
    std::vector<double> rets(static_cast<size_t>(kRet));
    for (int64_t i = 0; i < kRet; ++i) {
        rets[static_cast<size_t>(i)] = 0.0005 + 0.015 * std::sin(static_cast<double>(i) * 0.43);
    }

    for (bool circular : {true, false}) {
        for (int64_t blk : {int64_t{1}, int64_t{5}, int64_t{250}}) {
            std::vector<double> dd1(kIter), r1(kIter), dd4(kIter), r4(kIter), dd8(kIter), r8(kIter);
            block_bootstrap_batch_into(rets.data(), kRet, kIter, blk, 42ULL, circular, 1, dd1.data(), r1.data());
            block_bootstrap_batch_into(rets.data(), kRet, kIter, blk, 42ULL, circular, 4, dd4.data(), r4.data());
            block_bootstrap_batch_into(rets.data(), kRet, kIter, blk, 42ULL, circular, 8, dd8.data(), r8.data());
            for (int64_t i = 0; i < kIter; ++i) {
                const size_t idx = static_cast<size_t>(i);
                REQUIRE(dd1[idx] == dd4[idx] && dd1[idx] == dd8[idx]);
                REQUIRE(r1[idx] == r4[idx] && r1[idx] == r8[idx]);
                REQUIRE(dd1[idx] >= 0.0 && dd1[idx] <= 1.0);
                REQUIRE(std::isfinite(r1[idx]));
            }
        }
    }

    // Empty / zero-iteration boundary checks
    std::vector<double> empty_dd(16, -1.0), empty_r(16, -1.0);
    block_bootstrap_batch_into(nullptr, 0, 16, 5, 1ULL, true, 4, empty_dd.data(), empty_r.data());
    for (size_t i = 0; i < 16; ++i) {
        REQUIRE(empty_dd[i] == 0.0 && empty_r[i] == 0.0);
    }
    block_bootstrap_batch_into(rets.data(), kRet, 0, 5, 1ULL, true, 4, nullptr, nullptr);
}

}  // namespace

int main() {
    test_swar_boundaries();
    test_bid_ask_and_conservative_rules();
    test_multithreaded_simulate_batch();
    test_multithreaded_block_bootstrap();
    std::printf("ALL NATIVE C++20 SANITIZER TESTS PASSED.\n");
    return 0;
}
