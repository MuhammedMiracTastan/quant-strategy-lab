# C++20 Single-Core Hot-Path Optimization Notes (Stage 1)

## 1. Environment & Compiler Discipline
- **CPU:** AMD64 Family 25 Model 80 (16 logical cores; single-threaded measurements in Stage 1)
- **Compiler:** `MSVC 1950` (Visual Studio Community 18, `VC\Tools\MSVC\14.50.35717`)
- **Flags (Windows / MSVC):** `/O2 /Ob2 /Oi /Ot /fp:precise /W4 /external:anglebrackets /external:W0 /EHsc` (`/std:c++20` via `cxx_std=20`)
- **Flags (Linux / GCC-Clang):** `-O3 -fno-fast-math -Wall -Wextra -Wpedantic` (`-std=c++20` via `cxx_std=20`)
- **Strict IEEE-754 Policy:** No `/fp:fast` and no `-ffast-math`. Zero source warnings under `/W4` (only setuptools' default `/W3` override notice `D9025`).

> **Session Clock Baseline Note:** The prior committed `reports/engine_benchmark.md` (`MSVC 1944`) recorded `112.57 ms` (Numba Warm) vs `132.11 ms` (C++20 Warm, `0.85x`). Under the current session power/boost state, the exact same pre-change `MSVC 1944` `.pyd` measured `45.20 ms` vs `53.63 ms` (`0.84x` — identical ~15% gap). Rebuilding unchanged source with `MSVC 1950` moved the baseline to `44.61 ms` vs `47.31 ms` (`0.94x`). All optimization comparisons below are apples-to-apples within the same session.

---

## 2. Baseline Micro-Profiling Breakdown (`MSVC 1950`, before optimizations)

Measured inside `run_impl` and `simulate_bars` with `std::chrono::steady_clock` across all 4 real datasets:

| Dataset | Bars | Trades | In-Pos% | `req` (.request()) | `gil` | `prepass+alloc` | `loop` | `pack` | Total C++ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DAX_NoSL` | 3,360,036 | 237 | 14.0% | 0.011 ms | 0.001 ms | **1.62 ms** (~13.5%) | **10.26 ms** (~86.1%) | 0.020 ms | 11.97 ms |
| `Gold_H1` | 3,866,454 | 900 | 16.4% | 0.011 ms | 0.001 ms | **1.82 ms** (~12.4%) | **12.83 ms** (~87.3%) | 0.027 ms | 14.78 ms |
| `Gold_V3` | 3,866,454 | 733 | 11.0% | 0.011 ms | 0.001 ms | **1.84 ms** (~13.6%) | **11.58 ms** (~86.1%) | 0.024 ms | 13.50 ms |
| `USDJPY` | 4,065,925 | 2,771 | 40.7% | 0.011 ms | 0.001 ms | **1.91 ms** (~8.8%) | **19.75 ms** (~90.9%) | 0.048 ms | 21.84 ms |

**Key findings:**
1. **`pybind11` `.request()` + `pack_output` were negligible** (~0.01–0.05 ms, <0.4%).
2. **`server_date_id` pre-pass + `assign` allocation wasted 8.8–13.6%** of total runtime scanning 13–16 MB of `int32_t` twice.
3. **The M1 main loop dominated 86–91% of runtime**, scanning flat/pending/quiet active bars one by one while also reading `close[]`/`ask_close[]` and running 6 floating-point divisions per active bar for `cur_day_eq`, `mae`, `mfe`, `unr_adv`, and `unr_fav`.

---

## 3. Incremental Optimization Impact (11-repeat median, `bench_compare.py`)

| Stage | DAX (3.36M) | Gold H1 (3.87M) | Gold V3 (3.87M) | USDJPY (4.07M) | AGG_3 (11.29M) | Numba Warm (AGG_3) | C++ / Numba |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old `engine_benchmark.md` (`MSVC 1944`) | 31.96 ms | 43.91 ms | 37.17 ms | 62.99 ms | 132.11 ms | 112.57 ms | 0.85x |
| Same-session pre-change (`MSVC 1944`) | 13.08 ms | 16.78 ms | 15.86 ms | 24.68 ms | 53.63 ms | 45.20 ms | 0.84x |
| Baseline (`MSVC 1950`, profiled) | 11.97 ms | 14.78 ms | 13.50 ms | 21.84 ms | 47.31 ms | 44.61 ms | 0.94x |
| **Opt 1:** Zero-copy capsule + fast header check + no pre-pass + `QUANT_RESTRICT` + `/W4` | 11.29 ms | 14.16 ms | 13.27 ms | 22.51 ms | 47.07 ms | 45.74 ms | 0.97x |
| **Opt 2:** 16-bar SWAR flat-bar fast-path + pending-stop fast-path | 4.69 ms | 6.93 ms | 4.77 ms | 16.08 ms | 25.55 ms | 45.06 ms | **1.76x** |
| **Opt 3:** Lazy day-end equity + active quiet-bar fast-scan + MTM threshold bounds | **1.39 ms** | **1.98 ms** | **1.66 ms** | **5.78 ms** | **8.83 ms** | 44.61 ms | **5.05x** |

### Details of Each Optimization
- **Opt 1 (`cpp/simulator_bindings.cpp`, `cpp/simulator_core.hpp`, `setup.py`):**
  - Replaced 22 `arr.request()` calls with zero-allocation `arr.ndim()` / `arr.shape(0)` checks.
  - Stored `PackedTradeRecord` directly in `SimOutput::trades` and transferred ownership of `trades`, `unique_dates`, and `daily_equity` zero-copy to NumPy via `py::capsule`.
  - Eliminated the full `server_date_id` pre-pass using `reserve()` + `push_back()` on date transitions.
  - Added portable `QUANT_RESTRICT` (`__restrict` / `__restrict__`) and strict `/W4` / `-Wall -Wextra -Wpedantic` flags.
- **Opt 2 (`cpp/simulator_core.hpp`):**
  - **Flat-bar SWAR fast-path (`pos_dir == 0 && !has_pending`, `[[likely]]`):** Skips 16 flat bars at a time using endian-safe `std::memcpy` into `uint64_t` (zero strict-aliasing or alignment UB), checking `action_type == 0` and `server_date_id == cur_date`.
  - **Pending-stop fast-path (`pos_dir == 0 && has_pending`):** Skips bars where date is unchanged, no cancel/action is present, and `ask_high < eff_buy_stop && bid_low > eff_sell_stop`.
  - Cut `AGG_3` from `47.07 ms` → `25.55 ms` (`1.76x` faster than Numba).
- **Opt 3 (`cpp/simulator_core.hpp`):**
  - **Lazy day-end equity:** Removed per-bar `close[]`/`ask_close[]` reads and `unrealized_net_return` divisions from the M1 loop; evaluated strictly once per calendar-date transition (before applying midnight swap).
  - **Hoisted loop-invariant & per-trade state:** `has_swap`, `has_stagnant`, `two_slip`, sentinel `eff_sl`/`eff_tp` (`±inf`), `has_trail`, `trail_eff_off`, `pos_min_px`/`pos_max_px`.
  - **Conservative padded MTM thresholds (`fav_thresh_px` / `adv_thresh_px`):** Derived algebraically from `peak_eq`, `realized_eq`, `bar_max_dd`, and total cost with safety padding `1e-9 * |raw_entry| + 1e-12`, recomputed on entry, swap, new `peak_eq` (before same-bar DD check), and new `bar_max_dd`.
  - **Active-position quiet-bar fast-scan:** Skips bars strictly inside `[quiet_lo, quiet_hi]` where SL, TP, MAE, MFE, peak equity, and max DD cannot change.
  - **Exactness:** Whenever a bar breaks out of the fast-scan, the original exact floating-point expressions execute unchanged.

---

## 4. Official `benchmarks/bench_engines.py` Result (`AGG_3 = 11,292,415` bars)

| Engine | Time (ms) | Throughput (M bars/s) | vs Pure Python | vs Numba Warm |
| --- | ---: | ---: | ---: | ---: |
| Pure Python (200k extrap.) | 12,373.31 | 0.91 | 1.00x | — |
| Numba JIT (Cold) | 2,847.28 | 3.97 | 4.35x | 0.02x |
| Numba JIT (Warm) | 46.47 | 243.00 | 266.26x | 1.00x |
| **C++20 pybind11 (Warm)** | **8.58** | **1,316.39** | **1,442.40x** | **5.42x** |

- **Per-dataset C++20 Warm:** `DAX` `1.33 ms` (`2,534.35 M/s`, **8.93x** vs Numba), `Gold H1` `2.11 ms` (`1,830.01 M/s`, **6.96x**), `Gold V3` `1.67 ms` (`2,312.06 M/s`, **7.75x**), `USDJPY` `5.58 ms` (`728.63 M/s`, **3.88x**).
- **Cold Start (`DEUIDXEUR` 3.36M bars, fresh subprocess):** Numba `2,812.6 ms` vs C++20 `2.4 ms` (**`1,193.3x` faster**).

---

## 5. Verification
- `HAS_CPP_BACKEND = True`, `compiler_info = MSVC 1950 (C++20 /O2 /fp:precise /W4)`
- `pytest -v`: **`35 passed in 15.78s`**, `0` warnings, including `atol=1e-12` numerical parity across synthetic order types, extended research modes (`be_lock_only`, `stagnant_timeout_ns`), and all `11,292,415` real M1 bars (`DEUIDXEUR`, `XAUUSD` H1 & V3, `USDJPY`).
