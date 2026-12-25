# Quant Strategy Lab — Forensic M1 Audit & Hybrid C++20 / Numba Backtest Engine

A systematic M1 backtesting and forensic research laboratory testing three popular retail/social-media market anomalies across **11,292,415 real 1-minute bars (2016–2026)** from Dukascopy under strict zero-look-ahead, DST-aware broker time, and realistic execution-cost rules — powered by a **drop-in C++20 (`pybind11`) / Numba / Python** simulation engine verified to `atol=1e-12` bit-for-bit parity.

---

## Project Thesis & Integrity Rules

Most published retail backtests fail live trading due to hidden look-ahead bias, optimistic intra-bar TP-before-SL fills, missing overnight swaps, or cost-free assumptions. Every experiment in this repository enforces:

- **Zero Look-Ahead Bias:** All HTF indicators (daily SMA, daily ATR(14), 175-hour channel, H1 ATR(24) regime filter, rolling risk-parity weights) strictly use completed prior bars (`shift(1)`), verified by automated future-perturbation invariance tests.
- **Conservative Intra-Bar Execution:** Whenever SL and TP are both touched within the same M1 candle, **SL always triggers first**. Pending stop fills are gap-aware with immediate OCO cancellation.
- **Timezone Hygiene:** Raw M1 Parquet datasets are stored in UTC nanoseconds (`int64`); session clocks convert dynamically via `Europe/Athens` (EET/EEST, DST-aware).
- **Realistic Friction Model:** Instrument-specific spread, one-way entry/exit slippage, round-trip commission, and overnight swap with **3× Wednesday rollover**, stressed across `0.0x`, `1.0x`, `1.5x`, `2.0x`, and elevated breakout slippage scenarios.

---

## Claims vs. Reality (2016–2026, `1.0x` Retail Costs)

| Strategy | Instrument (Bars) | Full-Sample Result (`1.0x` Cost) | Out-of-Sample (`2022–2026`) | Verdict |
| --- | --- | --- | --- | --- |
| **Turnaround Tuesday** (`DAX_NoSL`) | `DEUIDXEUR` (3.36M) | `237` trades · WR `64.14%` · PF **`1.85`** · `+136.35%` · Sharpe `0.97` · Bar DD `13.30%` · `10/11` yrs · `p=0.0012` | PF **`2.07`** · Sharpe **`1.26`** · `5/5` yrs (`p=0.0039`) | **VERIFIED** *(survives `2.0x`: PF `1.74`)* |
| **Turnaround Tuesday** (`DAX_SL_2xATR14`) | `DEUIDXEUR` (3.36M) | `237` trades · WR `64.14%` · PF **`1.69`** · `+114.27%` · Calmar **`0.65`** · Bar DD **`10.82%`** · `10/11` yrs · `p=0.0048` | PF `1.81` · Sharpe `1.06` · `5/5` yrs (`p=0.0190`) | **VERIFIED (Tail-Capped)** |
| **Channel Breakout H1** *(Original Baseline)* | `XAUUSD` (3.87M) | `903` trades · WR `50.50%` · PF `1.11` · `+25.88%` · Sharpe `0.41` · DD `21.43%` · `5/11` yrs · `p=0.1722` | PF `1.25` · Sharpe `0.94` *(IS was PF `0.99`)* | **REFUTED** *(vs. `58% WR / PF 1.39` claim)* |
| **Gold V3** *(Recovered: M1-close, No TP, VolFilter)* | `XAUUSD` (3.87M) | `736` trades · WR `53.80%` · PF **`1.30`** · `+62.35%` · Sharpe **`0.85`** · DD **`9.22%`** · `8/11` yrs · `p=0.0069` | PF **`1.37`** · Sharpe **`1.17`** · DD **`6.70%`** (`p=0.0144`) | **RECOVERED & PASS** *(survives `2.0x`: PF `1.15`)* |
| **Daily Range Breakout OCO** | `USDJPY` (4.07M) | `2,768` trades · WR `45.05%` · PF `1.07` · `+28.73%` · Sharpe `0.39` · Bar DD `13.49%` · `6/11` yrs · `p=0.1839` | *`0.0x`: PF `1.22` · `1.5x`: PF `1.00` · `2.0x`: PF `0.94`* | **REFUTED** *(cost-fragile; dropped)* |

> **Forensic DAX Finding (Exposure, Drift & Tail Risk):** Turnaround Tuesday is not a long swing strategy—by rule (`Mon 09:05 → Tue 22:55` Athens time) each trade lasts at most `~37.8h` (`~1.58d`), leaving the strategy invested in only `~13–17%` of trading days (`237` trades / `2,819` days). Its `PF 1.85` result is not passive index drift: it earns `41.53 bps` gross per trade and stayed positive in both the `2020` COVID shock (`+12.14%`) and the `2022` bear market (`+9.25%`). Costs consume only `~8.7%` of gross edge (`41.53 → 37.91 bps`), allowing it to survive `2.0x` friction at `PF 1.74`. The real trade-off is overnight gap and tail risk (`Worst Trade -5.19%`, `Worst MAE -5.73%`, `Worst Day MTM -5.59%`); fixed `3%–5%` stops whipsaw near reversal lows and worsen `MC P95 DD` (`18.98% → 22.98%–24.65%`), whereas only the volatility-adaptive `2× Daily ATR(14)` stop (`shift(1)`) improves both `Bar MTM DD` (`13.30% → 10.82%`) and `Calmar` (`0.60 → 0.65`).
>
> **Forensic Gold Finding (Replication Gap & Plateau):** The gap between baseline `H1_close` (PF `1.11`) and the external `58% WR / PF 1.39 / 10-of-11` claim came from two structural differences: triggering on **`M1_close`** against the prior 175 completed H1 hours and **removing the fixed `1.0%` TP cap** (`M1_close / no_tp_trail_0.50%` achieves `10/11` profitable years at `1.0x`, and `PF 1.38 / Sharpe 1.31` at `0.0x`). The `3×3` plateau check (`9/9` profitable cells, PF `1.14–1.28`) was evaluated on the unfiltered base M1 core (`V1`); adding the causal H1 `ATR(24) > 30d median` regime filter (`Gold V3`) cuts drawdown by `~31%` (`13.45% → 9.22%`) and passes elevated slippage stress (`$0.15/side` PF `1.25`, `$0.25/side` PF `1.20`).
>
> **Forensic USDJPY Finding (Cost Fragility):** At `0.0x` friction the strategy hits `PF 1.223`, reproducing the external `PF 1.22` claim almost verbatim. Under realistic `1.0x` costs, however, `1.84 bps` of friction consumes `~65%` of the thin `2.83 bps` gross edge (`PF 1.07`, `p=0.1839`, break-even `~1.54x`, `1,828d` DD recovery), while net profits cluster heavily in the `2020–2022` macro trend regime (`+11.00%`, `+3.25%`, `+16.83%`).

---

## Portfolio Construction (`DAX + Gold V3`)

Dropping the cost-fragile `USDJPY` sleeve and pairing `DAX Turnaround Tuesday` with `Gold V3` yields near-zero structural correlation (**Full `-0.03`**, **IS `-0.07`**, **OOS `+0.02`**, **COVID 2020 `-0.14`**, **2022 Bear `+0.16`**).

| Portfolio (`1.0x` Cost, `2016–2026`) | Total Ret | CAGR | Sharpe | Sortino | Calmar | Realized DD | Bar MTM DD | Recovery | Prof. Years |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Baseline_3Sleeve_RP_1x` *(DAX + Gold H1 + USDJPY)* | `62.67%` | `4.35%` | `1.13` | `2.01` | `0.99` | `4.12%` | `4.40%` | `469d` | `10/11` |
| **`Final_2Sleeve_RollingRP` (`1x`, 20–80% 60d RP)** | **`96.55%`** | **`6.23%`** | **`1.34`** | **`2.41`** | **`1.16`** | **`4.92%`** | **`5.36%`** | **`32d`** | **`10/11`** |
| `Final_2Sleeve_CappedSL_RP` (`1x`, `DAX_SL_2xATR14`) | `87.16%` | `5.76%` | `1.21` | `2.06` | `1.12` | `4.82%` | **`5.15%`** | `173d` | `9/11` |
| `Final_2Sleeve_RollingRP_VT10` *(10% Vol Target)* | `382.77%` | `15.11%` | `1.38` | `2.50` | `1.30` | `9.81%` | `11.64%` | `165d` | `10/11` |

- **OOS (`2022–2026`) Highlight (`Final_2Sleeve_RollingRP`, `1x`):** `5/5` profitable years, `+49.19%`, **Sharpe `1.72`**, **Sortino `3.28`**, **Calmar `2.13`**, Bar MTM DD `3.88%`.
- **Leverage & Prop-Firm Risk Note:** While `VT10` amplifies CAGR to `15.11%`, its leverage scaling pushes Worst Daily MTM loss to **`-11.64%`**. Natural **`1x`** (`Worst Day MTM -3.88%`) or `CappedSL` (`-3.83%`, `Bar MTM DD 5.15%`) is recommended for strict daily-loss accounts.

---

## Hybrid Engine Architecture & Benchmark

The simulation kernel accepts **only flat contiguous NumPy arrays and cost scalars** (zero Pandas objects inside the loop), allowing `engine.simulator.run_simulation(..., backend="auto" | "cpp" | "numba" | "python")` to swap transparently between Python, Numba JIT, and a **zero-copy C++20 `pybind11` extension** (`engine._cpp_simulator`, GIL released, `MSVC 1944 /std:c++20 /O2 /LTCG /fp:precise`).

### Aggregate Performance (`11,292,415` Real M1 Bars)

| Engine | Time (`11.29M` Bars) | Throughput (`M bars/s`) | Speedup vs. Python | Cold Start (`DEUIDXEUR` 3.36M) |
| --- | --- | --- | --- | --- |
| `Pure Python` *(200k-bar slice extrap.)* | `30,697.3 ms` | `0.37` | `1.0×` | — |
| `Numba JIT (Cold)` | `7,206.0 ms` | `1.57` | `4.3×` | `7,116.3 ms` |
| `Numba JIT (Warm, 5-run median)` | `116.1 ms` | `97.25` | `264.4×` | — |
| **`C++20 pybind11` (Warm, 5-run median)** | **`123.8 ms`** | **`91.24`** | **`248.0×`** | **`34.5 ms` (`206.4×` faster)** |

- **Systems Optimization Note:** Hoisting `std::vector` pointers to avoid MSVC alias reloads, flushing daily equity once per rollover (eliminating 11.29M redundant L1 writes), and replacing CRT `std::isnan` with branchless IEEE-754 `x != x` lifted C++20 throughput by **+64%** (`55.8 → 91.2 M bars/s`) — beating warm Numba on the order-heavy `USDJPY DRB OCO` dataset (`56.65 ms` vs. `57.87 ms`) while delivering **206× faster cold starts** for CLI/service execution.
- **Verification:** `20 / 20` `pytest` tests passing (0 warnings), including synthetic order/cost/swap suites, zero-look-ahead perturbation tests, and **`atol=1e-12` bit-for-bit C++20 vs. Numba parity across all 11.29M real M1 bars**.

---

## Visual Highlights

| Final 2-Sleeve Portfolio vs. Baseline & Single Sleeves | Gold V3 Execution & Slippage Frontier |
| --- | --- |
| ![Final Portfolio Equity & Drawdown](reports/final_portfolio_equity_dd.png) | ![Gold M1 Slippage Frontier](reports/gold_m1_slippage_frontier.png) |

| DAX 40 Tail-Risk & Catastrophic Stop Audit | Engine Throughput & Latency Benchmark |
| --- | --- |
| ![DAX Tail Risk & SL](reports/dax_tail_risk_sl.png) | ![Engine Benchmark](reports/engine_benchmark.png) |

---

## Reproducibility

```powershell
# 1. Install Python dependencies (incl. pybind11, numba, pyarrow, pytest)
python -m pip install -r requirements.txt

# 2. Build the C++20 pybind11 extension in-place (MSVC 2022 Developer Shell or GCC/Clang)
$env:DISTUTILS_USE_SDK = "1"; $env:MSSdk = "1"
python setup.py build_ext --inplace

# 3. Download 2016–2026 M1 UTC Parquet data (resumable per year/month)
python data/fetch_dukascopy.py --symbols XAUUSD USDJPY DEUIDXEUR --start 2016-01 --end 2026-11

# 4. Run full test suite (includes C++20 vs Numba 11.29M-bar bit-for-bit parity)
python -m pytest -v

# 5. Reproduce research audits, portfolio report, and engine benchmark
python run_research.py --strategies all
python research/gold_deep_dive.py
python research/gold_m1_validation.py
python research/final_portfolio_study.py
python benchmarks/bench_engines.py
```

### Repository Layout

```text
cpp/            C++20 simulation kernel header & pybind11 bindings
data/           Strict UTC Parquet loader & resumable Dukascopy M1 fetcher
engine/         DST timezone utils, cost model, backend dispatcher & compiled _cpp_simulator
strategies/     Zero-look-ahead signal generators (Turnaround Tuesday, Channel Breakout, DRB OCO)
analytics/      Performance metrics, cost stress, Monte Carlo bootstrap & risk-parity portfolio
research/       Gold forensic audit, M1 validation, DAX tail-risk & final portfolio studies
benchmarks/     Pure Python vs Numba (Cold/Warm) vs C++20 benchmark runner
tests/          Synthetic unit tests, look-ahead tests & 11.29M-bar C++20 parity tests
reports/        Generated Markdown reports & PNG charts
```
