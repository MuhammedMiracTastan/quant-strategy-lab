# Quant Strategy Lab — Forensic M1 Audit & Hybrid C++20 / Numba Backtest Engine

A systematic M1 backtesting and forensic research laboratory testing systematic market anomalies and cross-asset strategies across **18,056,838 real 1-minute Bid+Ask bars (2016–2026)** (5 Dukascopy instruments, `N_repo = 74`) under strict zero-look-ahead, DST-aware broker time, conservative Bid/Ask fills, and correlation-aware multiple-testing adjustment — powered by a **drop-in C++20 (`pybind11` + `std::jthread`) / Numba / Python** simulation engine checked to **`atol=1e-12` numerical parity**.

> **Scope (`N_repo = 60 → 66 → 70 → 74`):** Core audit tests 3 retail anomalies (`DEUIDXEUR`, `XAUUSD`, `USDJPY`; `11.29M` M1 Bid+Ask bars, `N_repo = 60`), expanded with 5 pre-registered public strategies (`6` variants adding `USATECHIDXUSD` & `USA500IDXUSD`, `N_repo = 66`), `+ 4` Out-of-Asset IBS variants (`SP500_IBS` & `DAX_IBS`, `N_repo = 70`), and `+ 4` Donchian `50/20` L+S trend variants (`18.06M` total M1 bars, **`N_repo = 74`**) audited with Holm-Bonferroni, White's Reality Check, Hansen's SPA, and Romano-Wolf StepM.
>
> **Companion Repository:** 11-year real-Ask M1 forensic audits of intraday SMC/ORB strategies (`XAU Core V2` and `NQ ORB Pro V11`, both rejected on blind backward OOS) generated with this engine are published in [`smc-quant-research`](https://github.com/MuhammedMiracTastan/smc-quant-research).

```mermaid
flowchart LR
    A["Dukascopy Bi5 (Bid + Ask M1)"] --> B["Causal UTC Parquet (Zero bfill)"]
    B --> C["Bid-Side Signals (shift(1), Europe/Athens)"]
    C --> D["C++20 Engine (SWAR Core + std::jthread Batch)"]
    D --> E["Forensic Analytics (DSR / BH-FDR / Block Bootstrap)"]
```

---

## Project Thesis & Integrity Rules

Most published retail backtests fail live trading due to hidden look-ahead bias, optimistic intra-bar TP-before-SL fills, single-sided Bid-only fills, missing overnight swaps, or multiple-testing selection bias. Every experiment in this repository enforces:

- **Zero Look-Ahead Bias:** All HTF indicators (daily SMA, daily ATR(14), 175-hour channel, H1 ATR(24) regime filter, rolling risk-parity weights) strictly use completed prior bars (`shift(1)`), tested via automated future-perturbation invariance checks.
- **Exact Side-Aware Bid/Ask Execution:** Indicators and signals remain on Bid candles, while order triggering, fills, trailing stops, and MTM valuations use the executable side (Long entry/Buy Stop on **Ask**, Long exit/trailing/MTM on **Bid**; Short entry/Sell Stop on **Bid**, Short exit/trailing/MTM on **Ask**). Crossed quotes are guarded via `Ask_m = Bid + m * max(Ask - Bid, 0)`. Spread is embedded in fill prices and never double-counted.
- **Conservative Intra-Bar Execution:** Whenever SL and TP are both touched within the same M1 candle, **SL always triggers first**. Pending stop fills are gap-aware with immediate OCO cancellation.
- **Timezone Hygiene:** Raw M1 Parquet datasets are stored in UTC nanoseconds (`int64`); session clocks convert dynamically via `Europe/Athens` (EET/EEST, DST-aware).
- **Friction & Multiple-Testing Audit:** One-way slippage, round-trip commission, and overnight swap with **3× Wednesday rollover** apply on top of real Dukascopy Bid/Ask spreads, reported alongside both within-family (`N_family`) and repo-wide (`N_repo = 60` core / `N_repo = 74` expanded) Bonferroni, Holm, BH-FDR, DSR, WRC, Hansen SPA, and Romano-Wolf StepM adjustments.

---

## Claims vs. Reality (2016–2026, Real Dukascopy Bid/Ask, `1.0x` Costs)

| Strategy | Instrument (Bars) | Full-Sample (`1.0x` Real Ask) | `2022–2026 Sub-Period*` | `p_raw` / `p_bonf_fam` / `p_bonf_repo` | Verdict |
| --- | --- | --- | --- | --- | --- |
| **Turnaround Tuesday** (`DAX_NoSL`) | `DEUIDXEUR` (3.36M) | `237` tr · WR `64.14%` · PF **`1.83`** · `+133.91%` · Sh `0.96` · Bar DD `13.32%` · UW `283d` · `10/11` yrs | PF `2.05` · Sh `1.25` · `5/5` yrs | `0.0014` / **`0.0181`** (`N=13`) / `0.0835` (`N=60`) | **SURVIVES REAL ASK & FAMILY BONFERRONI** *(fails repo `N=60`; `2.0x`: PF `1.72`)* |
| **Turnaround Tuesday** (`DAX_SL_2xATR14`) | `DEUIDXEUR` (3.36M) | `237` tr · WR `64.14%` · PF `1.68` · `+112.06%` · Cal `0.64` · Bar DD `10.84%` · UW `283d` · `10/11` yrs | PF `1.79` · Sh `1.05` · `5/5` yrs | `0.0054` / `0.0698` (`N=13`) / `0.3223` (`N=60`) | **TAIL-CAPPED · FAILS BONFERRONI** *(lower Bar MTM DD, `p_bonf_fam > 0.05`)* |
| **Channel Breakout H1** *(Baseline)* | `XAUUSD` (3.87M) | `900` tr · WR `50.00%` · PF `1.08` · `+17.24%` · Sh `0.29` · Bar DD `26.33%` · UW `3520d` · `4/11` yrs | *`2016–21` weak; `1.5x`: PF `0.97`* | `0.3333` / `1.0000` (`N=42`) / `1.0000` (`N=60`) | **REFUTED** *(vs. `58% WR / PF 1.39` claim)* |
| **Gold V1** *(M1-close, No TP)* | `XAUUSD` (3.87M) | `1,101` tr · WR `51.77%` · PF `1.16` · `+52.89%` · Sh `0.63` · DD `16.01%` · UW `1707d` · `9/11` yrs | PF `1.23` · Sh `0.94` *(2016–21: PF `1.09`)* | `0.0478` / `1.0000` (`N=42`) / `1.0000` (`N=60`) | **BORDERLINE / FAILS BONFERRONI** |
| **Gold V3** *(V1 + Causal VolFilter)* | `XAUUSD` (3.87M) | `733` tr · WR `53.48%` · PF `1.23` · `+47.48%` · Sh `0.69` · DD `10.97%` · UW `1376d` · `8/11` yrs | PF `1.32` · Sh `1.01` *(2016–21: PF `1.14`)* | `0.0270` / `1.0000` (`N=42`) / `1.0000` (`N=60`) | **BORDERLINE / FAILS BONFERRONI** *(`2.0x`: PF `1.06`)* |
| **Daily Range Breakout OCO** | `USDJPY` (4.07M) | `2,771` tr · WR `45.25%` · PF `1.10` · `+43.67%` · Sh `0.55` · Bar DD `11.06%` · UW `1327d` | *`0.0x`: PF `1.22` · `2.0x`: PF `0.98`* | `0.0626` / `0.3130` (`N=5`) / `1.0000` (`N=60`) | **REFUTED / INSIGNIFICANT** *(`p_raw > 0.05`)* |

_\*`2022–2026 Sub-Period*` is a **Sub-Period Stability Check (Not Blind OOS)**: Gold (`M1_close`, `no_tp`, ATR filter) and DAX stop rules were selected after inspecting the full `2016–2026` sample._

### Multiple-Testing Depth: DSR, BH-FDR (`m=60`) & Breakeven Slippage

Full 60-variant pool & empirical `var_sr` / `SR_0` disclosure: [`reports/multiple_testing_audit.md`](reports/multiple_testing_audit.md). `PSR/DSR` use **non-annualized daily calendar returns** (`sim.daily_returns`) and raw Pearson kurtosis (Normal = `3.0`). `q_BH` adjusts two-sided trade `t-test` `p_raw` over the true `m=13 / 42 / 5` family pools and full `m=60` repo pool.

| Strategy | Skew | Kurt | `PSR(0)` | `DSR` *(Fam / Repo)* | `q_BH` *(Fam / Repo)* | Breakeven Slip *(bps/side \| RT)* |
| --- | --- | --- | --- | --- | --- | --- |
| `DAX_NoSL` | `3.13` | `68.48` | `0.9997` | **`0.9982`** / `0.8351` | **`0.0049` / `0.0228`** | **`17.96`** \| `35.91` |
| `DAX_SL_2xATR14` | `2.89` | `69.57` | `0.9986` | `0.9937` / `0.7212` | `0.0085` / `0.0333` | `15.88` \| `31.76` |
| `Gold_Baseline_H1` | `1.66` | `11.79` | `0.8391` | `0.1745` / `0.0926` | `0.4203` / `0.3965` | `0.88` \| `1.77` |
| `Gold_V1_M1_NoTP` | `1.33` | `11.74` | `0.9848` | `0.5863` / `0.4309` | `0.1672` / `0.1146` | `1.93` \| `3.86` |
| `Gold_V3_M1_VolFilter` | `1.77` | `20.93` | `0.9917` | `0.6662` / `0.5132` | `0.1504` / `0.0811` | `2.65` \| `5.30` |
| `USDJPY_DRB_OCO_6h` | `0.73` | `12.10` | `0.9702` | `0.9266` / `0.3271` | `0.1364` / `0.1391` | `0.65` \| `1.31` |

### Multiple-Testing Variant Inventory

| Family | Structural | Non-Center Grid | `N_family` | Scope Notes |
| --- | --- | --- | --- | --- |
| `DAX` (`DEUIDXEUR`) | `5` | `8` | **`13`** | `NoSL`, `3%`, `4%`, `5%`, `2xATR14` + `sma_days ∈ {20..60}` excl. `40` |
| `GOLD` (`XAUUSD`) | `20` | `22` | **`42`** | Baseline L/S/All (`3`) + ablation (`9`) + hypotheses (`4`) + `V2/V1_S/V3/V4` (`4`) + H1 scan (`6`) + `V1` `3×3` (`8`) + `V3` `3×3` (`8`) |
| `USDJPY` (`USDJPY`) | `1` | `4` | **`5`** | `DRB_OCO_6h` + `range_hours ∈ {4,5,7,8}` excl. `6` |
| **`ALL_REPO`** | **`26`** | **`34`** | **`60`** | Excludes cost-stress runs on fixed signals; `+7` portfolio overlays noted separately |

> **Forensic DAX Finding (Exposure, Drift & Tail Risk):** Turnaround Tuesday is a short-horizon mean-reversion rule (`Mon 09:05 → Tue 22:55` Athens time, max `~37.8h` per trade, `237` trades across `2,819` days) earning `41.53 bps` gross (`37.47 bps` net on real Ask) and remaining positive in both `2020` (`+11.93%`) and `2022` (`+9.03%`). Within the core 3-anomaly suite (`N=60`), it is the **only variant that survives within-family Bonferroni (`p_bonf_fam = 0.0181`), BH-FDR (`q_BH_fam = 0.0049`, `q_BH_repo = 0.0228`), and family DSR (`0.9982`)**, with **`17.96 bps/side`** breakeven extra slippage. Its main trade-off is tail risk (`Worst Trade -5.20%`, `Worst MAE -5.75%`, `Worst Day MTM -5.60%`). Diagnostic decomposition shows the 5 worst trades came primarily from **active-session selloffs** rather than closed-market CFD gaps (`2020-02-24`: `-5.20%` = `-0.05%` gap + `-5.12%` session; `2016-07-04` pre-24h CFD had `-0.37%` gap / `-2.67%` session). Across causal `Daily ATR(14)%` terciles *(diagnostic only — no filter added)*, `High Vol (>1.87%)` drove `+63.48%` (`80.36 bps`/trade, PF `2.86`) vs. `Low Vol` (`17.47 bps`, PF `1.42`, worst trade `-5.20%` during the Feb 2020 vol shock) and `Mid Vol` (`14.59 bps`, PF `1.29`). Fixed `3%–5%` stops worsen `MC P95 DD`; only `2× Daily ATR(14)` (`shift(1)`) lowers `Bar MTM DD` (`13.32% → 10.84%`) and raises `Calmar` (`0.60 → 0.64`).
>
> **Forensic Gold Finding (Replication Gap, Separate Plateaus & Bonferroni):** Switching from `H1_close` (PF `1.08`) to `M1_close` with fixed `1.0%` TP removed narrows the gap to the external claim (`0.0x`: PF `1.38`, `10/11` profitable years; `1.0x` real Ask: PF `1.16`, `9/11` yrs). Separate `3×3` plateau grids (`lookback ∈ {125,175,225}` × `sl/trail ∈ {0.40%,0.50%,0.60%}`, real Ask `1.0x`) show `9/9` cells with `PF > 1.05` on **both** `V1` (`PF 1.09–1.23`, `Sharpe 0.40–0.81`) and `V3` (`PF 1.08–1.24`, `Sharpe 0.26–0.70`, `Max UW 1,124d–2,055d`). However, under real Ask spreads and the `N=42` family multiple-testing count, **neither `V1` (`p_raw=0.0478`) nor `V3` (`p_raw=0.0270`) survives Bonferroni correction** (`p_bonf_fam = 1.0000`), and `2016–2021` performance alone is statistically insignificant (`V1 p=0.4257`, `V3 p=0.3337`).
>
> **Forensic USDJPY Finding (Spread Sensitivity & Regime Clustering):** At `0.0x` friction, `DRB_OCO_6h` hits `PF 1.223`, matching the external `PF 1.22` claim. Using real Dukascopy ECN Ask quotes (`4.0 pts` median vs. the conservative `8.0 pts` retail assumption) lifts returns from `+28.73%` to `+43.67%` (`PF 1.10`, `Sharpe 0.55`, `Max UW 1,327d`), yet the strategy still fails conventional significance (`p_raw = 0.0626`, `p_bonf_fam = 0.3130`), turns negative at `2.0x` friction (`PF 0.98`), and clusters heavily in the `2020–2022` macro trend regime.

---

## Execution Audit Impact (`Before → Fixed-Spread Fix → Real Ask`)

| Strategy / Portfolio (`Full 2016–2026`, `1.0x`) | Before (Bid-only, dbl-spread bug) | Stage 1 (Bid/Ask Fix, Fixed Spread) | Stage 2 (Real Dukascopy Ask) |
| --- | --- | --- | --- |
| `DAX_NoSL` (`DEUIDXEUR`) | PF `1.85` · `+136.35%` · Sh `0.97` | PF `1.85` · `+136.33%` · Sh `0.97` | PF `1.83` · `+133.91%` · Sh `0.96` |
| `DAX_SL_2xATR14` (`DEUIDXEUR`) | PF `1.69` · `+114.27%` · Sh `0.86` | PF `1.69` · `+114.25%` · Sh `0.86` | PF `1.68` · `+112.06%` · Sh `0.85` |
| `Gold Baseline H1` (`XAUUSD`) | PF `1.11` · `+25.88%` · Sh `0.41` | PF `1.11` · `+25.58%` · Sh `0.41` | PF `1.08` · `+17.24%` · Sh `0.29` |
| `Gold V1` (`M1_close, NoTP`) | PF `1.22` · `+73.90%` · Sh `0.81` | PF `1.23` · `+79.89%` · Sh `0.85` | PF `1.16` · `+52.89%` · Sh `0.63` |
| `Gold V3` (`V1 + VolFilter`) | PF `1.30` · `+62.35%` · Sh `0.85` | PF `1.31` · `+66.44%` · Sh `0.89` | PF `1.23` · `+47.48%` · Sh `0.69` |
| `USDJPY DRB OCO` (`USDJPY`) | PF `1.07` · `+28.73%` · Sh `0.39` | PF `1.08` · `+31.66%` · Sh `0.43` | PF `1.10` · `+43.67%` · Sh `0.55` |
| `Final_2Sleeve_RollingRP` (`1x`) | Ret `+96.55%` · Sh `1.34` · DD `5.36%` | Ret `+98.11%` · Sh `1.35` · DD `5.35%` | Ret `+84.05%` · Sh `1.24` · DD `5.41%` |

**Real Ask Audit Findings** ([`reports/ask_spread_audit.md`](reports/ask_spread_audit.md)):
- **Data integrity:** Across all `11,292,415` M1 bars, **`0` missing Ask bars**, **`0` missing Ask days**, and **`0` crossed quotes** (`ask < bid` checked across all 4 OHLC columns). Causal merge uses no `ffill`/`bfill`.
- **Gold (`XAUUSD`) spread expansion:** Median close spread is **`33.8 pts` (`1.88 bps`)** vs. `$0.25` default (rollover `44.0 pts` / `2.46 bps`), widening in nominal dollars to **`58.0 pts` (2025)** and **`66.0 pts` (2026)** (`1.73 → 1.47 bps` as price rose) — the main driver behind Gold's real-Ask drop.
- **DAX (`DEUIDXEUR`) rollover cost:** Median spread is **`21.8 pts` (`1.37 bps`)** vs. `15.0 pts` default, widening to **`74.1 pts` (`4.76 bps`)** during `23:45–01:15` Athens rollover (`2018–2026`).
- **USD/JPY ECN vs. retail:** Dukascopy's ECN median spread is **`4.0 pts` (`0.35 bps`; excl. rollover `0.33 bps`)** — half of the `8.0 pts` retail assumption (rollover `14.0 pts`, widening to `30–33 pts` in `2025–2026`), which explains the `+12%` jump relative to Stage 1.

---

## Portfolio Construction (`DAX + Gold V3`, Real Ask `1.0x`)

Pairing `DAX Turnaround Tuesday` with `Gold V3` yields negative-to-near-zero daily correlation (**Full `-0.08`**, **`2016–2021` `-0.14`**, **`2022–2026*` `-0.00`**, **COVID 2020 `-0.30`**, **2022 Bear `+0.15`**).

| Portfolio (`1.0x` Real Ask, `2016–2026`) | Total Ret | CAGR | Sharpe | Sortino | Calmar | Bar MTM DD | Max UW | IID / Blk5 / Blk20 P95 DD | Prof. Years |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Baseline_3Sleeve_RP_1x` *(DAX+Gold H1+JPY)* | `64.48%` | `4.45%` | `1.15` | `2.05` | `1.02` | `4.36%` | `461d` | `9.13%` / `8.29%` / `7.43%` | `10/11` |
| **`Final_2Sleeve_RollingRP`** *(`1x`, 20–80% 60d RP)* | **`84.05%`** | **`5.60%`** | **`1.24`** | **`2.18`** | **`1.04`** | **`5.41%`** | **`374d`** | **`9.69%` / `9.67%` / `9.29%`** | **`10/11`** |
| `Final_2Sleeve_CappedSL_RP` *(`1x`, `DAX_SL_2xATR14`)* | `75.31%` | `5.15%` | `1.11` | `1.84` | `1.01` | **`5.09%`** | `374d` | `11.57%` / `11.48%` / `9.84%` | `9/11` |
| `Final_2Sleeve_RollingRP_VT10` *(10% Vol Target)* | `325.57%` | `13.82%` | `1.29` | `2.29` | `1.12` | `12.31%` | `426d` | `21.13%` / `20.79%` / `20.30%` | `10/11` |

- **Leverage & Prop-Firm Risk Note:** `VT10` lifts CAGR to `13.82%` but pushes Worst Daily MTM loss to **`-11.78%`**. Unlevered **`1x`** (`Worst Day MTM -3.93%`) or `CappedSL` (`-3.87%`, `Bar MTM DD 5.09%`) is far safer for strict daily-loss limits.
- **Note on Gold V3 Sleeve Status:** Because `Gold V3` does not clear family Bonferroni (`p_bonf_fam = 1.0000`), live deployment should treat the `Gold V3` sleeve strictly as a low-correlation diversifier rather than a standalone statistically established alpha.

---

## Public Strategies Expansion (2016–2026, Real Dukascopy Bid/Ask, `1.0x` Costs)

Five additional public strategies (`6` pre-registered variants, zero post-hoc tuning or filter additions) were evaluated on real Dukascopy Bid+Ask M1 data (`USATECHIDXUSD` `3.44M` bars, `USA500IDXUSD` `3.33M` bars, `XAUUSD` `3.87M` bars) using the production C++20 engine. Full audit: [`reports/public_strategies_report.md`](reports/public_strategies_report.md).

### 1. Pre-Registered Verdict Table (`N_repo = 66` = `60` original + `6` expansion)

| Strategy | Instrument | Full-Sample (`1.0x` Real Ask) | `2016–21` / `2022–26*` *(Not Blind OOS)* | `p_raw` / `q_BH_r66` / `DSR_r66` | `BE_Slip` *(bps/side)* | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| **`NQ_IBS_NoSL`** | `USATECHIDXUSD` | `219` tr · WR `67.12%` · PF **`2.22`** · **`+176.55%`** · Sh `1.01` · DD `15.86%` · UW `525d` · **`10/11`** yrs | PF `3.43` / PF `1.71` (`6/6` / `4/5`) | `0.0000` / **`0.0029`** / **`0.8320`** | **`23.28`** | **SURVIVES FAMILY & REPO BONFERRONI** *(`p_bonf_r66 = 0.0029`, `2.0x`: PF `1.95`)* |
| **`NQ_IBS_SL_2xATR14`** | `USATECHIDXUSD` | `223` tr · WR `66.37%` · PF `1.78` · `+123.21%` · Sh `0.81` · DD `17.00%` · UW `627d` · `9/11` yrs | PF `2.56` / PF `1.42` (`5/6` / `3/5`) | `0.0022` / `0.0226` / `0.6070` | `18.03` | **SURVIVES FAMILY BONFERRONI** *(fails repo `N=66`; higher DD than `NoSL`)* |
| `XAU_ATR_BO` | `XAUUSD` | `702` tr · WR `15.38%` · PF `1.12` · `+38.57%` · Sh `0.33` · DD `34.24%` · UW `1676d` · `6/11` yrs | PF `1.05` / PF `1.17` (`3/6` / `2/5`) | `0.2923` / `0.3820` / `0.0869` | `2.32` | **NOT SIGNIFICANT / REFUTED** *(`p_raw > 0.05`, `2.0x`: PF `0.99`)* |
| `NQ_MOM12` *(CFD)* | `USATECHIDXUSD` | `3` tr · WR `100.00%` · PF `inf` · `+194.83%` · Sh `0.56` · DD `34.37%` · UW `935d` · `8/11` yrs | `+122.75%` / `+33.92%` | `0.1484` / `0.2720` / `0.2798` | `2099.95` | **NOT SIGNIFICANT / SWAP-DRAGGED** *(`N=3`; `p_daily=0.0612`)* |
| `SP500_MOM12` *(CFD)* | `USA500IDXUSD` | `4` tr · WR `50.00%` · PF `2.95` · `+38.97%` · Sh `0.26` · DD `44.09%` · UW `2357d` · `7/11` yrs | `+12.12%` / `+24.28%` | `0.4924` / `0.5328` / `0.0576` | `417.27` | **NOT SIGNIFICANT / SWAP-DRAGGED** *(`N=4`; `2.0x`: PF `0.53`)* |
| `SP500_4H_FBR` | `USA500IDXUSD` | `1,341` tr · WR `65.85%` · PF **`0.91`** · **`-37.85%`** · Sh `-0.36` · DD `48.41%` · UW `>3392d` | PF `0.93` / PF `0.88` (`2/6` / `2/5`) | `0.2123` / `0.3393` / `0.0002` | `0.00` | **REFUTED** *(`PF <= 1.0`, `0.0x`: `-2.03%`, high-WR trap)* |

_\*`2016–2021 vs 2022–2026` is a **Sub-Period Stability Check (Not Blind OOS)**. Expanded repo pool `N_repo = 66` has empirical `Var_SR_Daily = 0.000379`, `SR_0_Daily = 0.0463` (`Ann ≈ 0.74`)._

### 2. `MOM12` Comparison: CFD (`-8.03%/yr` Swap) vs. ETF (`0` Swap) vs. Buy & Hold (`Active 2017-02 → 2026`)

| Strategy | Mode | Net% | CAGR% | Sharpe | MaxDD% | Max UW | TIM% | Pos. Years |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `NQ_MOM12` | CFD (`1.0x` Swap) | `+194.83%` | `11.33%` | `0.59` | `34.37%` | `935d` | `87.57%` | `8/10` |
| `NQ_MOM12` | ETF (`0` Swap) | `+354.47%` | `16.21%` | `0.83` | `31.95%` | `791d` | `87.57%` | `8/10` |
| `NQ_MOM12` | Buy & Hold | `+427.51%` | `17.95%` | `0.85` | `37.79%` | `756d` | `100.00%` | `8/10` |
| `SP500_MOM12` | CFD (`1.0x` Swap) | `+38.97%` | `3.32%` | `0.28` | `44.09%` | `2357d` | `85.48%` | `7/10` |
| `SP500_MOM12` | ETF (`0` Swap) | `+139.45%` | `9.05%` | `0.63` | `35.70%` | `746d` | `85.48%` | `7/10` |
| `SP500_MOM12` | Buy & Hold | `+222.09%` | `12.31%` | `0.74` | `35.70%` | `746d` | `100.00%` | `8/10` |

> **`NQ_IBS_NoSL` Tail & Regime Note (Observational Only — No Filter Added):** The worst trade (`2025-04-03`, `-6.20%`, `MAE -12.04%`) suffered a `-4.59%` closed-market weekend CFD gap; trades #2–#5 (`-5.73%` to `-3.74%`) were predominantly active-session selloffs. Across causal `Daily ATR(14)% [t-1]` terciles, `High Vol (>2.10%)` yielded `74.28 bps/trade` (PF `2.31`, worst `-6.20%`) vs. `Mid Vol` (`35.79 bps`, PF `2.08`) and `Low Vol` (`32.30 bps`, PF `2.09`). C++20 `10k` circular block bootstrap reports `Blk5/Blk20 P95 DD = 21.09% / 18.00%`, `P(Loss) = 0.00%`.

### 3. Correlation-Aware Multiple Testing (`M_panel = 66 = N_repo`: Holm, WRC, Hansen SPA & Romano-Wolf StepM)

Using the aligned real Dukascopy daily-return panel (`T = 2,878 × M = 66`, zero synthetic data, `10,000` joint time-indexed Circular Block Bootstrap draws with Newey-West Bartlett HAC, `seed = 42`):

- **Effective Independent Trials:** Participation Ratio **`N_eff_PR = 4.62`** | Nyholt `52.73` | Gao (99.5%) `47` (out of `66` correlated variants).
- **Global Reality-Check & Hansen SPA (`M_panel = 66`, Best = `NQ_IBS_NoSL`):**
  - `block_size = 5`: `T_max = 3.780`, **`p_WRC = 0.0037`**, **`p_SPA = [0.0037 / 0.0037 / 0.0037]`** *(lower / consistent / upper; `0` eliminated)*
  - `block_size = 20`: `T_max = 4.213`, **`p_WRC = 0.0010`**, **`p_SPA = [0.0010 / 0.0010 / 0.0010]`** *(lower / consistent / upper; `0` eliminated)*

| Strategy | `p_raw` | `p_bonf_r66` | `p_holm_r66` | `q_BH_r66` | **`p_RW_blk5`** | **`p_RW_blk20`** | `DSR_r66` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`NQ_IBS_NoSL`** | `0.0000` | `0.0029` | `0.0029` | `0.0029` | **`0.0037`** | **`0.0010`** | `0.8251` |
| **`DAX_NoSL`** | `0.0014` | `0.0919` | `0.0877` | `0.0200` | **`0.0201`** | **`0.0206`** | `0.7738` |
| **`NQ_IBS_SL_2xATR14`** | `0.0022` | `0.1468` | `0.1357` | `0.0229` | **`0.0482`** | **`0.0225`** | `0.5966` |
| `DAX_SL_2xATR14` | `0.0054` | `0.3546` | `0.3008` | `0.0317` | `0.0582` | `0.0469` | `0.6429` |
| `Gold_V3_M1_VolFilter` | `0.0270` | `1.0000` | `1.0000` | `0.0811` | `0.2226` | `0.2311` | `0.4294` |
| `Gold_V1_M1_NoTP` | `0.0478` | `1.0000` | `1.0000` | `0.1168` | `0.2833` | `0.3415` | `0.3508` |
| `USDJPY_DRB_OCO_6h` | `0.0626` | `1.0000` | `1.0000` | `0.1425` | `0.2651` | `0.2141` | `0.2646` |
| `NQ_MOM12` *(CFD)* | `0.1484` | `1.0000` | `1.0000` | `0.2720` | `0.2427` | `0.2046` | `0.2713` |
| `XAU_ATR_BO` | `0.2923` | `1.0000` | `1.0000` | `0.3820` | `0.6694` | `0.6448` | `0.0828` |
| `SP500_MOM12` *(CFD)* | `0.4924` | `1.0000` | `1.0000` | `0.5328` | `0.6783` | `0.6642` | `0.0547` |
| `Gold_Baseline_H1` | `0.3333` | `1.0000` | `1.0000` | `0.3986` | `0.6783` | `0.6642` | `0.0628` |
| `SP500_4H_FBR` | `0.2123` | `1.0000` | `1.0000` | `0.3392` | `0.9409` | `0.9541` | `0.0001` |

> **Econometric Takeaway:** Traditional independence-assuming `Bonferroni (0.0919)` and `Holm (0.0877)` over-penalize **`DAX_NoSL`** and **`NQ_IBS_SL_2xATR14`** because of the `42` heavily correlated Gold variants. Once Romano-Wolf StepM accounts for cross-strategy correlation and serial dependence across the real `66`-strategy panel, **`NQ_IBS_NoSL` (`0.0037 / 0.0010`)**, **`DAX_NoSL` (`0.0201 / 0.0206`)**, and **`NQ_IBS_SL_2xATR14` (`0.0482 / 0.0225`)** all clear `< 0.05`, while every Gold, USD/JPY, `MOM12`, and `4H FBR` candidate remains firmly non-significant (`0.20–0.95`).

### 4. Expanded Risk-Parity Portfolio (`DAX_NoSL + NQ_IBS_NoSL`, Daily Corr **`+0.12`**)

| Portfolio (`2016–2026`, `60d` Lagged Inv-Vol RP) | Net% | CAGR% | Sharpe | Sortino | Calmar | MaxDD% | Max UW | `Blk5 / Blk20 P95 DD` | Worst Day | Pos. Years |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `DAX_NoSL_Only` *(standalone)* | `+123.40%` | `7.44%` | `0.91` | `1.52` | `0.72` | `10.27%` | `351d` | `20.26%` / `19.22%` | `-4.70%` | `10/11` |
| **`DAX+NQ_IBS_NoSL_RP_1x`** | **`+160.28%`** | **`8.92%`** | **`1.29`** | **`2.29`** | **`1.27`** | **`7.00%`** | **`217d`** | **`12.93%` / `10.90%`** | **`-3.43%`** | **`11/11`** |
| `DAX+NQ_IBS_2xATR_RP_1x` | `+128.06%` | `7.64%` | `1.13` | `1.98` | `0.94` | `8.15%` | `342d` | `13.91%` / `12.19%` | `-3.42%` | `11/11` |
| `All_CFD_Surv(3)_RP_1x` *(DAX + 2 IBS)* | `+151.57%` | `8.59%` | `1.20` | `2.16` | `1.02` | `8.44%` | `267d` | `13.25%` / `11.24%` | `-3.00%` | `11/11` |
| `ETF_Overlay_4S_RP_1x` *(DAX+IBS+2 MOM12 ETF)* | `+177.13%` | `9.53%` | `1.17` | `1.88` | `0.95` | `10.06%` | `519d` | `16.06%` / `14.46%` | `-4.11%` | `10/11` |

### 5. Out-of-Asset IBS Validation (`SP500` & `DAX`, `M_panel = 70`)

Zero-parameter-change generalization of `NQ_IBS` (`entry < 0.10`, `exit > 0.50`, optional `2× Daily ATR(14)` `shift(1)` SL) to S&P 500 (`15:55 America/New_York`) and DAX (`17:25 Europe/Berlin`). Full report: [`reports/ibs_cross_asset_report.md`](reports/ibs_cross_asset_report.md).

| Strategy | N | WR% | PF | Net% | Sharpe | Pos. Yrs | `BE_Side` *(bps)* | `q_BH_r70` | `p_RW_5 / 20` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| **`NQ_IBS_NoSL`** *(Ref)* | `219` | `67.12%` | **`2.22`** | **`+176.55%`** | **`1.01`** | `10/11` | `23.28` | **`0.0030`** | **`0.0040 / 0.0010`** |
| `SP500_IBS_NoSL` | `212` | `66.04%` | `1.86` | `+83.26%` | `0.72` | `10/11` | `14.31` | `0.0265` | `0.0818 / 0.0724` |
| `SP500_IBS_SL_2xATR14` | `219` | `65.30%` | `1.54` | `+61.03%` | `0.60` | `9/11` | `10.89` | `0.0788` | `0.2424 / 0.2472` |
| `DAX_IBS_NoSL` | `200` | `59.00%` | `1.02` | `-0.14%` | `0.03` | `4/11` | `0.00` | `0.9308` | `0.9359 / 0.9420` |
| `DAX_IBS_SL_2xATR14` | `203` | `58.62%` | `0.95` | `-7.41%` | `-0.08` | `4/11` | `0.00` | `0.8386` | `0.9712 / 0.9734` |

- `SP500_IBS_NoSL` (`PF 1.86`, `+83.26%`, `10/11` yrs, `BE 14.31 bps/side`, `2.0x`: `PF 1.57`, `q_BH_r70 = 0.0265`, `p_RW = 0.0818 / 0.0724`) confirms US cash-close IBS persistence, but high `NQ↔SP500` correlation (`0.69` Full / `0.88` in `2022`) leaves `DAX+NQ_IBS_NoSL_RP_1x` (`Sharpe 1.29`, `MaxDD 7.02%`, `11/11` yrs) as the portfolio champion over flat (`1.17`) and grouped (`1.18`) 3-sleeve mixes.
- `DAX_IBS_NoSL` (`17:25 Europe/Berlin`: `PF 1.02`, `-0.14%`, `4/11` yrs, `p_raw = 0.9168`) and `DAX_IBS_SL_2xATR14` (`PF 0.95`, `-7.41%`) are refuted — IBS is a US-market anomaly rather than a universal European close effect.
- Under the real `T = 2,878 × M = 70` panel (`N_eff_PR = 5.11`, `WRC/SPA = 0.0040 / 0.0010`), **`NQ_IBS_NoSL`** (`0.0040 / 0.0010`) and **`DAX_NoSL`** (`0.0214 / 0.0222`) remain the only dual-block Romano-Wolf `< 0.05` winners.

### 6. Crisis-Alpha Audit: Donchian `50/20` L+S — CFD Swap Drag vs. Futures Diversification (`M_panel = 74`)

Zero-parameter-sweep Turtle System 2 test across `XAUUSD`, `USDJPY`, `DEUIDXEUR`, and `USATECHIDXUSD` (`16:00 Europe/Athens`, Bid `shift(2)` channels). Full report: [`reports/trend_crisis_alpha_report.md`](reports/trend_crisis_alpha_report.md).

- **Standalone CFD & `M = 74` Result:** All 4 pre-registered variants fail retail CFD viability (`CTA_4Asset_CFD`: `-15.88%`, `Sharpe -0.19`, `3/11` yrs, `>3877d unrec`) due to heavy overnight swap drag (`+94` to `+205 bps`/trade on Longs & `USDJPY` Shorts), and fail `M = 74` Romano-Wolf (`p_RW = 0.9927–0.9979`). Under `M = 74` (`N_eff_PR = 5.68`, `WRC/SPA = 0.0048 / 0.0011`), **`NQ_IBS_NoSL`** (`0.0048 / 0.0011`) and **`DAX_NoSL`** (`0.0238 / 0.0248`) remain the only dual-block `< 0.05` winners.

| Portfolio (`60d` Lagged RP, `1.0x`) | Net% | Sharpe | Calmar | MaxDD% | Worst Day | `Blk20 P95 DD` | Pos. Yrs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `DAX+NQ_IBS_NoSL_RP_1x` | `+164.93%` | `1.29` | `1.27` | `7.02%` | `-3.43%` | `10.67%` | `11/11` |
| `3Sleeve_DAX+NQ+CTA_CFD_RP_1x` | `+95.46%` | `1.26` | `1.33` | `4.56%` | `-1.91%` | `7.32%` | `11/11` |
| **`3Sleeve_DAX+NQ+CTA_Fut0Swap_RP_1x`** | **`+117.24%`** | **`1.46`** | **`1.70`** | **`4.14%`** | **`-1.87%`** | **`6.56%`** | **`11/11`** |

- **Crisis Correlation (`DAX↔CTA` / `NQ_IBS↔CTA`):** Full `−0.15 / −0.09`, **2020 COVID `−0.41 / −0.47`**, **2022 Bear `−0.27 / −0.26`**. *Deployment takeaway: on retail CFD / prop capital, `DAX+NQ_IBS` remains the champion; on zero-swap futures execution, adding the 3rd CTA sleeve materially improves risk-adjusted performance (`Sharpe 1.29 → 1.46`, `MaxDD 7.02% → 4.14%`).*

---

## Hybrid Engine Architecture & Benchmark

The simulation kernel accepts **only flat contiguous NumPy arrays (Bid + Ask OHLC) and cost scalars**, allowing `engine.simulator.run_simulation(..., backend="auto" | "cpp" | "numba" | "python")` to swap transparently between Python, Numba JIT, and a **zero-copy C++20 `pybind11` extension** (`engine._cpp_simulator`, GIL released, `MSVC 1950 /std:c++20 /O2 /fp:precise /W4`, no `/fp:fast` or `-ffast-math`). Hot-path optimizations (SWAR 16-bar flat scan, lazy day-end equity, padded MTM bounds, zero-copy `py::capsule` transfer) are documented in [`benchmarks/cpp_optimization_notes.md`](benchmarks/cpp_optimization_notes.md).

### 1. Single-Core Performance (`11,292,415` Real Bid+Ask M1 Bars)

| Engine | Time (`11.29M` Bars) | Throughput (`M bars/s`) | Speedup vs. Python | Speedup vs. Numba Warm | Cold Start (`DEUIDXEUR` 3.36M) |
| --- | --- | --- | --- | --- | --- |
| `Pure Python` *(200k-bar slice extrap.)* | `12,446.42 ms` | `0.91` | `1.00×` | `0.00×` | — |
| `Numba JIT (Cold)` | `2,908.92 ms` | `3.88` | `4.28×` | `0.02×` | `2,872.3 ms` |
| `Numba JIT (Warm, 5-run median)` | `47.66 ms` | `236.93` | `261.15×` | `1.00×` | — |
| **`C++20 pybind11` (Warm, 5-run median)** | **`9.10 ms`** | **`1,240.45`** | **`1,367.21×`** | **`5.24×`** | **`2.7 ms` (`1,066.6×` faster)** |

### 2. GIL-Free Multi-Core Batch Engine (`std::jthread`, `16` Logical Cores)

- **60-Variant M1 Parameter Sweep** (`XAUUSD` `3,866,454` bars × `60` = `231,987,240` bar-evaluations, lock-free `alignas(64)` output slots):

| Engine | Time (ms) | Throughput (`G bars/s`) | vs. Numba Seq | vs. C++20 `1T` |
| --- | --- | --- | --- | --- |
| `Numba JIT (Seq, 1T)` | `899.69` | `0.26` | `1.00×` | `0.14×` |
| `C++20 simulate_batch (1T)` | `127.96` | `1.81` | `7.03×` | `1.00×` |
| **`C++20 simulate_batch (jthread, 16T)`** | **`21.52`** | **`10.78`** | **`41.80×`** | **`5.95×`** |

- **10,000-Iteration Circular Block Bootstrap** (`block_size=5`, `T=2,817` real `XAUUSD` daily returns, deterministic per-iteration `SplitMix64` — `1T` vs `16T` bit-for-bit identical):

| Engine | Time (ms) | vs. NumPy Vec | vs. C++20 `1T` |
| --- | --- | --- | --- |
| `Python / NumPy (Vec)` | `880.89` | `1.00×` | `0.04×` |
| `C++20 block_bootstrap_batch (1T)` | `33.72` | `26.12×` | `1.00×` |
| **`C++20 block_bootstrap_batch (jthread, 16T)`** | **`6.60`** | **`133.44×`** | **`5.11×`** |

- **Numerical Parity & Tests:** **`65 / 65` `pytest` tests passing** (`0` warnings), covering exact side-aware Bid/Ask fills, OCO cancellation, SL-before-TP, SWAR `16`-bar & quiet-bar tail boundaries (`n ∈ {0,1,15,16,17,31,32,33}`), causal `merge_bid_ask_day` (no `ffill`/`bfill`), `Max Underwater Duration`, circular/moving `Block Bootstrap`, `PSR/DSR/BH-FDR/Holm/WRC/Hansen SPA/Romano-Wolf StepM/N_eff/Breakeven Slippage`, zero-look-ahead checks for all 9 strategies, `std::jthread` batch determinism, and **`atol=1e-12` numerical parity between C++20 and Numba across synthetic and real Bid+Ask M1 bars**.

### CI & Native C++20 Sanitizers

- GitHub Actions workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) is verified green on `main` (`40536f3`) — both `build-and-test` (`ubuntu-latest`, `windows-latest`) and `cpp-sanitizers` passed on GitHub Actions:
  1. `build-and-test`: `ubuntu-latest` + `windows-latest` matrix (Python `3.12`), builds `_cpp_simulator`, verifies `HAS_CPP_BACKEND == True`, and runs `pytest -v` (real Parquet tests skip cleanly via `pytest.mark.skipif` when `data/parquet/` is absent).
  2. `cpp-sanitizers`: `ubuntu-latest` compiles standalone [`cpp/tests/test_core_sanitizers.cpp`](cpp/tests/test_core_sanitizers.cpp) with `-Werror` under **ASan + UBSan** and **TSan** (verifying zero leaks, UB, or `std::jthread` data races).
- **Local Verification:** `cpp/tests/test_core_sanitizers.cpp` was compiled and passed locally under `MSVC 1950 /std:c++20 /O2 /fp:precise /W4 /WX` (`0` warnings).

---

## Visual Highlights

| Champion Risk-Parity Portfolio (`DAX + NQ_IBS`) | Correlation-Aware Multiple Testing (`M = 70`) & Out-of-Asset IBS |
| --- | --- |
| ![DAX + NQ IBS Portfolio Equity & DD](reports/dax_nq_ibs_portfolio_equity_dd.png) | ![Multiple Testing Step-Down M70 & Out-of-Asset IBS](reports/multiple_testing_stepdown_m70.png) |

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

# 3. Download 2016–2026 M1 UTC Parquet data with real Bid + Ask candles (resumable per month)
python data/fetch_dukascopy.py --symbols XAUUSD USDJPY DEUIDXEUR USATECHIDXUSD USA500IDXUSD --start 2016-01 --end 2026-11 --include-ask

# 4. Run full test suite (includes C++20 vs Numba 11.29M-bar atol=1e-12 parity)
python -m pytest -v

# 5. Reproduce Ask/spread audit, 60-variant MT audit, research reports, portfolio study, expansion study & benchmark
python research/ask_spread_audit.py
python research/multiple_testing_audit.py
python run_research.py --strategies all
python research/gold_deep_dive.py
python research/gold_m1_validation.py
python research/final_portfolio_study.py
python research/public_strategies_study.py
python research/ibs_cross_asset_study.py
python research/generate_expansion_charts.py
python research/trend_crisis_alpha_study.py
python benchmarks/bench_engines.py
```

### Repository Layout

```text
.github/        GitHub Actions CI matrix & native ASan/UBSan/TSan sanitizer workflow
cpp/            C++20 SWAR simulation kernel, std::jthread batch engine, pybind11 bindings & native tests
data/           Strict UTC Parquet loader & resumable Dukascopy Bid+Ask M1 fetcher
engine/         DST timezone utils, cost model, backend dispatcher & compiled _cpp_simulator
strategies/     Zero-look-ahead signal generators (TT, Channel BO, DRB OCO, IBS, ATR BO, MOM12, 4H FBR, Donchian 50/20 L+S)
analytics/      Metrics (incl. Max Underwater), Block Bootstrap MC, DSR/BH-FDR & portfolio
research/       Ask/spread audit, Gold deep dive, M1 validation, DAX tail-risk, portfolio & expansion studies
benchmarks/     Pure Python vs Numba vs C++20 single-core/batch benchmark & optimization notes
tests/          Synthetic unit tests, Bid/Ask TDD, batch determinism, look-ahead & 11.29M-bar parity tests
reports/        Generated Markdown reports & PNG charts
```
