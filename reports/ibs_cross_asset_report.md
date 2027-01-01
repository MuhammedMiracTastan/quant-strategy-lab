# IBS Out-of-Asset Validation — `SP500_IBS` & `DAX_IBS` (2016–2026, `M = 70`)

- **Branch:** `feat/ibs-out-of-asset-validation` (uncommitted pending review; `README.md` untouched)
- **Engine:** Production C++20 side-aware kernel (`HAS_CPP_BACKEND = True`), zero-look-ahead Bid-side signals, `Europe/Athens` rollover/swap clock, `runtime = 126.0s`.
- **Zero Parameter Changes:** Frozen IBS thresholds (`entry < 0.10`, `exit > 0.50`, `[close - 5m, close]` window, next-bar execution, optional `2.0 * daily ATR(14)` `shift(1)` SL). No regime/day/volatility filters added.
- **Pre-Registered New Variants (`N_repo: 66 → 70`):** `SP500_IBS_NoSL` / `SP500_IBS_SL_2xATR14` (`USA500IDXUSD`, `15:55 America/New_York`) and `DAX_IBS_NoSL` / `DAX_IBS_SL_2xATR14` (`DEUIDXEUR`, `17:25 Europe/Berlin`).
- **IBS Survivors Passing Both Romano-Wolf (`p_RW_blk5 < 0.05` & `p_RW_blk20 < 0.05`):** `['NQ_IBS_NoSL']`.

---

## 0. Session Close Bar Coverage Audit (Zero `ffill`/`bfill`)

| Symbol | Session_Close | Period | Weekdays | Covered_Win | Coverage% | Exact_Bar | Next_Same_Day | Skipped | Sample_Skipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DEUIDXEUR | 17:25 Europe/Berlin | 2016–2017 | 510 | 510 | 100.00 | 510 | 510 | 0 | — |
| DEUIDXEUR | 17:25 Europe/Berlin | 2018–2026 | 2296 | 2294 | 99.91 | 2292 | 2294 | 2 | 20230602, 20261201 |
| DEUIDXEUR | 17:25 Europe/Berlin | All (2016–2026) | 2806 | 2804 | 99.93 | 2802 | 2804 | 2 | 20230602, 20261201 |
| USA500IDXUSD | 15:55 America/New_York | 2016–2017 | 515 | 500 | 97.09 | 499 | 500 | 15 | 20160118, 20160215, 20160530, 20160704 |
| USA500IDXUSD | 15:55 America/New_York | 2018–2026 | 2315 | 2221 | 95.94 | 2220 | 2221 | 94 | 20180115, 20180219, 20180528, 20180703 |
| USA500IDXUSD | 15:55 America/New_York | All (2016–2026) | 2830 | 2721 | 96.15 | 2719 | 2721 | 109 | 20160118, 20160215, 20160530, 20160704 |
| USATECHIDXUSD | 15:55 America/New_York | 2016–2017 | 515 | 500 | 97.09 | 500 | 500 | 15 | 20160118, 20160215, 20160530, 20160704 |
| USATECHIDXUSD | 15:55 America/New_York | 2018–2026 | 2315 | 2220 | 95.90 | 2220 | 2220 | 95 | 20180115, 20180202, 20180219, 20180528 |
| USATECHIDXUSD | 15:55 America/New_York | All (2016–2026) | 2830 | 2720 | 96.11 | 2720 | 2720 | 110 | 20160118, 20160215, 20160530, 20160704 |

---

## 1. Standalone Out-of-Asset Performance, Sub-Period Stability & Cost Stress

### 1A. Full-Sample `1.0x` Real Ask Summary (with Breakeven Slippage & C++20 10k Circular Block Bootstrap)

| Variant | N | WR% | PF | Net% | CAGR% | Sharpe | Bar_MTM_DD% | Max_UW | Pos_Yrs | BE_Side_bps | BE_RT_bps | Blk5_P95_DD% | Blk5_PLoss% | Blk20_P95_DD% | Blk20_PLoss% | p_raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NQ_IBS_NoSL (Ref) | 219 | 67.12 | 2.22 | 176.55 | 9.52 | 1.01 | 15.86 | 525d | 10/11 | 23.28 | 46.55 | 21.09 | 0.00 | 18.00 | 0.00 | 0.0000 |
| SP500_IBS_NoSL | 212 | 66.04 | 1.86 | 83.26 | 5.57 | 0.72 | 17.09 | 497d | 10/11 | 14.31 | 28.61 | 21.55 | 0.59 | 21.15 | 0.66 | 0.0035 |
| SP500_IBS_SL_2xATR14 | 219 | 65.30 | 1.54 | 61.03 | 4.35 | 0.60 | 15.33 | 881d | 9/11 | 10.89 | 21.78 | 23.47 | 1.92 | 23.10 | 2.01 | 0.0259 |
| DAX_IBS_NoSL | 200 | 59.00 | 1.02 | -0.14 | -0.01 | 0.03 | 19.50 | >3689d (unrec) | 4/11 | 0.00 | 0.00 | 37.34 | 48.07 | 37.84 | 47.80 | 0.9168 |
| DAX_IBS_SL_2xATR14 | 203 | 58.62 | 0.95 | -7.41 | -0.69 | -0.08 | 23.73 | >3689d (unrec) | 4/11 | 0.00 | 0.00 | 39.61 | 62.94 | 41.06 | 61.97 | 0.8027 |

### 1B. Cost Stress (`0.0x / 1.0x / 1.5x / 2.0x` Real Ask)

| Variant | Mult | N | WR% | PF | Net% | CAGR% | Sharpe | Bar_MTM_DD% | Max_UW | Avg_bps | Pos_Yrs | p_raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NQ_IBS_NoSL (Ref) | 0.0x | 219 | 68.95 | 2.52 | 225.22 | 11.12 | 1.16 | 15.66 | 516d | 55.41 | 10/11 | 0.0000 |
| NQ_IBS_NoSL (Ref) | 1.0x | 219 | 67.12 | 2.22 | 176.55 | 9.52 | 1.01 | 15.86 | 525d | 48.00 | 10/11 | 0.0000 |
| NQ_IBS_NoSL (Ref) | 1.5x | 219 | 66.21 | 2.08 | 155.01 | 8.73 | 0.93 | 15.96 | 525d | 44.29 | 9/11 | 0.0002 |
| NQ_IBS_NoSL (Ref) | 2.0x | 219 | 65.75 | 1.95 | 135.13 | 7.95 | 0.86 | 16.06 | 539d | 40.59 | 9/11 | 0.0006 |
| SP500_IBS_NoSL | 0.0x | 212 | 71.70 | 2.20 | 116.80 | 7.16 | 0.91 | 16.48 | 475d | 37.62 | 10/11 | 0.0002 |
| SP500_IBS_NoSL | 1.0x | 212 | 66.04 | 1.86 | 83.26 | 5.57 | 0.72 | 17.09 | 497d | 29.68 | 10/11 | 0.0035 |
| SP500_IBS_NoSL | 1.5x | 212 | 66.04 | 1.71 | 68.49 | 4.78 | 0.63 | 17.41 | 537d | 25.72 | 10/11 | 0.0115 |
| SP500_IBS_NoSL | 2.0x | 212 | 64.15 | 1.57 | 54.89 | 3.99 | 0.53 | 17.73 | 800d | 21.75 | 8/11 | 0.0330 |
| SP500_IBS_SL_2xATR14 | 0.0x | 219 | 71.23 | 1.76 | 89.27 | 5.87 | 0.80 | 14.74 | 515d | 30.30 | 10/11 | 0.0032 |
| SP500_IBS_SL_2xATR14 | 1.0x | 219 | 65.30 | 1.54 | 61.03 | 4.35 | 0.60 | 15.33 | 881d | 22.91 | 9/11 | 0.0259 |
| SP500_IBS_SL_2xATR14 | 1.5x | 219 | 65.30 | 1.44 | 48.52 | 3.60 | 0.51 | 15.63 | 1245d | 19.22 | 7/11 | 0.0619 |
| SP500_IBS_SL_2xATR14 | 2.0x | 219 | 63.47 | 1.34 | 36.99 | 2.85 | 0.41 | 16.25 | 1281d | 15.53 | 6/11 | 0.1320 |
| DAX_IBS_NoSL | 0.0x | 200 | 61.00 | 1.14 | 12.60 | 1.07 | 0.19 | 16.51 | 1433d | 7.14 | 7/11 | 0.5152 |
| DAX_IBS_NoSL | 1.0x | 200 | 59.00 | 1.02 | -0.14 | -0.01 | 0.03 | 19.50 | >3689d (unrec) | 1.16 | 4/11 | 0.9168 |
| DAX_IBS_NoSL | 1.5x | 200 | 56.50 | 0.97 | -5.96 | -0.55 | -0.05 | 22.25 | >3689d (unrec) | -1.84 | 4/11 | 0.8686 |
| DAX_IBS_NoSL | 2.0x | 200 | 56.00 | 0.92 | -11.45 | -1.09 | -0.13 | 25.22 | >3689d (unrec) | -4.83 | 3/11 | 0.6651 |
| DAX_IBS_SL_2xATR14 | 0.0x | 203 | 60.59 | 1.05 | 3.77 | 0.33 | 0.08 | 21.20 | >1901d (unrec) | 2.96 | 6/11 | 0.7798 |
| DAX_IBS_SL_2xATR14 | 1.0x | 203 | 58.62 | 0.95 | -7.41 | -0.69 | -0.08 | 23.73 | >3689d (unrec) | -2.65 | 4/11 | 0.8027 |
| DAX_IBS_SL_2xATR14 | 1.5x | 203 | 56.16 | 0.91 | -12.55 | -1.20 | -0.16 | 26.67 | >3689d (unrec) | -5.46 | 4/11 | 0.6081 |
| DAX_IBS_SL_2xATR14 | 2.0x | 203 | 55.67 | 0.86 | -17.40 | -1.70 | -0.24 | 29.52 | >3689d (unrec) | -8.26 | 4/11 | 0.4387 |

### 1C. Sub-Period Stability Check (`2016–2021` vs `2022–2026*`, Not Blind OOS, `1.0x` Real Ask)

| Variant | Split | N | WR% | PF | Net% | CAGR% | Sharpe | Bar_MTM_DD% | Max_UW | Avg_bps | Pos_Yrs | p_raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NQ_IBS_NoSL (Ref) | 2016–2021 Sub-Period | 102 | 72.55 | 3.43 | 80.74 | 10.11 | 1.31 | 8.24 | 246d | 59.16 | 6/6 | 0.0000 |
| NQ_IBS_NoSL (Ref) | 2022–2026 Sub-Period* | 117 | 61.54 | 1.71 | 51.79 | 8.64 | 0.78 | 15.86 | 525d | 37.58 | 4/5 | 0.0369 |
| NQ_IBS_NoSL (Ref) | Full (2016–2026) | 219 | 67.12 | 2.22 | 176.55 | 9.52 | 1.01 | 15.86 | 525d | 48.00 | 10/11 | 0.0000 |
| SP500_IBS_NoSL | 2016–2021 Sub-Period | 109 | 62.39 | 2.07 | 36.73 | 5.22 | 0.68 | 13.09 | 428d | 29.68 | 6/6 | 0.0266 |
| SP500_IBS_NoSL | 2022–2026 Sub-Period* | 103 | 69.90 | 1.71 | 34.03 | 5.99 | 0.77 | 17.09 | 497d | 29.69 | 4/5 | 0.0552 |
| SP500_IBS_NoSL | Full (2016–2026) | 212 | 66.04 | 1.86 | 83.26 | 5.57 | 0.72 | 17.09 | 497d | 29.68 | 10/11 | 0.0035 |
| SP500_IBS_SL_2xATR14 | 2016–2021 Sub-Period | 108 | 61.11 | 1.52 | 21.86 | 3.27 | 0.47 | 13.03 | 881d | 19.30 | 5/6 | 0.1586 |
| SP500_IBS_SL_2xATR14 | 2022–2026 Sub-Period* | 111 | 69.37 | 1.56 | 32.14 | 5.69 | 0.77 | 15.33 | 546d | 26.43 | 4/5 | 0.0862 |
| SP500_IBS_SL_2xATR14 | Full (2016–2026) | 219 | 65.30 | 1.54 | 61.03 | 4.35 | 0.60 | 15.33 | 881d | 22.91 | 9/11 | 0.0259 |
| DAX_IBS_NoSL | 2016–2021 Sub-Period | 92 | 59.78 | 1.16 | 6.36 | 1.02 | 0.18 | 13.88 | >1893d (unrec) | 8.08 | 2/6 | 0.6416 |
| DAX_IBS_NoSL | 2022–2026 Sub-Period* | 108 | 58.33 | 0.92 | -6.11 | -1.25 | -0.15 | 18.02 | >1763d (unrec) | -4.75 | 2/5 | 0.7390 |
| DAX_IBS_NoSL | Full (2016–2026) | 200 | 59.00 | 1.02 | -0.14 | -0.01 | 0.03 | 19.50 | >3689d (unrec) | 1.16 | 4/11 | 0.9168 |
| DAX_IBS_SL_2xATR14 | 2016–2021 Sub-Period | 92 | 59.78 | 1.11 | 4.52 | 0.73 | 0.15 | 13.98 | >1893d (unrec) | 5.97 | 3/6 | 0.7093 |
| DAX_IBS_SL_2xATR14 | 2022–2026 Sub-Period* | 111 | 57.66 | 0.84 | -11.42 | -2.38 | -0.33 | 19.83 | >1763d (unrec) | -9.80 | 1/5 | 0.4918 |
| DAX_IBS_SL_2xATR14 | Full (2016–2026) | 203 | 58.62 | 0.95 | -7.41 | -0.69 | -0.08 | 23.73 | >3689d (unrec) | -2.65 | 4/11 | 0.8027 |

_*`2022–2026 Sub-Period*` is a Sub-Period Stability Check (Not Blind OOS)._

---

## 2. Tail-Risk & Volatility Regime Diagnostics (Strictly Observational — No Filters)

### 2A. `SP500_IBS_NoSL` — Worst 5 Trades & Gap Decomposition (`America/New_York`)

| Rank | Entry_Local | Exit_Local | Days_Held | Net_Ret% | Gross_Ret% | CFD_Gap% | Active_Sess% | MAE% | ATR14_Prev% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2020-02-25 15:56 | 2020-02-28 15:56 | 3.00 | -6.51 | -6.39 | -0.33 | -6.06 | -8.82 | 1.11 |
| 2 | 2025-04-03 15:56 | 2025-04-07 15:58 | 4.00 | -6.44 | -6.39 | -2.92 | -3.47 | -11.08 | 1.77 |
| 3 | 2022-06-09 15:56 | 2022-06-15 15:56 | 6.00 | -5.78 | -5.68 | -0.61 | -5.07 | -7.86 | 1.94 |
| 4 | 2022-01-18 15:56 | 2022-01-24 15:56 | 6.00 | -3.85 | -3.71 | +0.02 | -3.74 | -7.68 | 1.29 |
| 5 | 2018-02-02 15:56 | 2018-02-06 15:56 | 4.00 | -2.73 | -2.67 | -1.97 | -0.70 | -6.78 | 0.92 |

### 2B. `SP500_IBS_NoSL` — Causal `Daily ATR(14)% [t-1]` Terciles

| Tercile | Range | N | WR% | PF | Avg_bps | Net% | Worst_Trade% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Low Vol | <= 0.85% | 70 | 58.57 | 1.29 | 7.57 | +5.22 | -2.51 |
| Mid Vol | (0.85%, 1.46%] | 70 | 68.57 | 1.31 | 11.84 | +7.99 | -6.51 |
| High Vol | > 1.46% | 70 | 70.00 | 2.66 | 68.08 | +58.61 | -6.44 |

### 2C. `DAX_IBS_NoSL` — Worst 5 Trades & Gap Decomposition (`Europe/Berlin`)

| Rank | Entry_Local | Exit_Local | Days_Held | Net_Ret% | Gross_Ret% | CFD_Gap% | Active_Sess% | MAE% | ATR14_Prev% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2020-02-20 17:26 | 2020-02-26 17:26 | 6.00 | -7.09 | -7.01 | -0.67 | -6.34 | -9.93 | 1.26 |
| 2 | 2022-06-09 17:26 | 2022-06-15 17:26 | 6.00 | -5.12 | -5.05 | -0.14 | -4.91 | -6.97 | 1.67 |
| 3 | 2020-10-26 17:26 | 2020-10-29 17:26 | 3.00 | -5.02 | -4.93 | -0.26 | -4.67 | -6.02 | 1.78 |
| 4 | 2026-11-16 17:26 | 2026-11-23 17:26 | 7.00 | -4.90 | -4.77 | +1.26 | -6.04 | -7.87 | 1.78 |
| 5 | 2018-12-04 17:26 | 2018-12-11 17:26 | 7.00 | -4.71 | -4.58 | -0.78 | -3.80 | -6.67 | 1.74 |

### 2D. `DAX_IBS_NoSL` — Causal `Daily ATR(14)% [t-1]` Terciles

| Tercile | Range | N | WR% | PF | Avg_bps | Net% | Worst_Trade% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Low Vol | <= 1.17% | 66 | 57.58 | 1.01 | 0.52 | -0.06 | -3.06 |
| Mid Vol | (1.17%, 1.63%] | 65 | 63.08 | 1.08 | 3.52 | +1.59 | -7.09 |
| High Vol | > 1.63% | 66 | 59.09 | 1.04 | 3.20 | +0.79 | -5.12 |

---

## 3. Correlation-Aware Multiple Testing (`M_panel = 70 = 66 + 4`, `B = 10,000`, `seed = 42`)

- **Panel:** `T = 2,878 × M = 70` real Dukascopy daily returns (`0.0` on non-trading days, zero synthetic data).
- **Empirical Sharpe Variance & Expected Max (`N = 70`):** `Var_SR_Daily = 0.000393`, `SR_0_Daily = 0.0476` (`Ann ≈ 0.76`).
- **Effective Independent Trials (`N_eff`):** Participation Ratio **`N_eff_PR = 5.11`**, Nyholt **`N_eff_Nyholt = 57.31`**, Gao (99.5%) **`N_eff_Gao995 = 50`**.

### 3A. Global White's Reality Check & Hansen's SPA (`M_panel = 70`)

| Block_Size | M_Panel | T_Days | Best_Strategy | T_Stat_Max | p_WRC | p_SPA_Lower | p_SPA_Cons | p_SPA_Upper | SPA_Elim_Junk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 70 | 2878 | NQ_IBS_NoSL | 3.780 | 0.0040 | 0.0040 | 0.0040 | 0.0040 | 0 |
| 20 | 70 | 2878 | NQ_IBS_NoSL | 4.213 | 0.0010 | 0.0010 | 0.0010 | 0.0010 | 0 |

### 3B. Individual Comparison (`M_panel = 70`, plus within-family `N_ibs = 6` / `N_dax = 13` reference)

| Strategy | Sharpe | p_raw | p_bonf_r70 | p_holm_r70 | q_BH_r70 | p_RW_blk5 | p_RW_blk20 | DSR_r70 | p_bonf_fam | DSR_fam |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NQ_IBS_NoSL | 1.00 | 0.0000 | 0.0030 | 0.0030 | 0.0030 | 0.0040 | 0.0010 | 0.8057 | 0.0003 | 0.9357 |
| DAX_NoSL | 0.94 | 0.0014 | 0.0974 | 0.0932 | 0.0212 | 0.0214 | 0.0222 | 0.7510 | 0.0181 | 0.9982 |
| SP500_IBS_NoSL | 0.71 | 0.0035 | 0.2437 | 0.2193 | 0.0265 | 0.0818 | 0.0724 | 0.4415 | 0.0209 | 0.6948 |
| DAX_IBS_NoSL | 0.03 | 0.9168 | 1.0000 | 1.0000 | 0.9308 | 0.9359 | 0.9420 | 0.0072 | 1.0000 | 0.0340 |
| NQ_IBS_SL_2xATR14 | 0.80 | 0.0022 | 0.1557 | 0.1446 | 0.0243 | 0.0513 | 0.0245 | 0.5682 | 0.0133 | 0.7959 |
| SP500_IBS_SL_2xATR14 | 0.60 | 0.0259 | 1.0000 | 1.0000 | 0.0788 | 0.2424 | 0.2472 | 0.2816 | 0.1556 | 0.5386 |
| DAX_IBS_SL_2xATR14 | -0.08 | 0.8027 | 1.0000 | 1.0000 | 0.8386 | 0.9712 | 0.9734 | 0.0024 | 1.0000 | 0.0141 |

---

## 4. Daily Correlation Matrix & Extended Risk-Parity Portfolios (`60d` Lagged Inv-Vol, `1.0x`)

### 4A. Daily Return Correlation Matrices

**Full 11Y (`2016–2026`):**

| Strategy | DAX_NoSL | NQ_IBS_NoSL | SP500_IBS_NoSL | DAX_IBS_NoSL |
| --- | --- | --- | --- | --- |
| DAX_NoSL | 1.00 | 0.12 | 0.21 | 0.16 |
| NQ_IBS_NoSL | 0.12 | 1.00 | 0.69 | 0.17 |
| SP500_IBS_NoSL | 0.21 | 0.69 | 1.00 | 0.17 |
| DAX_IBS_NoSL | 0.16 | 0.17 | 0.17 | 1.00 |

**2020 (COVID):**

| Strategy | DAX_NoSL | NQ_IBS_NoSL | SP500_IBS_NoSL | DAX_IBS_NoSL |
| --- | --- | --- | --- | --- |
| DAX_NoSL | 1.00 | 0.14 | 0.37 | 0.14 |
| NQ_IBS_NoSL | 0.14 | 1.00 | 0.52 | 0.02 |
| SP500_IBS_NoSL | 0.37 | 0.52 | 1.00 | 0.00 |
| DAX_IBS_NoSL | 0.14 | 0.02 | 0.00 | 1.00 |

**2022 (Bear/Rates):**

| Strategy | DAX_NoSL | NQ_IBS_NoSL | SP500_IBS_NoSL | DAX_IBS_NoSL |
| --- | --- | --- | --- | --- |
| DAX_NoSL | 1.00 | 0.14 | 0.08 | 0.22 |
| NQ_IBS_NoSL | 0.14 | 1.00 | 0.88 | 0.25 |
| SP500_IBS_NoSL | 0.08 | 0.88 | 1.00 | 0.25 |
| DAX_IBS_NoSL | 0.22 | 0.25 | 0.25 | 1.00 |

### 4B. Risk-Parity Portfolios (`shift(1)`, Zero Look-Ahead, `1.0x` Natural Scale)

- **`All_IBS_Survivors+DAX_RP_1x` sleeves (`p_RW_blk5 < 0.05` & `p_RW_blk20 < 0.05`):** `['DAX_NoSL', 'NQ_IBS_NoSL']`.
- **`DAX+(NQ+SP500_IBS)_GroupedRP_1x` construction:** Level 1 combines `NQ_IBS_NoSL` + `SP500_IBS_NoSL` via `60d` lagged inv-vol RP into `US_IBS_Sleeve`; Level 2 combines `DAX_NoSL` + `US_IBS_Sleeve` via `60d` lagged inv-vol RP.

| Portfolio | Split | Net% | CAGR% | Sharpe | Sortino | Calmar | MaxDD% | Max_UW | Blk5_P95_DD% | Blk20_P95_DD% | Worst_Day% | Pos_Yrs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DAX+NQ_IBS_NoSL_RP_1x | Full (2016–2026) | 164.93 | 8.91 | 1.29 | 2.30 | 1.27 | 7.02 | 217d | 12.45 | 10.67 | -3.43 | 11/11 |
| DAX+SP500_IBS_NoSL_RP_1x | Full (2016–2026) | 104.21 | 6.45 | 1.00 | 1.77 | 0.64 | 10.06 | 473d | 14.68 | 15.59 | -3.97 | 10/11 |
| DAX+NQ_IBS+SP500_IBS_FlatRP_1x | Full (2016–2026) | 129.71 | 7.55 | 1.17 | 2.14 | 0.74 | 10.25 | 252d | 11.95 | 11.84 | -3.08 | 11/11 |
| DAX+(NQ+SP500_IBS)_GroupedRP_1x | Full (2016–2026) | 128.24 | 7.49 | 1.18 | 2.14 | 0.85 | 8.79 | 235d | 11.14 | 11.39 | -3.12 | 11/11 |
| All_IBS_Survivors+DAX_RP_1x | Full (2016–2026) | 164.93 | 8.91 | 1.29 | 2.30 | 1.27 | 7.02 | 217d | 12.45 | 10.67 | -3.43 | 11/11 |
| DAX+NQ_IBS_NoSL_RP_1x | 2016–2021 Sub-Period | 76.72 | 9.50 | 1.43 | 3.05 | 2.09 | 4.56 | 183d | 8.19 | 6.89 | -1.83 | 6/6 |
| DAX+SP500_IBS_NoSL_RP_1x | 2016–2021 Sub-Period | 39.67 | 5.47 | 0.81 | 1.48 | 0.60 | 9.19 | 473d | 14.77 | 14.48 | -3.97 | 5/6 |
| DAX+NQ_IBS+SP500_IBS_FlatRP_1x | 2016–2021 Sub-Period | 59.00 | 7.67 | 1.21 | 2.55 | 1.80 | 4.25 | 147d | 7.89 | 6.89 | -3.08 | 6/6 |
| DAX+(NQ+SP500_IBS)_GroupedRP_1x | 2016–2021 Sub-Period | 56.03 | 7.35 | 1.15 | 2.34 | 1.51 | 4.86 | 190d | 8.72 | 8.05 | -3.12 | 6/6 |
| All_IBS_Survivors+DAX_RP_1x | 2016–2021 Sub-Period | 76.72 | 9.50 | 1.43 | 3.05 | 2.09 | 4.56 | 183d | 8.19 | 6.89 | -1.83 | 6/6 |
| DAX+NQ_IBS_NoSL_RP_1x | 2022–2026 Sub-Period* | 49.58 | 8.14 | 1.13 | 1.76 | 1.16 | 7.02 | 217d | 13.90 | 12.42 | -3.59 | 5/5 |
| DAX+SP500_IBS_NoSL_RP_1x | 2022–2026 Sub-Period* | 45.47 | 7.55 | 1.27 | 2.11 | 0.75 | 10.06 | 235d | 11.35 | 11.99 | -2.32 | 5/5 |
| DAX+NQ_IBS+SP500_IBS_FlatRP_1x | 2022–2026 Sub-Period* | 44.31 | 7.39 | 1.11 | 1.82 | 0.72 | 10.25 | 252d | 13.25 | 12.99 | -2.85 | 5/5 |
| DAX+(NQ+SP500_IBS)_GroupedRP_1x | 2022–2026 Sub-Period* | 45.91 | 7.62 | 1.21 | 1.96 | 0.87 | 8.79 | 235d | 11.91 | 11.77 | -2.81 | 5/5 |
| All_IBS_Survivors+DAX_RP_1x | 2022–2026 Sub-Period* | 49.58 | 8.14 | 1.13 | 1.76 | 1.16 | 7.02 | 217d | 13.90 | 12.42 | -3.59 | 5/5 |
