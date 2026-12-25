# Final Portfolio Study: DAX Tail-Risk Audit & `DAX + Gold V3`

- **DAX (`DEUIDXEUR`):** `3,360,036` M1 bars (`2016-01-04 07:00:00+00:00 → 2026-11-30 23:59:00+00:00`)
- **Gold (`XAUUSD`):** `3,866,454` M1 bars (`2016-01-03 23:00:00+00:00 → 2026-11-30 23:59:00+00:00`)
- **USD/JPY (`USDJPY`):** `4,065,925` M1 bars (`2016-01-03 22:00:00+00:00 → 2026-11-30 23:59:00+00:00`)
- **Broker Server TZ:** `Europe/Athens` (EET/EEST, DST-aware)
- **Execution Rules:** Real Dukascopy Bid/Ask fills, zero look-ahead (`shift(1)` checked for `DAX_SL_2xATR14` & `Gold V3`), conservative intra-bar SL-before-TP.
- **Sub-Period Note:** `2022–2026 Sub-Period*` is **NOT a true out-of-sample holdout** — `Gold V3` rules and `DAX` catastrophic stop selection were evaluated across the full 2016–2026 dataset.
- **Selected DAX Catastrophic Stop (`DAX_BestSL`):** **`DAX_SL_2xATR14`** (highest Full Calmar among stop variants improving both `Bar_MTM_DD%` and `Worst_Trade%` vs `DAX_NoSL`).

## Executive Portfolio Decision

- **Baseline 3-Sleeve (`DAX + Gold H1 + USDJPY`, 1x RP):** Ret `64.48%`, Sharpe `1.15`, Calmar `1.02`, Bar MTM DD `4.36%`, Max UW `461d`, Prof Years `10/11`.
- **Final 2-Sleeve (`DAX_NoSL + Gold V3`, Bounded 20–80% 60d RP, 1x):** Ret **`84.05%`**, Sharpe **`1.24`**, Calmar **`1.04`**, Bar MTM DD **`5.41%`**, Max UW `374d`, Prof Years **`10/11`**.
- **Final 2-Sleeve Capped SL (`DAX_SL_2xATR14 + Gold V3`, Bounded 20–80% 60d RP, 1x):** Ret **`75.31%`**, Sharpe **`1.11`**, Calmar **`1.01`**, Bar MTM DD **`5.09%`**, Max UW `374d`, Prof Years **`9/11`**.

## 0. Multiple-Testing & Bonferroni Summary (Full `2016–2026`, `1.0x` Real Ask)

| Strategy | Trades | PF | Max_UW | t_stat | p_raw | N_family | p_bonf_family | N_repo | p_bonf_repo | Statistical_Classification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DAX_NoSL | 237 | 1.83 | 283d | 3.23 | 0.0014 | 13 | 0.0181 | 60 | 0.0835 | SURVIVES FAMILY BONFERRONI (FAILS REPO) |
| DAX_SL_2xATR14 | 237 | 1.68 | 283d | 2.81 | 0.0054 | 13 | 0.0698 | 60 | 0.3223 | BORDERLINE / FAILS BONFERRONI |
| Gold_Baseline_H1 | 900 | 1.08 | 3520d | 0.97 | 0.3333 | 42 | 1.0000 | 60 | 1.0000 | NOT SIGNIFICANT (p_raw > 0.05) |
| Gold_V1_M1_NoTP | 1101 | 1.16 | 1707d | 1.98 | 0.0478 | 42 | 1.0000 | 60 | 1.0000 | BORDERLINE / FAILS BONFERRONI |
| Gold_V3_M1_VolFilter | 733 | 1.23 | 1376d | 2.22 | 0.0270 | 42 | 1.0000 | 60 | 1.0000 | BORDERLINE / FAILS BONFERRONI |
| USDJPY_DRB_OCO_6h | 2771 | 1.10 | 1327d | 1.86 | 0.0626 | 5 | 0.3130 | 60 | 1.0000 | NOT SIGNIFICANT (p_raw > 0.05) |

### Variant Inventory

| Family | Strategy | Structural | Param_Grid | N_Total | Structural_Breakdown | Grid_Breakdown |
| --- | --- | --- | --- | --- | --- | --- |
| DAX | Turnaround Tuesday (DEUIDXEUR) | 5 | 8 | 13 | DAX_NoSL (sma=40), DAX_SL_3pct, DAX_SL_4pct, DAX_SL_5pct, DAX_SL_2xATR14 | run_research.py sma_days scan excluding center 40: {20,25,30,35,45,50,55,60} |
| GOLD | Channel Breakout (XAUUSD) | 20 | 22 | 42 | Baseline H1_close/trail_0.50% (All, Long-Only, Short-Only = 3) + gold_deep_dive Sec.2 remaining ablations (H1 be_lock/0.25%/0.15%/no_tp_0.50%; M1 be_lock/0.50%/0.25%/0.15%/no_tp_0.50%[V1] = 9) + gold_deep_dive Sec.3 hypotheses beyond H0 (H1_ATR, H2_VolRegime, H3a_24h, H3b_48h = 4) + gold_m1_validation Sec.1 beyond V1 (V2_Long, V1_Short, V3_VolFilter_All, V4_VolFilter_Long = 4) | run_research.py H1 lookback excl. 175: {100,125,150,200,225,250} (6) + gold_m1_validation V1 3x3 plateau excl. center (8) + gold_m1_validation V3 3x3 plateau excl. center (8) |
| USDJPY | Daily Range Breakout OCO (USDJPY) | 1 | 4 | 5 | DRB_OCO_6h | run_research.py range_hours scan excluding center 6: {4,5,7,8} |
| ALL_REPO | Total Unique Strategy Variants | 26 | 34 | 60 | Sum across DAX + GOLD + USDJPY (excludes cost-stress runs on fixed signals) | Non-center grid cells only (no double counting); +7 portfolio overlays noted separately |

## 1. DAX 40 (`Turnaround Tuesday`) Tail-Risk & Catastrophic Stop Audit

### 1.1 Sub-Period (`2016–2021`, `2022–2026*`) & Full Comparison (`1.0x` Cost)

| Variant | Split | Trades | WR% | PF | Total_Ret% | CAGR% | Sharpe | Calmar | Realized_DD% | Bar_MTM_DD% | Worst_Trade% | MAE_Worst% | CVaR_5% | Worst_Day_MTM% | Recovery_Days | Max_UW | MC_P95_DD% | t_stat | p_raw | p_bonf_fam | p_bonf_repo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DAX_NoSL | 2016-2021 Sub-Period | 126 | 64.29 | 1.66 | 45.23 | 6.30 | 0.74 | 0.47 | 8.08 | 13.32 | -5.20 | -5.58 | -3.23 | -5.60 | 49d | 242d | 19.21 | 1.83 | 0.07 | - | - |
| DAX_NoSL | 2022-2026 Sub-Period* | 111 | 63.96 | 2.05 | 61.07 | 9.94 | 1.25 | 1.12 | 6.55 | 8.89 | -3.68 | -5.75 | -2.87 | -5.19 | 42d | 283d | 14.29 | 2.91 | 0.00 | - | - |
| DAX_NoSL | Full (2016-2026) | 237 | 64.14 | 1.83 | 133.91 | 7.93 | 0.96 | 0.60 | 8.08 | 13.32 | -5.20 | -5.75 | -3.14 | -5.60 | 49d | 283d | 19.04 | 3.23 | 0.00 | 0.0181 | 0.0835 |
| DAX_SL_3pct | 2016-2021 Sub-Period | 126 | 62.70 | 1.34 | 25.09 | 3.74 | 0.47 | 0.27 | 11.96 | 13.75 | -3.05 | -3.61 | -3.04 | -3.05 | 546d | 543d | 26.85 | 1.09 | 0.28 | - | - |
| DAX_SL_3pct | 2022-2026 Sub-Period* | 111 | 63.96 | 1.93 | 56.44 | 9.30 | 1.17 | 1.12 | 6.42 | 8.33 | -3.05 | -3.19 | -3.04 | -3.48 | 42d | 283d | 15.87 | 2.67 | 0.01 | - | - |
| DAX_SL_3pct | Full (2016-2026) | 237 | 63.29 | 1.58 | 95.70 | 6.22 | 0.77 | 0.45 | 11.96 | 13.75 | -3.05 | -3.61 | -3.04 | -3.48 | 546d | 543d | 24.16 | 2.49 | 0.01 | 0.1760 | 0.8124 |
| DAX_SL_4pct | 2016-2021 Sub-Period | 126 | 63.49 | 1.44 | 31.90 | 4.64 | 0.58 | 0.32 | 13.22 | 14.58 | -4.04 | -4.21 | -3.72 | -4.04 | 62d | 256d | 25.30 | 1.33 | 0.18 | - | - |
| DAX_SL_4pct | 2022-2026 Sub-Period* | 111 | 63.96 | 1.82 | 51.29 | 8.58 | 1.05 | 0.85 | 7.45 | 10.08 | -4.05 | -4.11 | -3.64 | -4.05 | 83d | 283d | 18.01 | 2.38 | 0.02 | - | - |
| DAX_SL_4pct | Full (2016-2026) | 237 | 63.71 | 1.60 | 99.56 | 6.40 | 0.79 | 0.44 | 13.22 | 14.58 | -4.05 | -4.21 | -3.76 | -4.05 | 62d | 287d | 24.88 | 2.53 | 0.01 | 0.1550 | 0.7155 |
| DAX_SL_5pct | 2016-2021 Sub-Period | 126 | 63.49 | 1.53 | 37.67 | 5.38 | 0.64 | 0.39 | 12.56 | 13.93 | -5.04 | -5.17 | -3.61 | -5.04 | 55d | 242d | 22.43 | 1.54 | 0.13 | - | - |
| DAX_SL_5pct | 2022-2026 Sub-Period* | 111 | 63.96 | 1.85 | 52.59 | 8.76 | 1.07 | 0.86 | 7.85 | 10.16 | -5.05 | -5.16 | -3.57 | -5.05 | 48d | 283d | 18.02 | 2.43 | 0.02 | - | - |
| DAX_SL_5pct | Full (2016-2026) | 237 | 63.71 | 1.67 | 110.08 | 6.89 | 0.83 | 0.49 | 12.56 | 13.93 | -5.05 | -5.17 | -3.68 | -5.05 | 55d | 283d | 23.13 | 2.74 | 0.01 | 0.0872 | 0.4022 |
| DAX_SL_2xATR14 | 2016-2021 Sub-Period | 126 | 64.29 | 1.59 | 41.09 | 5.80 | 0.70 | 0.54 | 7.11 | 10.84 | -3.53 | -5.58 | -2.93 | -5.60 | 49d | 256d | 19.76 | 1.69 | 0.09 | - | - |
| DAX_SL_2xATR14 | 2022-2026 Sub-Period* | 111 | 63.96 | 1.79 | 50.30 | 8.43 | 1.05 | 0.92 | 6.82 | 9.16 | -5.08 | -5.16 | -3.43 | -5.08 | 42d | 283d | 18.11 | 2.35 | 0.02 | - | - |
| DAX_SL_2xATR14 | Full (2016-2026) | 237 | 64.14 | 1.68 | 112.06 | 6.98 | 0.85 | 0.64 | 7.11 | 10.84 | -5.08 | -5.58 | -3.21 | -5.60 | 49d | 283d | 21.68 | 2.81 | 0.01 | 0.0698 | 0.3223 |

### 1.2 Cost Stress (`1.0x`, `1.5x`, `2.0x`): `DAX_NoSL` vs. `DAX_SL_2xATR14`

| Variant | Split | Cost | Trades | WR% | PF | Total_Ret% | Sharpe | Realized_DD% | Bar_MTM_DD% | Prof_Years | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DAX_NoSL | Full | 1.0x | 237 | 64.14 | 1.83 | 133.91 | 0.96 | 8.08 | 13.32 | 10/11 | 3.23 | 0.0014 |
| DAX_NoSL | Full | 1.5x | 237 | 64.14 | 1.78 | 122.97 | 0.90 | 8.15 | 13.40 | 10/11 | 3.06 | 0.0025 |
| DAX_NoSL | Full | 2.0x | 237 | 62.87 | 1.72 | 112.54 | 0.85 | 8.22 | 13.48 | 10/11 | 2.89 | 0.0042 |
| DAX_NoSL | 2016-2021 | 1.0x | 126 | 64.29 | 1.66 | 45.23 | 0.74 | 8.08 | 13.32 | 5/6 | 1.83 | 0.0700 |
| DAX_NoSL | 2016-2021 | 1.5x | 126 | 64.29 | 1.61 | 41.37 | 0.69 | 8.15 | 13.40 | 5/6 | 1.70 | 0.0908 |
| DAX_NoSL | 2016-2021 | 2.0x | 126 | 62.70 | 1.56 | 37.61 | 0.64 | 8.22 | 13.48 | 5/6 | 1.58 | 0.1164 |
| DAX_NoSL | 2022-2026* | 1.0x | 111 | 63.96 | 2.05 | 61.07 | 1.25 | 6.55 | 8.89 | 5/5 | 2.91 | 0.0044 |
| DAX_NoSL | 2022-2026* | 1.5x | 111 | 63.96 | 1.99 | 57.72 | 1.20 | 6.58 | 8.93 | 5/5 | 2.79 | 0.0063 |
| DAX_NoSL | 2022-2026* | 2.0x | 111 | 63.06 | 1.93 | 54.45 | 1.14 | 6.62 | 8.97 | 5/5 | 2.66 | 0.0090 |
| DAX_SL_2xATR14 | Full | 1.0x | 237 | 64.14 | 1.68 | 112.06 | 0.85 | 7.11 | 10.84 | 10/11 | 2.81 | 0.0054 |
| DAX_SL_2xATR14 | Full | 1.5x | 237 | 64.14 | 1.63 | 102.25 | 0.80 | 7.30 | 11.11 | 10/11 | 2.64 | 0.0088 |
| DAX_SL_2xATR14 | Full | 2.0x | 237 | 62.87 | 1.58 | 92.89 | 0.75 | 7.99 | 12.26 | 10/11 | 2.48 | 0.0140 |
| DAX_SL_2xATR14 | 2016-2021 | 1.0x | 126 | 64.29 | 1.59 | 41.09 | 0.70 | 7.11 | 10.84 | 5/6 | 1.69 | 0.0926 |
| DAX_SL_2xATR14 | 2016-2021 | 1.5x | 126 | 64.29 | 1.54 | 37.36 | 0.65 | 7.30 | 11.11 | 5/6 | 1.57 | 0.1184 |
| DAX_SL_2xATR14 | 2016-2021 | 2.0x | 126 | 62.70 | 1.49 | 33.74 | 0.60 | 7.99 | 12.26 | 5/6 | 1.45 | 0.1496 |
| DAX_SL_2xATR14 | 2022-2026* | 1.0x | 111 | 63.96 | 1.79 | 50.30 | 1.05 | 6.82 | 9.16 | 5/5 | 2.35 | 0.0207 |
| DAX_SL_2xATR14 | 2022-2026* | 1.5x | 111 | 63.96 | 1.74 | 47.23 | 0.99 | 6.85 | 9.19 | 5/5 | 2.23 | 0.0276 |
| DAX_SL_2xATR14 | 2022-2026* | 2.0x | 111 | 63.06 | 1.70 | 44.23 | 0.94 | 6.88 | 9.22 | 5/5 | 2.12 | 0.0363 |

### 1.3 DAX Trade-Sequence Monte Carlo: IID vs. Circular Block (`b=5`, `b=10`)

| Variant | Observed_DD% | IID_P95% | IID_MedRet% | Blk5_P95% | Blk5_MedRet% | Blk10_P95% | Blk10_MedRet% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DAX_NoSL | 8.08 | 19.04 | 133.87 | 16.85 | 133.15 | 15.69 | 133.23 |
| DAX_SL_3pct | 11.96 | 24.16 | 93.23 | 20.69 | 96.56 | 19.67 | 95.36 |
| DAX_SL_4pct | 13.22 | 24.88 | 98.01 | 21.94 | 99.61 | 20.75 | 98.79 |
| DAX_SL_5pct | 12.56 | 23.13 | 110.09 | 20.66 | 109.81 | 18.63 | 108.52 |
| DAX_SL_2xATR14 | 7.11 | 21.68 | 108.32 | 17.60 | 110.18 | 16.69 | 110.76 |

![DAX Tail-Risk & Stop Comparison](dax_tail_risk_sl.png)

## 2. Final Portfolio Comparison (`DAX + Gold V3` vs. Baseline 3-Sleeve)

### 2.1 Daily Return Correlation (`DAX` vs. `Gold V3`)

| Period | Days | Corr_DAX_NoSL_vs_GoldV3 | Corr_DAX_SL_2xATR14_vs_GoldV3 |
| --- | --- | --- | --- |
| Full (2016-2026) | 2819 | -0.08 | -0.05 |
| 2016-2021 Sub-Period | 1549 | -0.14 | -0.14 |
| 2022-2026 Sub-Period* | 1270 | -0.00 | 0.04 |
| Crisis 2020 (COVID) | 259 | -0.30 | -0.31 |
| Crisis 2022 (Bear/Rates) | 258 | 0.15 | 0.16 |

### 2.2 Portfolio KPIs — Full Period (`2016–2026`, `1.0x` Cost)

| Portfolio | Split | Total_Ret% | CAGR% | Sharpe | Sortino | Calmar | Realized_DD% | Bar_MTM_DD% | Recovery_Days | Max_UW | Worst_Day_MTM% | CVaR_5% | Prof_Years |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline_3Sleeve_RP_1x | Full (2016-2026) | 64.48 | 4.45 | 1.15 | 2.05 | 1.02 | 4.08 | 4.36 | 343d | 461d | -3.07 | -0.44 | 10/11 |
| Baseline_3Sleeve_RP_VT10 | Full (2016-2026) | 235.50 | 11.18 | 1.13 | 1.94 | 0.93 | 11.08 | 12.05 | 446d | 446d | -8.28 | -1.15 | 10/11 |
| Final_2Sleeve_EqualWeight | Full (2016-2026) | 88.40 | 5.83 | 1.22 | 2.07 | 0.85 | 5.63 | 6.81 | 32d | 352d | -3.30 | -0.63 | 9/11 |
| Final_2Sleeve_RollingRP | Full (2016-2026) | 84.05 | 5.60 | 1.24 | 2.18 | 1.04 | 4.98 | 5.41 | 173d | 374d | -3.93 | -0.57 | 10/11 |
| Final_2Sleeve_RollingRP_VT10 | Full (2016-2026) | 325.57 | 13.82 | 1.29 | 2.29 | 1.12 | 9.93 | 12.31 | 172d | 426d | -11.78 | -1.34 | 10/11 |
| Final_2Sleeve_CappedSL_RP | Full (2016-2026) | 75.31 | 5.15 | 1.11 | 1.84 | 1.01 | 4.77 | 5.09 | 173d | 374d | -3.87 | -0.59 | 9/11 |
| Final_2Sleeve_CappedSL_RP_VT10 | Full (2016-2026) | 246.60 | 11.75 | 1.07 | 1.73 | 0.92 | 12.65 | 12.81 | 348d | 433d | -11.61 | -1.41 | 9/11 |

### 2.3 Portfolio KPIs — `2016–2021 Sub-Period` (`1.0x` Cost)

| Portfolio | Split | Total_Ret% | CAGR% | Sharpe | Sortino | Calmar | Realized_DD% | Bar_MTM_DD% | Recovery_Days | Max_UW | Worst_Day_MTM% | CVaR_5% | Prof_Years |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline_3Sleeve_RP_1x | 2016-2021 Sub-Period | 22.09 | 3.23 | 0.82 | 1.50 | 0.77 | 4.08 | 4.18 | 343d | 461d | -1.75 | -0.44 | 5/6 |
| Baseline_3Sleeve_RP_VT10 | 2016-2021 Sub-Period | 58.01 | 7.56 | 0.80 | 1.39 | 0.64 | 11.08 | 11.86 | 446d | 446d | -5.26 | -1.12 | 5/6 |
| Final_2Sleeve_EqualWeight | 2016-2021 Sub-Period | 28.52 | 4.17 | 0.89 | 1.48 | 0.61 | 5.63 | 6.81 | 32d | 352d | -3.01 | -0.64 | 4/6 |
| Final_2Sleeve_RollingRP | 2016-2021 Sub-Period | 26.14 | 3.85 | 0.89 | 1.47 | 0.71 | 4.98 | 5.41 | 173d | 374d | -2.26 | -0.58 | 5/6 |
| Final_2Sleeve_RollingRP_VT10 | 2016-2021 Sub-Period | 85.94 | 10.62 | 1.01 | 1.77 | 1.00 | 9.93 | 10.63 | 172d | 426d | -6.19 | -1.35 | 5/6 |
| Final_2Sleeve_CappedSL_RP | 2016-2021 Sub-Period | 24.63 | 3.65 | 0.84 | 1.39 | 0.72 | 4.77 | 5.09 | >106d (unrec) | 374d | -2.41 | -0.59 | 4/6 |
| Final_2Sleeve_CappedSL_RP_VT10 | 2016-2021 Sub-Period | 79.05 | 9.94 | 0.95 | 1.67 | 0.86 | 10.61 | 11.52 | 433d | 433d | -4.47 | -1.37 | 4/6 |

### 2.4 Portfolio KPIs — `2022–2026 Sub-Period*` (`1.0x` Cost, Not True OOS)

| Portfolio | Split | Total_Ret% | CAGR% | Sharpe | Sortino | Calmar | Realized_DD% | Bar_MTM_DD% | Recovery_Days | Max_UW | Worst_Day_MTM% | CVaR_5% | Prof_Years |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline_3Sleeve_RP_1x | 2022-2026 Sub-Period* | 34.91 | 5.99 | 1.60 | 2.74 | 1.37 | 4.01 | 4.36 | 321d | 321d | -3.07 | -0.44 | 5/5 |
| Baseline_3Sleeve_RP_VT10 | 2022-2026 Sub-Period* | 112.54 | 15.78 | 1.54 | 2.56 | 1.31 | 11.08 | 12.05 | 321d | 321d | -8.28 | -1.20 | 5/5 |
| Final_2Sleeve_EqualWeight | 2022-2026 Sub-Period* | 46.60 | 7.89 | 1.60 | 2.83 | 1.98 | 3.11 | 3.98 | 161d | 175d | -3.30 | -0.60 | 5/5 |
| Final_2Sleeve_RollingRP | 2022-2026 Sub-Period* | 45.53 | 7.73 | 1.64 | 3.07 | 1.89 | 2.62 | 4.09 | 183d | 183d | -3.93 | -0.56 | 5/5 |
| Final_2Sleeve_RollingRP_VT10 | 2022-2026 Sub-Period* | 128.28 | 17.80 | 1.62 | 2.87 | 1.45 | 5.82 | 12.31 | 182d | 174d | -11.78 | -1.34 | 5/5 |
| Final_2Sleeve_CappedSL_RP | 2022-2026 Sub-Period* | 40.03 | 6.91 | 1.39 | 2.30 | 1.48 | 4.50 | 4.66 | 173d | 183d | -3.87 | -0.60 | 5/5 |
| Final_2Sleeve_CappedSL_RP_VT10 | 2022-2026 Sub-Period* | 91.20 | 13.73 | 1.19 | 1.76 | 1.07 | 12.65 | 12.81 | 348d | 347d | -11.61 | -1.47 | 5/5 |

![Final Portfolio Equity & Drawdown](final_portfolio_equity_dd.png)

### 2.5 Yearly Performance: `Final_2Sleeve_RollingRP` (`DAX_NoSL + Gold V3`, 1x)

| Year | Port_Ret% | DAX_Ret% | GoldV3_Ret% | Port_MaxDD% | Avg_DAX_W% | Avg_Gold_W% |
| --- | --- | --- | --- | --- | --- | --- |
| 2016 | 11.63 | 13.68 | 4.15 | 2.06 | 39.99 | 60.01 |
| 2017 | -0.99 | 3.09 | -3.87 | 2.76 | 47.09 | 52.91 |
| 2018 | 0.93 | -3.05 | 2.81 | 2.89 | 32.29 | 67.71 |
| 2019 | 9.27 | 7.36 | 9.24 | 1.21 | 44.70 | 55.30 |
| 2020 | 2.05 | 11.93 | 1.93 | 4.98 | 36.18 | 63.82 |
| 2021 | 1.41 | 6.36 | -2.43 | 4.60 | 44.35 | 55.65 |
| 2022 | 1.90 | 9.03 | -1.30 | 2.35 | 29.15 | 70.85 |
| 2023 | 7.60 | 5.49 | 8.30 | 1.96 | 43.10 | 56.90 |
| 2024 | 6.96 | 4.29 | 4.42 | 2.62 | 50.86 | 49.14 |
| 2025 | 7.55 | 6.77 | 8.47 | 1.64 | 44.61 | 55.39 |
| 2026 | 15.68 | 25.77 | 8.93 | 2.23 | 48.55 | 51.45 |

### 2.6 Yearly Performance: `Final_2Sleeve_CappedSL_RP` (`DAX_SL_2xATR14 + Gold V3`, 1x)

| Year | Port_Ret% | DAX_Ret% | GoldV3_Ret% | Port_MaxDD% | Avg_DAX_W% | Avg_Gold_W% |
| --- | --- | --- | --- | --- | --- | --- |
| 2016 | 11.63 | 13.68 | 4.15 | 2.06 | 39.99 | 60.01 |
| 2017 | -0.99 | 3.09 | -3.87 | 2.76 | 47.09 | 52.91 |
| 2018 | -0.41 | -6.56 | 2.81 | 3.03 | 33.07 | 66.93 |
| 2019 | 8.16 | 5.00 | 9.24 | 1.79 | 44.17 | 55.83 |
| 2020 | 3.48 | 15.81 | 1.93 | 4.10 | 36.61 | 63.39 |
| 2021 | 1.18 | 5.95 | -2.43 | 4.77 | 44.33 | 55.67 |
| 2022 | 1.68 | 8.12 | -1.30 | 2.35 | 29.00 | 71.00 |
| 2023 | 6.42 | 3.24 | 8.30 | 2.34 | 43.20 | 56.80 |
| 2024 | 6.96 | 4.29 | 4.42 | 2.62 | 50.86 | 49.14 |
| 2025 | 4.22 | 1.89 | 8.47 | 4.34 | 41.58 | 58.42 |
| 2026 | 16.61 | 26.72 | 8.93 | 2.19 | 48.70 | 51.30 |

### 2.7 Portfolio Daily-Return Monte Carlo: IID vs. Circular Block (`b=5`, `b=20`)

| Portfolio | Resampling | Observed_DD% | Median_DD% | P95_DD% | Median_Ret% | Prob_Loss% |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline_3Sleeve_RP_1x | IID (b=1) | 4.08 | 5.54 | 9.13 | 65.38 | 0.10 |
| Baseline_3Sleeve_RP_1x | Block (b=5) | 4.08 | 5.20 | 8.29 | 63.79 | 0.00 |
| Baseline_3Sleeve_RP_1x | Block (b=20) | 4.08 | 4.84 | 7.43 | 64.38 | 0.00 |
| Final_2Sleeve_RollingRP | IID (b=1) | 4.98 | 6.13 | 9.69 | 82.53 | 0.00 |
| Final_2Sleeve_RollingRP | Block (b=5) | 4.98 | 6.19 | 9.67 | 82.37 | 0.00 |
| Final_2Sleeve_RollingRP | Block (b=20) | 4.98 | 5.74 | 9.29 | 83.30 | 0.00 |
| Final_2Sleeve_CappedSL_RP | IID (b=1) | 4.77 | 7.03 | 11.57 | 74.47 | 0.00 |
| Final_2Sleeve_CappedSL_RP | Block (b=5) | 4.77 | 7.08 | 11.48 | 73.71 | 0.00 |
| Final_2Sleeve_CappedSL_RP | Block (b=20) | 4.77 | 6.15 | 9.84 | 74.74 | 0.00 |
| Final_2Sleeve_RollingRP_VT10 | IID (b=1) | 9.93 | 13.74 | 21.13 | 319.55 | 0.00 |
| Final_2Sleeve_RollingRP_VT10 | Block (b=5) | 9.93 | 13.78 | 20.79 | 315.80 | 0.00 |
| Final_2Sleeve_RollingRP_VT10 | Block (b=20) | 9.93 | 12.54 | 20.30 | 320.02 | 0.00 |

![Final Portfolio Yearly Returns](final_portfolio_yearly.png)
