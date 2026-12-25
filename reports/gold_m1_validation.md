# Gold (`XAUUSD`) Stress-Test & Validation: `M1_close + no_tp_trail_0.50%`

- **Dataset:** `data/parquet/XAUUSD_M1.parquet` (`3,866,454` M1 bars, `2016-01-03 23:00:00+00:00` → `2026-11-30 23:59:00+00:00`, real Dukascopy Bid/Ask)
- **Broker Server TZ:** `Europe/Athens` (EET/EEST, DST-aware)
- **Engine:** Production `engine.simulator.run_simulation` (SL-before-TP, zero look-ahead checked for `V1` & `V3`)
- **Sub-Period Split:** `2016–2021 Sub-Period` (`< 2022-01-01 UTC`) | `2022–2026 Sub-Period*` (`>= 2022-01-01 UTC`) — *NOT a true out-of-sample holdout: `M1_close`, `no_tp`, and the ATR regime filter were selected after inspecting the full 2016–2026 dataset.*
- **Volatility Filter (`V3`, `V4`):** Strictly shifted completed H1 `ATR(24) > rolling 30d median(ATR(24))` (`shift(1)`)

## Executive Multiple-Testing Scorecard

_Operational gates: `Sub16_21` (`PF >= 1.05, Ret > 0`), `Sub22_26*` (`PF >= 1.15, Sharpe >= 0.50`), `Exec_Frontier` (`HS15 PF >= 1.05 & 1.5x PF >= 1.05`), `Plateau_3x3` (`>=7/9 PF > 1.05`, evaluated **separately** for V1 and V3), `Prop_Risk` (`Worst Daily MTM > -4.0% & MC IID P95 DD <= 25.0%`). `PASS` requires all operational gates AND `p_bonf_fam (N=42) <= 0.05`. Variants passing operational gates and `p_raw <= 0.05` but failing Bonferroni are honestly labeled `BORDERLINE / FAILS BONFERRONI`._

| Variant | Sub16_21_Edge | Sub22_26_Edge | p_raw | p_bonf_fam(N=42) | p_bonf_repo(N=60) | Exec_Frontier | Plateau_3x3 | Prop_Risk | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1_M1_NoTP_All | PASS | PASS | 0.0478 | 1.0000 | 1.0000 | PASS (HS15=1.12, 1.5x=1.08) | PASS (V1: 9/9) | PASS | BORDERLINE / FAILS BONFERRONI |
| V2_M1_NoTP_LongOnly | PASS | PASS | 0.0035 | 0.1483 | 0.2118 | N/A | N/A (All-side only) | PASS | BORDERLINE / FAILS BONFERRONI |
| V3_M1_NoTP_VolFilter_All | PASS | PASS | 0.0270 | 1.0000 | 1.0000 | PASS (HS15=1.18, 1.5x=1.13) | PASS (V3: 9/9) | PASS | BORDERLINE / FAILS BONFERRONI |
| V4_M1_NoTP_VolFilter_LongOnly | PASS | PASS | 0.0061 | 0.2552 | 0.3646 | N/A | N/A (All-side only) | PASS | BORDERLINE / FAILS BONFERRONI |

### Multiple-Testing Variant Inventory

| Family | Strategy | Structural | Param_Grid | N_Total | Structural_Breakdown | Grid_Breakdown |
| --- | --- | --- | --- | --- | --- | --- |
| DAX | Turnaround Tuesday (DEUIDXEUR) | 5 | 8 | 13 | DAX_NoSL (sma=40), DAX_SL_3pct, DAX_SL_4pct, DAX_SL_5pct, DAX_SL_2xATR14 | run_research.py sma_days scan excluding center 40: {20,25,30,35,45,50,55,60} |
| GOLD | Channel Breakout (XAUUSD) | 20 | 22 | 42 | Baseline H1_close/trail_0.50% (All, Long-Only, Short-Only = 3) + gold_deep_dive Sec.2 remaining ablations (H1 be_lock/0.25%/0.15%/no_tp_0.50%; M1 be_lock/0.50%/0.25%/0.15%/no_tp_0.50%[V1] = 9) + gold_deep_dive Sec.3 hypotheses beyond H0 (H1_ATR, H2_VolRegime, H3a_24h, H3b_48h = 4) + gold_m1_validation Sec.1 beyond V1 (V2_Long, V1_Short, V3_VolFilter_All, V4_VolFilter_Long = 4) | run_research.py H1 lookback excl. 175: {100,125,150,200,225,250} (6) + gold_m1_validation V1 3x3 plateau excl. center (8) + gold_m1_validation V3 3x3 plateau excl. center (8) |
| USDJPY | Daily Range Breakout OCO (USDJPY) | 1 | 4 | 5 | DRB_OCO_6h | run_research.py range_hours scan excluding center 6: {4,5,7,8} |
| ALL_REPO | Total Unique Strategy Variants | 26 | 34 | 60 | Sum across DAX + GOLD + USDJPY (excludes cost-stress runs on fixed signals) | Non-center grid cells only (no double counting); +7 portfolio overlays noted separately |

## 1. Sub-Period (`2016–2021` vs. `2022–2026*`) vs. Full (`2016–2026`) (`1.0x` Real Ask)

| Variant | Split | Trades | WR% | PF | Total_Ret% | CAGR% | Sharpe | Calmar | MaxDD% | Max_UW | Prof_Years | Avg_bps | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1_M1_NoTP_All | 2016-2021 Sub-Period | 518 | 50.58 | 1.09 | 12.02 | 1.86 | 0.34 | 0.19 | 10.06 | >666d (unrec) | 5/6 | 2.43 | 0.80 | 0.4257 |
| V1_M1_NoTP_All | 2022-2026 Sub-Period* | 584 | 52.74 | 1.23 | 36.25 | 6.33 | 0.94 | 0.44 | 14.39 | 801d | 4/5 | 5.52 | 1.97 | 0.0491 |
| V1_M1_NoTP_All | Full (2016-2026) | 1101 | 51.77 | 1.16 | 52.89 | 3.87 | 0.63 | 0.24 | 16.01 | 1707d | 9/11 | 4.09 | 1.98 | 0.0478 |
| V2_M1_NoTP_LongOnly | 2016-2021 Sub-Period | 282 | 52.13 | 1.20 | 14.59 | 2.24 | 0.50 | 0.21 | 10.75 | >666d (unrec) | 3/6 | 5.08 | 1.19 | 0.2357 |
| V2_M1_NoTP_LongOnly | 2022-2026 Sub-Period* | 331 | 55.89 | 1.49 | 44.10 | 7.53 | 1.37 | 0.69 | 10.85 | 618d | 4/5 | 11.30 | 2.88 | 0.0043 |
| V2_M1_NoTP_LongOnly | Full (2016-2026) | 612 | 54.25 | 1.35 | 65.41 | 4.60 | 0.92 | 0.29 | 15.97 | 1527d | 7/11 | 8.48 | 2.93 | 0.0035 |
| V3_M1_NoTP_VolFilter_All | 2016-2021 Sub-Period | 341 | 52.20 | 1.14 | 11.82 | 1.84 | 0.40 | 0.17 | 10.97 | 937d | 4/6 | 3.50 | 0.97 | 0.3337 |
| V3_M1_NoTP_VolFilter_All | 2022-2026 Sub-Period* | 392 | 54.59 | 1.32 | 31.89 | 5.65 | 1.01 | 0.75 | 7.55 | 578d | 4/5 | 7.29 | 2.11 | 0.0351 |
| V3_M1_NoTP_VolFilter_All | Full (2016-2026) | 733 | 53.48 | 1.23 | 47.48 | 3.54 | 0.69 | 0.32 | 10.97 | 1376d | 8/11 | 5.53 | 2.22 | 0.0270 |
| V4_M1_NoTP_VolFilter_LongOnly | 2016-2021 Sub-Period | 184 | 54.89 | 1.33 | 14.87 | 2.28 | 0.59 | 0.24 | 9.52 | >666d (unrec) | 3/6 | 7.77 | 1.54 | 0.1264 |
| V4_M1_NoTP_VolFilter_LongOnly | 2022-2026 Sub-Period* | 228 | 56.14 | 1.49 | 28.05 | 5.03 | 1.12 | 0.97 | 5.20 | 569d | 4/5 | 11.11 | 2.31 | 0.0217 |
| V4_M1_NoTP_VolFilter_LongOnly | Full (2016-2026) | 412 | 55.58 | 1.42 | 47.08 | 3.51 | 0.85 | 0.37 | 9.52 | 1461d | 7/11 | 9.62 | 2.76 | 0.0061 |

### 1.1 `V1_M1_NoTP_All` Long vs. Short Decomposition (`1.0x` Full)

| Variant | Split | Trades | WR% | PF | Total_Ret% | CAGR% | Sharpe | Calmar | MaxDD% | Max_UW | Prof_Years | Avg_bps | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1_All | Full (2016-2026) | 1101 | 51.77 | 1.16 | 52.89 | 3.87 | 0.63 | 0.24 | 16.01 | 1707d | 9/11 | 4.09 | 1.98 | 0.0478 |
| V1_Long-Only | Full (2016-2026) | 612 | 54.25 | 1.35 | 65.41 | 4.60 | 0.92 | 0.29 | 15.97 | 1527d | 7/11 | 8.48 | 2.93 | 0.0035 |
| V1_Short-Only | Full (2016-2026) | 489 | 48.67 | 0.95 | -7.57 | -0.70 | -0.16 | -0.05 | 13.43 | 2073d | 5/11 | -1.41 | -0.49 | 0.6268 |

### 1.2 `V1_M1_NoTP_All` Yearly Performance (`2016–2026`, `1.0x` Cost)

| Year | Return% | Trades | WR% | PF | MaxDD% | Long_Ret% | Short_Ret% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2016 | 2.97 | 103 | 54.37 | 1.13 | 3.18 | 8.58 | -5.16 |
| 2017 | -0.06 | 76 | 50.00 | 0.85 | 4.87 | -0.03 | -0.03 |
| 2018 | 1.04 | 60 | 55.00 | 1.28 | 4.20 | -0.31 | 1.36 |
| 2019 | 3.88 | 69 | 52.17 | 1.25 | 5.13 | 7.76 | -3.60 |
| 2020 | 3.50 | 118 | 46.61 | 1.11 | 8.29 | -1.76 | 5.35 |
| 2021 | 0.19 | 91 | 47.25 | 1.00 | 6.82 | 0.03 | 0.17 |
| 2022 | -7.28 | 111 | 46.85 | 0.77 | 9.76 | -5.90 | -1.47 |
| 2023 | 6.99 | 91 | 58.24 | 1.36 | 5.08 | 9.81 | -2.57 |
| 2024 | 9.79 | 90 | 54.44 | 1.46 | 4.33 | 12.59 | -2.49 |
| 2025 | 17.12 | 125 | 59.20 | 1.60 | 5.00 | 16.55 | 0.49 |
| 2026 | 7.00 | 167 | 48.50 | 1.16 | 11.07 | 6.46 | 0.51 |

![Equity & Drawdown Sub-Periods](gold_m1_equity_is_oos.png)

## 2. Execution Frontier (Breakout Slippage & Cost Stress)

### 2.1 Full Period (`2016–2026`)

| Variant | Split | Scenario | Trades | WR% | PF | Total_Ret% | CAGR% | Sharpe | MaxDD% | Prof_Years | Avg_bps | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1_M1_NoTP_All | Full | 0.0x | 1106 | 54.61 | 1.38 | 149.96 | 8.54 | 1.31 | 11.04 | 10/11 | 8.53 | 4.08 | 0.0000 |
| V1_M1_NoTP_All | Full | 1.0x | 1101 | 51.77 | 1.16 | 52.89 | 3.87 | 0.63 | 16.01 | 9/11 | 4.09 | 1.98 | 0.0478 |
| V1_M1_NoTP_All | Full | HighSlip_15 | 1101 | 50.68 | 1.12 | 36.13 | 2.80 | 0.47 | 18.89 | 8/11 | 3.03 | 1.47 | 0.1418 |
| V1_M1_NoTP_All | Full | HighSlip_25 | 1101 | 49.41 | 1.08 | 21.21 | 1.74 | 0.30 | 21.66 | 6/11 | 1.98 | 0.96 | 0.3378 |
| V1_M1_NoTP_All | Full | 1.5x | 1102 | 49.91 | 1.08 | 21.23 | 1.74 | 0.30 | 22.24 | 6/11 | 1.98 | 0.96 | 0.3365 |
| V1_M1_NoTP_All | Full | 2.0x | 1095 | 48.31 | 1.01 | 0.99 | 0.09 | 0.05 | 26.91 | 5/11 | 0.32 | 0.16 | 0.8763 |
| V3_M1_NoTP_VolFilter_All | Full | 0.0x | 736 | 56.66 | 1.46 | 105.16 | 6.64 | 1.23 | 7.52 | 10/11 | 10.00 | 3.96 | 0.0001 |
| V3_M1_NoTP_VolFilter_All | Full | 1.0x | 733 | 53.48 | 1.23 | 47.48 | 3.54 | 0.69 | 10.97 | 8/11 | 5.53 | 2.22 | 0.0270 |
| V3_M1_NoTP_VolFilter_All | Full | HighSlip_15 | 733 | 52.39 | 1.18 | 36.68 | 2.83 | 0.56 | 12.00 | 8/11 | 4.49 | 1.80 | 0.0724 |
| V3_M1_NoTP_VolFilter_All | Full | HighSlip_25 | 733 | 51.16 | 1.14 | 26.68 | 2.14 | 0.43 | 13.87 | 8/11 | 3.45 | 1.38 | 0.1670 |
| V3_M1_NoTP_VolFilter_All | Full | 1.5x | 735 | 51.84 | 1.13 | 24.99 | 2.02 | 0.41 | 15.19 | 7/11 | 3.26 | 1.31 | 0.1911 |
| V3_M1_NoTP_VolFilter_All | Full | 2.0x | 732 | 49.73 | 1.06 | 9.83 | 0.84 | 0.19 | 17.87 | 7/11 | 1.51 | 0.60 | 0.5470 |

### 2.2 `2016–2021 Sub-Period`

| Variant | Split | Scenario | Trades | WR% | PF | Total_Ret% | CAGR% | Sharpe | MaxDD% | Prof_Years | Avg_bps | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1_M1_NoTP_All | 2016-2021 | 0.0x | 522 | 54.41 | 1.34 | 48.19 | 6.61 | 1.09 | 6.83 | 6/6 | 7.79 | 2.49 | 0.0132 |
| V1_M1_NoTP_All | 2016-2021 | 1.0x | 518 | 50.58 | 1.09 | 12.02 | 1.86 | 0.34 | 10.06 | 5/6 | 2.43 | 0.80 | 0.4257 |
| V1_M1_NoTP_All | 2016-2021 | HighSlip_15 | 518 | 49.23 | 1.04 | 4.25 | 0.68 | 0.14 | 11.34 | 4/6 | 1.04 | 0.34 | 0.7327 |
| V1_M1_NoTP_All | 2016-2021 | HighSlip_25 | 518 | 47.88 | 0.99 | -2.99 | -0.49 | -0.05 | 12.60 | 2/6 | -0.35 | -0.11 | 0.9095 |
| V1_M1_NoTP_All | 2016-2021 | 1.5x | 519 | 48.36 | 0.99 | -2.61 | -0.43 | -0.04 | 14.18 | 2/6 | -0.27 | -0.09 | 0.9289 |
| V1_M1_NoTP_All | 2016-2021 | 2.0x | 512 | 46.88 | 0.94 | -9.82 | -1.67 | -0.25 | 15.12 | 1/6 | -1.78 | -0.58 | 0.5640 |
| V3_M1_NoTP_VolFilter_All | 2016-2021 | 0.0x | 344 | 56.40 | 1.40 | 34.28 | 4.92 | 0.98 | 7.52 | 5/6 | 8.80 | 2.38 | 0.0179 |
| V3_M1_NoTP_VolFilter_All | 2016-2021 | 1.0x | 341 | 52.20 | 1.14 | 11.82 | 1.84 | 0.40 | 10.97 | 4/6 | 3.50 | 0.97 | 0.3337 |
| V3_M1_NoTP_VolFilter_All | 2016-2021 | HighSlip_15 | 341 | 51.03 | 1.08 | 6.68 | 1.06 | 0.24 | 11.76 | 4/6 | 2.12 | 0.59 | 0.5581 |
| V3_M1_NoTP_VolFilter_All | 2016-2021 | HighSlip_25 | 341 | 49.56 | 1.03 | 1.78 | 0.29 | 0.08 | 12.54 | 4/6 | 0.74 | 0.20 | 0.8382 |
| V3_M1_NoTP_VolFilter_All | 2016-2021 | 1.5x | 341 | 50.73 | 1.03 | 2.00 | 0.32 | 0.09 | 14.01 | 3/6 | 0.80 | 0.22 | 0.8252 |
| V3_M1_NoTP_VolFilter_All | 2016-2021 | 2.0x | 338 | 47.93 | 0.97 | -3.79 | -0.63 | -0.10 | 13.78 | 3/6 | -0.92 | -0.25 | 0.8026 |

### 2.3 `2022–2026 Sub-Period*` (Not True OOS)

| Variant | Split | Scenario | Trades | WR% | PF | Total_Ret% | CAGR% | Sharpe | MaxDD% | Prof_Years | Avg_bps | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1_M1_NoTP_All | 2022-2026* | 0.0x | 585 | 54.70 | 1.40 | 68.43 | 10.91 | 1.55 | 11.04 | 4/5 | 9.14 | 3.26 | 0.0012 |
| V1_M1_NoTP_All | 2022-2026* | 1.0x | 584 | 52.74 | 1.23 | 36.25 | 6.33 | 0.94 | 14.39 | 4/5 | 5.52 | 1.97 | 0.0491 |
| V1_M1_NoTP_All | 2022-2026* | HighSlip_15 | 584 | 51.88 | 1.19 | 30.34 | 5.40 | 0.81 | 15.47 | 4/5 | 4.77 | 1.70 | 0.0895 |
| V1_M1_NoTP_All | 2022-2026* | HighSlip_25 | 584 | 50.68 | 1.16 | 24.69 | 4.48 | 0.68 | 16.55 | 4/5 | 4.01 | 1.43 | 0.1533 |
| V1_M1_NoTP_All | 2022-2026* | 1.5x | 584 | 51.20 | 1.16 | 24.24 | 4.41 | 0.67 | 15.46 | 4/5 | 3.94 | 1.42 | 0.1576 |
| V1_M1_NoTP_All | 2022-2026* | 2.0x | 584 | 49.49 | 1.08 | 11.75 | 2.23 | 0.36 | 18.23 | 4/5 | 2.13 | 0.76 | 0.4447 |
| V3_M1_NoTP_VolFilter_All | 2022-2026* | 0.0x | 392 | 56.89 | 1.51 | 52.78 | 8.78 | 1.51 | 6.35 | 5/5 | 11.05 | 3.20 | 0.0015 |
| V3_M1_NoTP_VolFilter_All | 2022-2026* | 1.0x | 392 | 54.59 | 1.32 | 31.89 | 5.65 | 1.01 | 7.55 | 4/5 | 7.29 | 2.11 | 0.0351 |
| V3_M1_NoTP_VolFilter_All | 2022-2026* | HighSlip_15 | 392 | 53.57 | 1.28 | 28.12 | 5.04 | 0.91 | 7.66 | 4/5 | 6.55 | 1.90 | 0.0582 |
| V3_M1_NoTP_VolFilter_All | 2022-2026* | HighSlip_25 | 392 | 52.55 | 1.24 | 24.46 | 4.44 | 0.81 | 7.78 | 4/5 | 5.81 | 1.69 | 0.0927 |
| V3_M1_NoTP_VolFilter_All | 2022-2026* | 1.5x | 394 | 52.79 | 1.23 | 22.54 | 4.12 | 0.75 | 7.87 | 4/5 | 5.39 | 1.57 | 0.1161 |
| V3_M1_NoTP_VolFilter_All | 2022-2026* | 2.0x | 394 | 51.27 | 1.14 | 14.16 | 2.66 | 0.50 | 9.19 | 4/5 | 3.59 | 1.05 | 0.2957 |

![Execution Slippage Frontier](gold_m1_slippage_frontier.png)

## 3. Separate `3×3` Plateau Checks (`1.0x` Real Ask, Full `2016–2026`)

### 3.1 `V1_M1_NoTP_All` (Unfiltered M1 Core) — Profit Factor & Sharpe

| Lookback (PF) | 0.40% | 0.50% | 0.60% |
| --- | --- | --- | --- |
| 125h | 1.09 | 1.09 | 1.12 |
| 175h | 1.16 | 1.16 | 1.19 |
| 225h | 1.21 | 1.23 | 1.22 |

| Lookback (Sharpe) | 0.40% | 0.50% | 0.60% |
| --- | --- | --- | --- |
| 125h | 0.42 | 0.40 | 0.49 |
| 175h | 0.65 | 0.63 | 0.68 |
| 225h | 0.81 | 0.81 | 0.72 |

| Lookback_h | SL_Trail% | Trades | WR% | PF | Total_Ret% | Sharpe | MaxDD% | Max_UW | Prof_Years | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 125 | 0.40% | 1617 | 50.03 | 1.09 | 30.92 | 0.42 | 14.28 | 1775d | 7/11 | 1.36 | 0.1744 |
| 125 | 0.50% | 1328 | 50.53 | 1.09 | 33.00 | 0.40 | 18.44 | 1768d | 7/11 | 1.28 | 0.2017 |
| 125 | 0.60% | 1115 | 50.31 | 1.12 | 46.72 | 0.49 | 14.59 | 1204d | 8/11 | 1.54 | 0.1250 |
| 175 | 0.40% | 1349 | 51.30 | 1.16 | 48.77 | 0.65 | 13.14 | 1749d | 10/11 | 2.09 | 0.0364 |
| 175 | 0.50% | 1101 | 51.77 | 1.16 | 52.89 | 0.63 | 16.01 | 1707d | 9/11 | 1.98 | 0.0478 |
| 175 | 0.60% | 920 | 51.41 | 1.19 | 63.62 | 0.68 | 13.57 | 1315d | 10/11 | 2.08 | 0.0378 |
| 225 | 0.40% | 1185 | 52.15 | 1.21 | 59.31 | 0.81 | 11.96 | 1312d | 10/11 | 2.59 | 0.0098 |
| 225 | 0.50% | 967 | 52.43 | 1.23 | 66.57 | 0.81 | 11.42 | 845d | 10/11 | 2.50 | 0.0127 |
| 225 | 0.60% | 814 | 51.47 | 1.22 | 65.45 | 0.72 | 12.53 | 833d | 9/11 | 2.22 | 0.0264 |

### 3.2 `V3_M1_NoTP_VolFilter_All` (Causal `H1 ATR(24) > 30d med` Active) — Profit Factor & Sharpe

| Lookback (PF) | 0.40% | 0.50% | 0.60% |
| --- | --- | --- | --- |
| 125h | 1.08 | 1.10 | 1.08 |
| 175h | 1.18 | 1.23 | 1.17 |
| 225h | 1.22 | 1.24 | 1.18 |

| Lookback (Sharpe) | 0.40% | 0.50% | 0.60% |
| --- | --- | --- | --- |
| 125h | 0.29 | 0.34 | 0.26 |
| 175h | 0.60 | 0.69 | 0.51 |
| 225h | 0.69 | 0.70 | 0.51 |

| Lookback_h | SL_Trail% | Trades | WR% | PF | Total_Ret% | Sharpe | MaxDD% | Max_UW | Prof_Years | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 125 | 0.40% | 1026 | 50.29 | 1.08 | 15.89 | 0.29 | 13.39 | 2055d | 7/11 | 0.96 | 0.3386 |
| 125 | 0.50% | 860 | 51.05 | 1.10 | 21.10 | 0.34 | 13.35 | 2019d | 6/11 | 1.08 | 0.2818 |
| 125 | 0.60% | 743 | 49.93 | 1.08 | 16.89 | 0.26 | 13.79 | 2051d | 7/11 | 0.83 | 0.4081 |
| 175 | 0.40% | 885 | 51.98 | 1.18 | 35.65 | 0.60 | 11.59 | 1873d | 7/11 | 1.98 | 0.0476 |
| 175 | 0.50% | 733 | 53.48 | 1.23 | 47.48 | 0.69 | 10.97 | 1376d | 8/11 | 2.22 | 0.0270 |
| 175 | 0.60% | 635 | 52.13 | 1.17 | 34.92 | 0.51 | 11.38 | 1873d | 8/11 | 1.59 | 0.1115 |
| 225 | 0.40% | 797 | 52.20 | 1.22 | 39.43 | 0.69 | 10.59 | 1729d | 8/11 | 2.27 | 0.0236 |
| 225 | 0.50% | 667 | 52.77 | 1.24 | 44.40 | 0.70 | 8.97 | 1124d | 8/11 | 2.19 | 0.0287 |
| 225 | 0.60% | 578 | 51.21 | 1.18 | 34.10 | 0.51 | 11.73 | 1533d | 8/11 | 1.61 | 0.1079 |

## 4. Tail Risk, Max Underwater & Block Bootstrap (`1.0x` Full, 1,000 Iters)

| Variant | Worst_Trade% | CVaR_5% | Max_Lose_Streak | Worst_Day_EOD% | Worst_Day_MTM% | Worst_Day_Date | MaxDD% | Recovery | Max_UW | MC_IID_P95% | MC_Blk5_P95% | MC_Blk10_P95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1_M1_NoTP_All | -1.09 | -0.60 | 8 | -2.92 | -3.16 | 20200324 | 16.01 | 1707d | 1707d | 22.71 | 22.83 | 25.07 |
| V2_M1_NoTP_LongOnly | -1.09 | -0.63 | 8 | -2.92 | -3.16 | 20200324 | 15.97 | 1527d | 1527d | 14.17 | 14.48 | 16.83 |
| V3_M1_NoTP_VolFilter_All | -1.09 | -0.61 | 8 | -2.92 | -3.16 | 20200324 | 10.97 | 1376d | 1376d | 17.27 | 17.14 | 18.35 |
| V4_M1_NoTP_VolFilter_LongOnly | -1.09 | -0.64 | 8 | -2.92 | -3.16 | 20200324 | 9.52 | 1461d | 1461d | 11.81 | 11.20 | 13.01 |

### 4.1 Monte Carlo Trade-Sequence Resampling: IID vs. Circular Block (`b=5`, `b=10`)

| Variant | Observed_DD% | IID_MedDD% | IID_P95% | IID_MedRet% | Blk5_MedDD% | Blk5_P95% | Blk5_MedRet% | Blk10_MedDD% | Blk10_P95% | Blk10_MedRet% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1_M1_NoTP_All | 15.25 | 13.50 | 22.71 | 51.57 | 13.29 | 22.83 | 51.19 | 14.15 | 25.07 | 49.55 |
| V2_M1_NoTP_LongOnly | 15.19 | 8.20 | 14.17 | 64.91 | 8.65 | 14.48 | 67.40 | 9.72 | 16.83 | 64.83 |
| V3_M1_NoTP_VolFilter_All | 10.47 | 10.05 | 17.27 | 46.43 | 9.95 | 17.14 | 46.54 | 10.54 | 18.35 | 46.83 |
| V4_M1_NoTP_VolFilter_LongOnly | 8.82 | 6.85 | 11.81 | 45.59 | 6.51 | 11.20 | 46.93 | 7.16 | 13.01 | 46.95 |
