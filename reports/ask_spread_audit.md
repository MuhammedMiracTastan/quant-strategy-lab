# Real Dukascopy Ask Data Integrity & Yearly Median Spread Audit

- **Source:** Dukascopy M1 `BID` + `ASK` candles (`jetta.dukascopy.com`), merged strictly causally (no `ffill`/`bfill`).
- **Missing Ask Imputation:** `Bid + default_spread` (instrument default from `engine/costs.py`).
- **Crossed Quote Definition:** Any bar with `ask_open < open`, `ask_high < high`, `ask_low < low`, or `ask_close < close`. Raw values preserved in Parquet; runtime clamps `Ask_m = Bid + m * max(Ask - Bid, 0)`.
- **Rollover Window:** `Europe/Athens` `23:45–01:15` inclusive (EET/EEST, DST-aware).
- **Spread Metric:** Close-of-bar spread `ask_close - close`, reported in both instrument points (`sp_price / point_size`) and bps (`sp_price / close * 10,000`). Years grouped by UTC year.

## 1. Ask Integrity & Crossed-Quote Summary

| Symbol | Total_Bars | Missing_Ask_Bars | Missing_Ask_Pct | Missing_Ask_Days | Crossed_Any_Bars | Crossed_Any_Pct | Crossed_Open | Crossed_High | Crossed_Low | Crossed_Close | Default_Spread_Pts | Default_Spread_Price |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DEUIDXEUR | 3,360,036 | 0 | 0.0000% | 0 | 0 | 0.0000% | 0 | 0 | 0 | 0 | 15.0 | 1.50 |
| XAUUSD | 3,866,454 | 0 | 0.0000% | 0 | 0 | 0.0000% | 0 | 0 | 0 | 0 | 25.0 | 0.25 |
| USDJPY | 4,065,925 | 0 | 0.0000% | 0 | 0 | 0.0000% | 0 | 0 | 0 | 0 | 8.0 | 0.01 |

## 2. DEUIDXEUR Yearly Median Spread (`point_size=0.1`, `default=15.0 pts`)

| Year | Bars | Rollover_Bars | All_Med_Pts | All_Med_bps | ExclRoll_Med_Pts | ExclRoll_Med_bps | Rollover_Med_Pts | Rollover_Med_bps | Default_Pts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2016 | 214,627 | 0 | 10.9 | 1.08 | 10.9 | 1.08 | - | - | 15.0 |
| 2017 | 212,205 | 0 | 9.4 | 0.77 | 9.4 | 0.77 | - | - | 15.0 |
| 2018 | 281,752 | 2,379 | 20.4 | 1.57 | 20.4 | 1.56 | 60.4 | 4.89 | 15.0 |
| 2019 | 325,952 | 3,378 | 21.8 | 1.78 | 21.8 | 1.77 | 61.8 | 5.12 | 15.0 |
| 2020 | 339,627 | 3,888 | 26.4 | 2.07 | 26.3 | 2.06 | 74.2 | 5.76 | 15.0 |
| 2021 | 334,408 | 3,799 | 26.3 | 1.69 | 26.3 | 1.69 | 74.4 | 4.81 | 15.0 |
| 2022 | 338,649 | 3,962 | 26.3 | 1.87 | 26.3 | 1.86 | 74.4 | 5.34 | 15.0 |
| 2023 | 331,987 | 3,753 | 26.3 | 1.66 | 26.3 | 1.66 | 74.4 | 4.73 | 15.0 |
| 2024 | 332,995 | 3,149 | 26.2 | 1.41 | 26.2 | 1.40 | 74.4 | 4.03 | 15.0 |
| 2025 | 335,723 | 3,339 | 26.3 | 1.11 | 26.3 | 1.11 | 74.4 | 3.14 | 15.0 |
| 2026 | 312,111 | 3,677 | 23.1 | 0.89 | 21.1 | 0.85 | 73.2 | 2.94 | 15.0 |
| ALL | 3,360,036 | 31,324 | 21.8 | 1.37 | 21.8 | 1.34 | 74.1 | 4.76 | 15.0 |

## 2. XAUUSD Yearly Median Spread (`point_size=0.01`, `default=25.0 pts`)

| Year | Bars | Rollover_Bars | All_Med_Pts | All_Med_bps | ExclRoll_Med_Pts | ExclRoll_Med_bps | Rollover_Med_Pts | Rollover_Med_bps | Default_Pts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2016 | 354,364 | 8,512 | 30.4 | 2.44 | 30.3 | 2.43 | 43.2 | 3.48 | 25.0 |
| 2017 | 352,788 | 8,363 | 24.1 | 1.92 | 24.1 | 1.92 | 31.8 | 2.53 | 25.0 |
| 2018 | 353,923 | 8,450 | 23.9 | 1.87 | 23.8 | 1.87 | 29.2 | 2.31 | 25.0 |
| 2019 | 353,290 | 8,582 | 29.4 | 2.12 | 29.0 | 2.11 | 36.7 | 2.64 | 25.0 |
| 2020 | 355,495 | 8,794 | 39.7 | 2.17 | 39.7 | 2.16 | 57.7 | 3.20 | 25.0 |
| 2021 | 354,346 | 8,547 | 35.4 | 1.98 | 35.4 | 1.97 | 42.4 | 2.37 | 25.0 |
| 2022 | 354,633 | 8,536 | 36.8 | 2.04 | 36.7 | 2.03 | 47.4 | 2.64 | 25.0 |
| 2023 | 352,969 | 8,492 | 33.0 | 1.69 | 33.0 | 1.69 | 45.4 | 2.33 | 25.0 |
| 2024 | 355,892 | 8,729 | 38.0 | 1.59 | 38.0 | 1.58 | 42.0 | 1.79 | 25.0 |
| 2025 | 354,415 | 8,703 | 58.0 | 1.73 | 58.0 | 1.72 | 67.0 | 2.05 | 25.0 |
| 2026 | 324,339 | 8,085 | 66.0 | 1.47 | 65.0 | 1.46 | 79.0 | 1.79 | 25.0 |
| ALL | 3,866,454 | 93,793 | 33.8 | 1.88 | 33.7 | 1.87 | 44.0 | 2.46 | 25.0 |

## 2. USDJPY Yearly Median Spread (`point_size=0.001`, `default=8.0 pts`)

| Year | Bars | Rollover_Bars | All_Med_Pts | All_Med_bps | ExclRoll_Med_Pts | ExclRoll_Med_bps | Rollover_Med_Pts | Rollover_Med_bps | Default_Pts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2016 | 373,768 | 23,405 | 4.0 | 0.38 | 4.0 | 0.38 | 12.0 | 1.06 | 8.0 |
| 2017 | 372,641 | 23,238 | 3.0 | 0.27 | 3.0 | 0.27 | 8.0 | 0.72 | 8.0 |
| 2018 | 372,791 | 23,342 | 3.0 | 0.27 | 3.0 | 0.27 | 9.0 | 0.82 | 8.0 |
| 2019 | 372,881 | 23,412 | 3.0 | 0.27 | 3.0 | 0.27 | 8.0 | 0.75 | 8.0 |
| 2020 | 373,334 | 22,896 | 3.0 | 0.28 | 3.0 | 0.28 | 12.0 | 1.10 | 8.0 |
| 2021 | 370,562 | 22,232 | 3.0 | 0.27 | 3.0 | 0.27 | 10.0 | 0.96 | 8.0 |
| 2022 | 372,728 | 22,337 | 7.0 | 0.52 | 7.0 | 0.51 | 20.0 | 1.49 | 8.0 |
| 2023 | 372,049 | 22,649 | 6.0 | 0.45 | 6.0 | 0.44 | 24.0 | 1.72 | 8.0 |
| 2024 | 373,376 | 22,667 | 6.0 | 0.40 | 6.0 | 0.40 | 27.0 | 1.79 | 8.0 |
| 2025 | 371,687 | 22,217 | 6.0 | 0.39 | 5.0 | 0.35 | 33.0 | 2.18 | 8.0 |
| 2026 | 340,108 | 20,821 | 4.0 | 0.26 | 4.0 | 0.25 | 30.0 | 1.91 | 8.0 |
| ALL | 4,065,925 | 249,216 | 4.0 | 0.35 | 4.0 | 0.33 | 14.0 | 1.14 | 8.0 |
