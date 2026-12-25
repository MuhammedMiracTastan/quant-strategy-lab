# Gold (`XAUUSD`) Channel Breakout — Forensic Audit & Alpha Diagnostics

- **Dataset:** `data/parquet/XAUUSD_M1.parquet` (`3,866,454` M1 bars, `2016-01-03 23:00:00+00:00` → `2026-11-30 23:59:00+00:00`)
- **Broker Server TZ:** `Europe/Athens` (EET/EEST, DST-aware)
- **Baseline Rules:** `175h` completed H1 channel (`shift(1)`), `0.5% SL / 1.0% TP`, `+0.5%` trailing activation
- **Baseline Cost Model (`1.0x`):** Spread `25.0 pts` (`$0.25`), Slippage `5.0 pts`/side (`$0.05`), Commission `0.70 bps` round-trip, Swap Long `-1.50 bps/day` / Short `-0.50 bps/day` (`3x` Wed)
- **Execution Rule:** Zero look-ahead, conservative intra-bar SL-before-TP. Experimental kernel equivalence vs `engine.simulator.simulate_core`: **PASSED (bit-for-bit)**.

## Key Forensic Takeaways

- **Long vs Short asymmetry:** Combined baseline `903` trades (`WR 50.50%`, `PF 1.11`, `Ret 25.88%`, `Sharpe 0.41`). Long-Only: `PF 1.18` / `27.18%`; Short-Only: `PF 0.99` / `-1.03%`. Side-overlap note: No exact overlap (`561 + 342 = 903`).
- **Cost drag breakdown (baseline avg per trade):** Gross `6.15 bps` → Spread+Slip `-1.90 bps`, Comm `-0.70 bps`, Swap `-0.82 bps` → Net `2.73 bps`.
- **Ablation vs claimed `58% WR / PF 1.39 / 10-of-11`:** Best `1.0x` variant is `M1_close / no_tp_trail_0.50%` (`WR 51.90%`, `PF 1.22`, `10/11` profitable years, `Sharpe 0.81`). Best `0.0x` variant is `M1_close / no_tp_trail_0.50%` (`WR 54.61%`, `PF 1.38`, `10/11` profitable years).
- **IS / OOS structural hypotheses:** Best IS (`2016–2021`) Sharpe is `H3a_Time24h_NoTP` (`Sharpe 0.13`, `PF 1.04`); best OOS (`2022–2026`) Sharpe is `H3b_Time48h_NoTP` (`Sharpe 0.97`, `PF 1.29`).

## 1. Baseline Diagnostics (`175h H1`, `0.5% SL / 1.0% TP`)

### 1.1 Long vs. Short Decomposition (`1.0x` Cost)

| Side | Trades | WR% | PF | Total_Ret% | Avg_bps | Avg_Swap_bps | Sharpe | MaxDD% | Prof_Years | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 903 | 50.50 | 1.11 | 25.88 | 2.73 | 0.82 | 0.41 | 21.43 | 5/11 | 1.37 | 0.1722 |
| Long-Only | 561 | 50.27 | 1.18 | 27.18 | 4.48 | 1.10 | 0.51 | 17.10 | 7/11 | 1.71 | 0.0874 |
| Short-Only | 342 | 50.88 | 0.99 | -1.03 | -0.14 | 0.36 | -0.01 | 13.40 | 6/11 | -0.05 | 0.9628 |

### 1.2 Annual Return Attribution: All vs. Long vs. Short (`1.0x` Cost)

| Year | All_Ret% | All_Trades | Long_Ret% | Long_Trades | Short_Ret% | Short_Trades |
| --- | --- | --- | --- | --- | --- | --- |
| 2016 | -4.04 | 84 | 0.57 | 45 | -4.58 | 39 |
| 2017 | -2.15 | 77 | -2.25 | 48 | 0.10 | 29 |
| 2018 | -0.15 | 59 | -2.76 | 30 | 2.69 | 29 |
| 2019 | -1.08 | 65 | 4.66 | 42 | -5.48 | 23 |
| 2020 | 3.37 | 81 | 3.97 | 60 | -0.58 | 21 |
| 2021 | 2.16 | 71 | 0.57 | 35 | 1.58 | 36 |
| 2022 | -8.36 | 89 | -7.27 | 49 | -1.18 | 40 |
| 2023 | -3.67 | 83 | -3.72 | 52 | 0.04 | 31 |
| 2024 | 0.43 | 89 | 3.51 | 64 | -2.98 | 25 |
| 2025 | 22.53 | 107 | 18.35 | 90 | 3.53 | 17 |
| 2026 | 18.31 | 98 | 11.14 | 46 | 6.45 | 52 |

![Long vs Short Equity](gold_long_short_equity.png)

### 1.3 Cost Attribution (Exact Per-Trade bps Breakdown)

_Note: `Spread+Slippage Only` sets commission=0 and swap=0; the companion row `Spread+Slip+Comm (No Swap)` isolates the exact 0.70 bps round-trip commission so components sum exactly to `Full 1.0x Cost`._

| Scenario | Trades | WR% | PF | Total_Ret% | CAGR% | Sharpe | MaxDD% | Gross_bps | Sp+Sl_bps | Comm_bps | Swap_bps | Net_bps | Prof_Years |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero Cost | 903 | 54.04 | 1.27 | 71.45 | 4.94 | 0.92 | 12.91 | 6.15 | 0.00 | 0.00 | 0.00 | 6.15 | 8/11 |
| Spread+Slippage Only | 903 | 52.16 | 1.18 | 44.40 | 3.34 | 0.64 | 15.51 | 6.15 | 1.90 | 0.00 | 0.00 | 4.25 | 7/11 |
| Spread+Slip+Comm (No Swap) | 903 | 51.38 | 1.15 | 35.56 | 2.76 | 0.54 | 16.95 | 6.15 | 1.90 | 0.70 | 0.00 | 3.55 | 6/11 |
| Swap Only | 903 | 53.05 | 1.23 | 59.21 | 4.25 | 0.80 | 13.87 | 6.15 | 0.00 | 0.00 | 0.82 | 5.33 | 8/11 |
| Full 1.0x Cost | 903 | 50.50 | 1.11 | 25.88 | 2.08 | 0.41 | 21.43 | 6.15 | 1.90 | 0.70 | 0.82 | 2.73 | 5/11 |

### 1.4 Exit Reason Breakdown (`1.0x` Baseline)

| Exit_Reason | Trades | Share% | WR% | Avg_Net_bps | Sum_Net_Ret% |
| --- | --- | --- | --- | --- | --- |
| SL | 415 | 45.96 | 0.00 | -53.39 | -221.57 |
| TP | 203 | 22.48 | 100.00 | 97.08 | 197.07 |
| TRAILING_SL | 285 | 31.56 | 88.77 | 17.24 | 49.14 |

### 1.5 Holding Duration Edge (`1.0x` Baseline)

| Bucket | Trades | Share% | WR% | PF | Avg_Gross_bps | Avg_Net_bps | Avg_Swap_bps | Sum_Net_Ret% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <4h | 317 | 35.11 | 40.06 | 0.72 | -6.00 | -8.44 | 0.04 | -26.75 |
| 4-12h | 248 | 27.46 | 57.26 | 1.37 | 11.15 | 8.24 | 0.38 | 20.44 |
| 12-24h | 157 | 17.39 | 52.87 | 1.19 | 8.59 | 4.43 | 1.39 | 6.96 |
| 24-72h | 142 | 15.73 | 56.34 | 1.58 | 16.25 | 11.23 | 2.19 | 15.95 |
| >72h | 39 | 4.32 | 61.54 | 2.08 | 26.53 | 20.62 | 2.76 | 8.04 |

### 1.6 Entry Session Edge (`Europe/Athens`, `1.0x` Baseline)

| Session_EET | Trades | WR% | PF | Avg_Gross_bps | Avg_Net_bps | Long_bps | Short_bps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Asia (00-09) | 258 | 49.61 | 1.07 | 4.43 | 1.75 | 7.68 | -8.96 |
| London (10-15) | 202 | 51.98 | 1.17 | 7.08 | 3.91 | -1.59 | 12.65 |
| New York (16-23) | 443 | 50.34 | 1.11 | 6.73 | 2.76 | 5.29 | -1.23 |

![Holding Duration & Session Edge](gold_holding_session_edge.png)

## 2. Replication Ablation Matrix (`H1_close` vs. `M1_close` × Trailing × Cost)

_Comparing against the external benchmark claim (`58% WR / PF 1.39 / 10-of-11 profitable years`)._

| Trigger | Trailing | Cost | Trades | WR% | PF | Prof_Years | Total_Ret% | Sharpe | MaxDD% | Avg_bps | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1_close | be_lock | 1.0x | 884 | 28.96 | 1.10 | 7/11 | 22.52 | 0.36 | 21.22 | 2.50 | 1.17 | 0.2430 |
| H1_close | be_lock | 0.0x | 884 | 28.96 | 1.26 | 8/11 | 67.01 | 0.85 | 15.69 | 6.01 | 2.80 | 0.0052 |
| H1_close | trail_0.50% | 1.0x | 903 | 50.50 | 1.11 | 5/11 | 25.88 | 0.41 | 21.43 | 2.73 | 1.37 | 0.1722 |
| H1_close | trail_0.50% | 0.0x | 903 | 54.04 | 1.27 | 8/11 | 71.45 | 0.92 | 12.91 | 6.15 | 3.08 | 0.0021 |
| H1_close | trail_0.25% | 1.0x | 985 | 52.89 | 1.04 | 4/11 | 9.03 | 0.18 | 25.85 | 1.03 | 0.59 | 0.5552 |
| H1_close | trail_0.25% | 0.0x | 985 | 53.10 | 1.18 | 8/11 | 50.84 | 0.75 | 13.41 | 4.32 | 2.49 | 0.0130 |
| H1_close | trail_0.15% | 1.0x | 1047 | 53.30 | 1.04 | 5/11 | 10.38 | 0.20 | 24.35 | 1.08 | 0.67 | 0.5061 |
| H1_close | trail_0.15% | 0.0x | 1047 | 53.49 | 1.19 | 8/11 | 55.07 | 0.79 | 11.98 | 4.33 | 2.67 | 0.0077 |
| H1_close | no_tp_trail_0.50% | 1.0x | 811 | 49.94 | 1.16 | 7/11 | 34.74 | 0.50 | 17.75 | 3.91 | 1.61 | 0.1078 |
| H1_close | no_tp_trail_0.50% | 0.0x | 811 | 53.76 | 1.32 | 9/11 | 79.22 | 0.96 | 13.26 | 7.44 | 3.04 | 0.0024 |
| M1_close | be_lock | 1.0x | 1229 | 29.54 | 1.13 | 8/11 | 46.86 | 0.57 | 20.51 | 3.33 | 1.83 | 0.0677 |
| M1_close | be_lock | 0.0x | 1229 | 29.54 | 1.29 | 10/11 | 119.61 | 1.11 | 14.05 | 6.61 | 3.62 | 0.0003 |
| M1_close | trail_0.50% | 1.0x | 1260 | 51.43 | 1.15 | 8/11 | 55.40 | 0.67 | 17.22 | 3.68 | 2.17 | 0.0306 |
| M1_close | trail_0.50% | 0.0x | 1260 | 54.13 | 1.30 | 10/11 | 132.71 | 1.25 | 10.74 | 6.89 | 4.04 | 0.0001 |
| M1_close | trail_0.25% | 1.0x | 1434 | 54.32 | 1.09 | 8/11 | 35.63 | 0.48 | 18.58 | 2.27 | 1.59 | 0.1122 |
| M1_close | trail_0.25% | 0.0x | 1434 | 54.32 | 1.23 | 10/11 | 111.01 | 1.12 | 12.17 | 5.35 | 3.74 | 0.0002 |
| M1_close | trail_0.15% | 1.0x | 1540 | 54.74 | 1.09 | 8/11 | 39.01 | 0.52 | 18.08 | 2.27 | 1.72 | 0.0863 |
| M1_close | trail_0.15% | 0.0x | 1540 | 54.74 | 1.24 | 9/11 | 122.70 | 1.19 | 9.39 | 5.34 | 4.03 | 0.0001 |
| M1_close | no_tp_trail_0.50% | 1.0x | 1106 | 51.90 | 1.22 | 10/11 | 73.90 | 0.81 | 13.45 | 5.24 | 2.52 | 0.0119 |
| M1_close | no_tp_trail_0.50% | 0.0x | 1106 | 54.61 | 1.38 | 10/11 | 149.96 | 1.31 | 11.04 | 8.53 | 4.08 | 0.0000 |

## 3. Structural Hypothesis Experiments (Strict IS `2016–2021` vs. OOS `2022–2026`)

- **`H0_Baseline`:** `175h H1`, `0.5% SL / 1.0% TP / +0.5% trail`
- **`H1_ATR_Scaled`:** Completed H1 `ATR(24)` exits: `SL = 1.5*ATR`, `TP = 3.0*ATR`, `trail_act = 1.5*ATR`, `trail_off = 1.5*ATR`
- **`H2_Vol_Regime`:** Baseline exits, take breakout only when H1 `ATR(24) > rolling 30d median(ATR(24))`
- **`H3a_Time24h_NoTP`:** `SL = 0.5%`, `TP = None`, `trail 0.5%`, close stagnant/unprofitable trades after `24h`
- **`H3b_Time48h_NoTP`:** `SL = 0.5%`, `TP = None`, `trail 0.5%`, close stagnant/unprofitable trades after `48h`

| Hypothesis | Split | Trades | WR% | PF | PF_0x | Prof_Years | Total_Ret% | Sharpe | MaxDD% | Avg_bps | Avg_Swap_bps | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H0_Baseline | IS (2016-2021) | 438 | 47.95 | 0.99 | 1.16 | 2/6 | -2.05 | -0.04 | 16.07 | -0.30 | 0.98 | -0.10 | 0.9167 |
| H0_Baseline | OOS (2022-2026) | 465 | 53.12 | 1.25 | 1.39 | 3/5 | 29.52 | 0.94 | 15.92 | 5.75 | 0.67 | 2.05 | 0.0407 |
| H1_ATR_Scaled | IS (2016-2021) | 543 | 48.80 | 0.87 | 1.07 | 2/6 | -12.76 | -0.48 | 19.59 | -2.41 | 0.45 | -1.26 | 0.2090 |
| H1_ATR_Scaled | OOS (2022-2026) | 508 | 50.98 | 1.15 | 1.28 | 2/5 | 17.90 | 0.54 | 19.63 | 3.46 | 0.49 | 1.18 | 0.2367 |
| H2_Vol_Regime | IS (2016-2021) | 287 | 49.13 | 1.02 | 1.20 | 3/6 | 1.18 | 0.07 | 9.98 | 0.58 | 0.86 | 0.17 | 0.8676 |
| H2_Vol_Regime | OOS (2022-2026) | 323 | 54.80 | 1.29 | 1.43 | 2/5 | 22.51 | 0.91 | 10.35 | 6.46 | 0.56 | 1.96 | 0.0505 |
| H3a_Time24h_NoTP | IS (2016-2021) | 415 | 42.17 | 1.04 | 1.24 | 3/6 | 3.43 | 0.13 | 14.85 | 1.03 | 0.91 | 0.32 | 0.7509 |
| H3a_Time24h_NoTP | OOS (2022-2026) | 440 | 48.41 | 1.23 | 1.38 | 2/5 | 24.04 | 0.79 | 17.09 | 5.10 | 0.71 | 1.68 | 0.0937 |
| H3b_Time48h_NoTP | IS (2016-2021) | 403 | 44.42 | 1.02 | 1.21 | 3/6 | 1.45 | 0.07 | 15.57 | 0.59 | 1.02 | 0.17 | 0.8632 |
| H3b_Time48h_NoTP | OOS (2022-2026) | 428 | 50.70 | 1.29 | 1.44 | 3/5 | 30.91 | 0.97 | 15.89 | 6.52 | 0.75 | 2.02 | 0.0436 |

![Ablation & IS/OOS Comparison](gold_ablation_is_oos.png)
