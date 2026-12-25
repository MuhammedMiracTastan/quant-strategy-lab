# Gold (`XAUUSD`) Channel Breakout — Forensic Audit & Alpha Diagnostics

- **Dataset:** `data/parquet/XAUUSD_M1.parquet` (`3,866,454` M1 bars, `2016-01-03 23:00:00+00:00` → `2026-11-30 23:59:00+00:00`)
- **Broker Server TZ:** `Europe/Athens` (EET/EEST, DST-aware)
- **Baseline Rules:** `175h` completed H1 channel (`shift(1)`), `0.5% SL / 1.0% TP`, `+0.5%` trailing activation
- **Baseline Cost Model (`1.0x`):** Real Dukascopy Bid/Ask spreads when `ask_*` columns are present (fallback `25.0 pts` / `$0.25`), Slippage `5.0 pts`/side (`$0.05`), Commission `0.70 bps` round-trip, Swap Long `-1.50 bps/day` / Short `-0.50 bps/day` (`3x` Wed)
- **Execution Rule:** Zero look-ahead, conservative intra-bar SL-before-TP. Experimental kernel equivalence vs `engine.simulator.simulate_core`: **PASSED (`atol=1e-12` numerical parity)**.

## Key Forensic Takeaways

- **Long vs Short asymmetry:** Combined baseline `900` trades (`WR 50.00%`, `PF 1.08`, `Ret 17.24%`, `Sharpe 0.29`). Long-Only: `PF 1.15` / `21.74%`; Short-Only: `PF 0.96` / `-3.69%`. Side-overlap note: No exact overlap (`558 + 342 = 900`).
- **Cost drag breakdown (baseline avg per trade):** Fill-based Gross (incl. spread) `4.03 bps` → Slip `-0.54 bps`, Comm `-0.70 bps`, Swap `-0.84 bps` → Net `1.95 bps`.
- **Ablation vs claimed `58% WR / PF 1.39 / 10-of-11`:** Best `1.0x` variant is `M1_close / no_tp_trail_0.50%` (`WR 51.77%`, `PF 1.16`, `9/11` profitable years, `Sharpe 0.63`). Best `0.0x` variant is `M1_close / no_tp_trail_0.50%` (`WR 54.61%`, `PF 1.38`, `10/11` profitable years).
- **Sub-period structural hypotheses:** Best `2016–2021` Sharpe is `H3a_Time24h_NoTP` (`Sharpe 0.02`, `PF 1.01`); best `2022–2026 Sub-Period*` Sharpe is `H0_Baseline` (`Sharpe 0.77`, `PF 1.20`).

## 1. Baseline Diagnostics (`175h H1`, `0.5% SL / 1.0% TP`)

### 1.1 Long vs. Short Decomposition (`1.0x` Cost)

| Side | Trades | WR% | PF | Total_Ret% | Avg_bps | Avg_Swap_bps | Sharpe | MaxDD% | Max_UW | Prof_Years | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 900 | 50.00 | 1.08 | 17.24 | 1.95 | 0.84 | 0.29 | 26.33 | 3520d | 4/11 | 0.97 | 0.3333 |
| Long-Only | 558 | 50.18 | 1.15 | 21.74 | 3.72 | 1.12 | 0.42 | 18.61 | 1924d | 5/11 | 1.41 | 0.1604 |
| Short-Only | 342 | 49.71 | 0.96 | -3.69 | -0.94 | 0.37 | -0.09 | 14.52 | >3841d (unrec) | 6/11 | -0.31 | 0.7595 |

### 1.2 Annual Return Attribution: All vs. Long vs. Short (`1.0x` Cost)

| Year | All_Ret% | All_Trades | Long_Ret% | Long_Trades | Short_Ret% | Short_Trades |
| --- | --- | --- | --- | --- | --- | --- |
| 2016 | -4.69 | 85 | -0.17 | 45 | -4.53 | 40 |
| 2017 | -1.31 | 77 | -2.22 | 48 | 0.93 | 29 |
| 2018 | -0.23 | 58 | -2.74 | 30 | 2.59 | 28 |
| 2019 | -2.50 | 65 | 3.94 | 42 | -6.20 | 23 |
| 2020 | 3.47 | 80 | 3.96 | 59 | -0.47 | 21 |
| 2021 | 1.10 | 71 | -0.14 | 35 | 1.24 | 36 |
| 2022 | -9.45 | 89 | -8.08 | 49 | -1.49 | 40 |
| 2023 | -4.39 | 83 | -4.59 | 52 | 0.20 | 31 |
| 2024 | -1.89 | 89 | 2.03 | 64 | -3.85 | 25 |
| 2025 | 21.30 | 106 | 17.72 | 89 | 3.03 | 17 |
| 2026 | 18.91 | 97 | 12.82 | 45 | 5.40 | 52 |

![Long vs Short Equity](gold_long_short_equity.png)

### 1.3 Cost Attribution (Exact Per-Trade bps Breakdown)

_Note: Spread is embedded directly inside executable Bid/Ask fill prices (`Fill_Gross_bps`). `Fill_Gross_bps - Slip_bps - Comm_bps - Swap_bps = Net_bps` exactly without double-counting spread._

| Scenario | Trades | WR% | PF | Total_Ret% | CAGR% | Sharpe | MaxDD% | Fill_Gross_bps | Slip_bps | Comm_bps | Swap_bps | Net_bps | Prof_Years |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero Cost | 903 | 54.04 | 1.27 | 71.45 | 4.94 | 0.92 | 12.91 | 6.15 | 0.00 | 0.00 | 0.00 | 6.15 | 8/11 |
| Spread+Slippage Only | 900 | 51.67 | 1.14 | 34.63 | 2.70 | 0.52 | 18.40 | 4.03 | 0.54 | 0.00 | 0.00 | 3.49 | 6/11 |
| Spread+Slip+Comm (No Swap) | 900 | 51.00 | 1.11 | 26.42 | 2.12 | 0.42 | 21.68 | 4.03 | 0.54 | 0.70 | 0.00 | 2.79 | 5/11 |
| Swap Only | 903 | 53.05 | 1.23 | 59.21 | 4.25 | 0.80 | 13.87 | 6.15 | 0.00 | 0.00 | 0.82 | 5.33 | 8/11 |
| Full 1.0x Cost | 900 | 50.00 | 1.08 | 17.24 | 1.43 | 0.29 | 26.33 | 4.03 | 0.54 | 0.70 | 0.84 | 1.95 | 4/11 |

### 1.4 Exit Reason Breakdown (`1.0x` Baseline)

| Exit_Reason | Trades | Share% | WR% | Avg_Net_bps | Sum_Net_Ret% |
| --- | --- | --- | --- | --- | --- |
| SL | 429 | 47.67 | 0.00 | -53.25 | -228.42 |
| TP | 204 | 22.67 | 100.00 | 96.85 | 197.57 |
| TRAILING_SL | 267 | 29.67 | 92.13 | 18.13 | 48.40 |

### 1.5 Holding Duration Edge (`1.0x` Baseline)

| Bucket | Trades | Share% | WR% | PF | Avg_Gross_bps | Avg_Net_bps | Avg_Swap_bps | Sum_Net_Ret% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <4h | 315 | 35.00 | 38.73 | 0.66 | -9.59 | -10.82 | 0.04 | -34.07 |
| 4-12h | 244 | 27.11 | 57.79 | 1.41 | 10.58 | 8.97 | 0.38 | 21.89 |
| 12-24h | 157 | 17.44 | 52.87 | 1.17 | 6.88 | 4.20 | 1.40 | 6.59 |
| 24-72h | 142 | 15.78 | 54.93 | 1.52 | 13.82 | 10.33 | 2.19 | 14.67 |
| >72h | 42 | 4.67 | 61.90 | 1.95 | 24.36 | 20.15 | 2.81 | 8.46 |

### 1.6 Entry Session Edge (`Europe/Athens`, `1.0x` Baseline)

| Session_EET | Trades | WR% | PF | Avg_Gross_bps | Avg_Net_bps | Long_bps | Short_bps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Asia (00-09) | 254 | 48.43 | 1.03 | 2.37 | 0.92 | 6.41 | -8.91 |
| London (10-15) | 204 | 52.45 | 1.12 | 4.74 | 2.95 | -1.84 | 10.53 |
| New York (16-23) | 442 | 49.77 | 1.08 | 4.66 | 2.08 | 4.67 | -1.99 |

![Holding Duration & Session Edge](gold_holding_session_edge.png)

## 2. Replication Ablation Matrix (`H1_close` vs. `M1_close` × Trailing × Cost)

_Comparing against the external benchmark claim (`58% WR / PF 1.39 / 10-of-11 profitable years`)._

| Trigger | Trailing | Cost | Trades | WR% | PF | Prof_Years | Total_Ret% | Sharpe | MaxDD% | Avg_bps | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1_close | be_lock | 1.0x | 883 | 28.88 | 1.08 | 5/11 | 17.25 | 0.29 | 23.93 | 2.00 | 0.93 | 0.3503 |
| H1_close | be_lock | 0.0x | 884 | 28.96 | 1.26 | 8/11 | 67.01 | 0.85 | 15.69 | 6.01 | 2.80 | 0.0052 |
| H1_close | trail_0.50% | 1.0x | 900 | 50.00 | 1.08 | 4/11 | 17.24 | 0.29 | 26.33 | 1.95 | 0.97 | 0.3333 |
| H1_close | trail_0.50% | 0.0x | 903 | 54.04 | 1.27 | 8/11 | 71.45 | 0.92 | 12.91 | 6.15 | 3.08 | 0.0021 |
| H1_close | trail_0.25% | 1.0x | 975 | 51.49 | 1.01 | 3/11 | 0.31 | 0.03 | 31.50 | 0.18 | 0.10 | 0.9175 |
| H1_close | trail_0.25% | 0.0x | 985 | 53.10 | 1.18 | 8/11 | 50.84 | 0.75 | 13.41 | 4.32 | 2.49 | 0.0130 |
| H1_close | trail_0.15% | 1.0x | 1034 | 51.16 | 0.98 | 4/11 | -7.32 | -0.11 | 33.01 | -0.59 | -0.36 | 0.7187 |
| H1_close | trail_0.15% | 0.0x | 1047 | 53.49 | 1.19 | 8/11 | 55.07 | 0.79 | 11.98 | 4.33 | 2.67 | 0.0077 |
| H1_close | no_tp_trail_0.50% | 1.0x | 808 | 49.50 | 1.11 | 6/11 | 22.50 | 0.36 | 19.72 | 2.74 | 1.14 | 0.2531 |
| H1_close | no_tp_trail_0.50% | 0.0x | 811 | 53.76 | 1.32 | 9/11 | 79.22 | 0.96 | 13.26 | 7.44 | 3.04 | 0.0024 |
| M1_close | be_lock | 1.0x | 1218 | 29.56 | 1.11 | 8/11 | 39.18 | 0.50 | 19.27 | 2.92 | 1.59 | 0.1121 |
| M1_close | be_lock | 0.0x | 1229 | 29.54 | 1.29 | 10/11 | 119.61 | 1.11 | 14.05 | 6.61 | 3.62 | 0.0003 |
| M1_close | trail_0.50% | 1.0x | 1253 | 51.48 | 1.12 | 8/11 | 42.81 | 0.55 | 17.58 | 3.03 | 1.77 | 0.0776 |
| M1_close | trail_0.50% | 0.0x | 1260 | 54.13 | 1.30 | 10/11 | 132.71 | 1.25 | 10.74 | 6.89 | 4.04 | 0.0001 |
| M1_close | trail_0.25% | 1.0x | 1418 | 52.96 | 1.06 | 8/11 | 19.82 | 0.30 | 22.96 | 1.42 | 0.98 | 0.3263 |
| M1_close | trail_0.25% | 0.0x | 1434 | 54.32 | 1.23 | 10/11 | 111.01 | 1.12 | 12.17 | 5.35 | 3.74 | 0.0002 |
| M1_close | trail_0.15% | 1.0x | 1515 | 53.40 | 1.06 | 8/11 | 20.99 | 0.31 | 22.59 | 1.40 | 1.03 | 0.3010 |
| M1_close | trail_0.15% | 0.0x | 1540 | 54.74 | 1.24 | 9/11 | 122.70 | 1.19 | 9.39 | 5.34 | 4.03 | 0.0001 |
| M1_close | no_tp_trail_0.50% | 1.0x | 1101 | 51.77 | 1.16 | 9/11 | 52.89 | 0.63 | 16.01 | 4.09 | 1.98 | 0.0478 |
| M1_close | no_tp_trail_0.50% | 0.0x | 1106 | 54.61 | 1.38 | 10/11 | 149.96 | 1.31 | 11.04 | 8.53 | 4.08 | 0.0000 |

## 3. Structural Hypothesis Experiments (`2016–2021` vs. `2022–2026 Sub-Period*`)

_*2022–2026 Sub-Period is NOT a true out-of-sample holdout; diagnostic choices were inspected across the full 2016–2026 sample._

- **`H0_Baseline`:** `175h H1`, `0.5% SL / 1.0% TP / +0.5% trail`
- **`H1_ATR_Scaled`:** Completed H1 `ATR(24)` exits: `SL = 1.5*ATR`, `TP = 3.0*ATR`, `trail_act = 1.5*ATR`, `trail_off = 1.5*ATR`
- **`H2_Vol_Regime`:** Baseline exits, take breakout only when H1 `ATR(24) > rolling 30d median(ATR(24))`
- **`H3a_Time24h_NoTP`:** `SL = 0.5%`, `TP = None`, `trail 0.5%`, close stagnant/unprofitable trades after `24h`
- **`H3b_Time48h_NoTP`:** `SL = 0.5%`, `TP = None`, `trail 0.5%`, close stagnant/unprofitable trades after `48h`

| Hypothesis | Split | Trades | WR% | PF | PF_0x | Prof_Years | Total_Ret% | Sharpe | MaxDD% | Max_UW | Avg_bps | Avg_Swap_bps | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H0_Baseline | 2016-2021 Sub-Period | 437 | 47.14 | 0.97 | 1.16 | 2/6 | -4.29 | -0.11 | 16.58 | >2032d (unrec) | -0.83 | 1.00 | -0.29 | 0.7728 |
| H0_Baseline | 2022-2026 Sub-Period* | 463 | 52.92 | 1.20 | 1.39 | 2/5 | 23.46 | 0.77 | 19.34 | 1378d | 4.74 | 0.69 | 1.67 | 0.0947 |
| H1_ATR_Scaled | 2016-2021 Sub-Period | 536 | 49.63 | 0.86 | 1.07 | 1/6 | -13.60 | -0.53 | 19.54 | >2129d (unrec) | -2.63 | 0.45 | -1.36 | 0.1733 |
| H1_ATR_Scaled | 2022-2026 Sub-Period* | 507 | 51.28 | 1.12 | 1.28 | 2/5 | 14.56 | 0.45 | 20.16 | 1535d | 2.90 | 0.49 | 0.99 | 0.3238 |
| H2_Vol_Regime | 2016-2021 Sub-Period | 286 | 48.60 | 1.00 | 1.20 | 4/6 | -0.84 | -0.01 | 10.08 | >2129d (unrec) | -0.12 | 0.88 | -0.03 | 0.9728 |
| H2_Vol_Regime | 2022-2026 Sub-Period* | 323 | 54.49 | 1.20 | 1.43 | 2/5 | 16.22 | 0.67 | 13.08 | 1253d | 4.83 | 0.57 | 1.45 | 0.1478 |
| H3a_Time24h_NoTP | 2016-2021 Sub-Period | 414 | 41.30 | 1.01 | 1.24 | 3/6 | -0.16 | 0.02 | 15.31 | >2129d (unrec) | 0.16 | 0.92 | 0.05 | 0.9592 |
| H3a_Time24h_NoTP | 2022-2026 Sub-Period* | 440 | 47.95 | 1.17 | 1.38 | 2/5 | 17.65 | 0.61 | 18.71 | 1478d | 3.90 | 0.72 | 1.28 | 0.2016 |
| H3b_Time48h_NoTP | 2016-2021 Sub-Period | 402 | 43.53 | 0.99 | 1.21 | 3/6 | -2.17 | -0.04 | 15.87 | >2129d (unrec) | -0.33 | 1.03 | -0.10 | 0.9181 |
| H3b_Time48h_NoTP | 2022-2026 Sub-Period* | 428 | 50.23 | 1.21 | 1.44 | 3/5 | 22.98 | 0.75 | 17.38 | 1405d | 5.06 | 0.75 | 1.56 | 0.1193 |

![Ablation & Sub-Period Comparison](gold_ablation_is_oos.png)
