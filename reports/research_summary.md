# Quantitative M1 Backtest & Robustness Report

- **Broker Server Timezone:** `Europe/Athens` (EET/EEST, DST-aware)
- **Baseline Cost Multiplier:** `1.0x`
- **Intra-Bar Execution Rule:** Conservative (SL always precedes TP on the same M1 bar)

## Overview KPIs

| strategy | symbol | bars | trades | win_rate | profit_factor | total_return | sharpe | sortino | calmar | realized_dd | bar_mtm_dd | max_underwater | cvar_5 | t_stat | p_raw | p_bonf_fam | p_bonf_repo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| turnaround_tuesday | DEUIDXEUR | 3360036 | 237 | 64.14% | 1.83 | 133.91% | 0.96 | 1.61 | 0.60 | 8.08% | 13.32% | 283d | -3.14% | 3.23 | 0.0014 | 0.0181 (N=13) | 0.0835 (N=60) |
| channel_breakout | XAUUSD | 3866454 | 900 | 50.00% | 1.08 | 17.24% | 0.29 | 0.49 | 0.05 | 26.17% | 26.33% | 3520d | -0.58% | 0.97 | 0.3333 | 1.0000 (N=42) | 1.0000 (N=60) |
| daily_range_breakout | USDJPY | 4065925 | 2771 | 45.25% | 1.10 | 43.67% | 0.55 | 0.91 | 0.29 | 10.21% | 11.06% | 1327d | -0.67% | 1.86 | 0.0626 | 0.3130 (N=5) | 1.0000 (N=60) |
| PORTFOLIO (Risk-Parity) | ALL | - | - | - | - | 150.87% | 0.84 | 1.39 | 0.62 | 13.46% | 13.46% | 800d | - | - | - | - | - |

### Multiple-Testing Variant Inventory

| Family | Strategy | Structural | Param_Grid | N_Total | Structural_Breakdown | Grid_Breakdown |
| --- | --- | --- | --- | --- | --- | --- |
| DAX | Turnaround Tuesday (DEUIDXEUR) | 5 | 8 | 13 | DAX_NoSL (sma=40), DAX_SL_3pct, DAX_SL_4pct, DAX_SL_5pct, DAX_SL_2xATR14 | run_research.py sma_days scan excluding center 40: {20,25,30,35,45,50,55,60} |
| GOLD | Channel Breakout (XAUUSD) | 20 | 22 | 42 | Baseline H1_close/trail_0.50% (All, Long-Only, Short-Only = 3) + gold_deep_dive Sec.2 remaining ablations (H1 be_lock/0.25%/0.15%/no_tp_0.50%; M1 be_lock/0.50%/0.25%/0.15%/no_tp_0.50%[V1] = 9) + gold_deep_dive Sec.3 hypotheses beyond H0 (H1_ATR, H2_VolRegime, H3a_24h, H3b_48h = 4) + gold_m1_validation Sec.1 beyond V1 (V2_Long, V1_Short, V3_VolFilter_All, V4_VolFilter_Long = 4) | run_research.py H1 lookback excl. 175: {100,125,150,200,225,250} (6) + gold_m1_validation V1 3x3 plateau excl. center (8) + gold_m1_validation V3 3x3 plateau excl. center (8) |
| USDJPY | Daily Range Breakout OCO (USDJPY) | 1 | 4 | 5 | DRB_OCO_6h | run_research.py range_hours scan excluding center 6: {4,5,7,8} |
| ALL_REPO | Total Unique Strategy Variants | 26 | 34 | 60 | Sum across DAX + GOLD + USDJPY (excludes cost-stress runs on fixed signals) | Non-center grid cells only (no double counting); +7 portfolio overlays noted separately |


## Portfolio Charts

![Equity Curves](equity_curves.png)

![Drawdowns](drawdowns.png)

![Cost Stress](cost_stress.png)

![Monte Carlo Bootstrap](monte_carlo.png)

## Daily Return Correlation Matrix

| strategy | turnaround_tuesday | channel_breakout | daily_range_breakout |
| --- | --- | --- | --- |
| turnaround_tuesday | 1.000 | 0.015 | 0.012 |
| channel_breakout | 0.015 | 1.000 | 0.041 |
| daily_range_breakout | 0.012 | 0.041 | 1.000 |

![Correlation Matrix](correlation_matrix.png)

## Turnaround Tuesday (DAX 40 / DEUIDXEUR)

- **Data Range (UTC):** `2016-01-04 07:00:00+00:00` → `2026-11-30 23:59:00+00:00` (`3,360,036` M1 bars)
- **Max DD / Recovery:** Realized `8.08%` | Bar MTM `13.32%` | Daily EOD `10.27%` / `49d` | **Max Underwater:** `283d`
- **MAE (Avg / Worst):** `-1.16%` / `-5.75%`
- **Monte Carlo (1000 iters, IID bootstrap):** Observed DD `8.08%`, Median `10.99%`, 95% CI `[6.47%, 21.47%]`, P95 worst `19.04%`

### Monte Carlo Comparison (IID vs. Circular Block Bootstrap)

| Method | Block_Size | Observed_DD% | Median_DD% | P95_DD% | CI95_High% | Median_Ret% | Prob_Loss% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IID Bootstrap | 1 | 8.078 | 10.985 | 19.043 | 21.473 | 133.869 | 0.100 |
| Circular Block (b=5) | 5 | 8.078 | 10.464 | 16.853 | 18.417 | 133.147 | 0.000 |
| Circular Block (b=10) | 10 | 8.078 | 9.889 | 15.687 | 17.009 | 133.233 | 0.000 |

### Yearly Performance

| year | return_pct | trades | win_rate_pct | profit_factor | max_dd_pct |
| --- | --- | --- | --- | --- | --- |
| 2016 | 13.684 | 18 | 77.778 | 3.049 | 3.070 |
| 2017 | 3.089 | 16 | 75.000 | 1.805 | 1.865 |
| 2018 | -3.051 | 37 | 56.757 | 0.861 | 7.148 |
| 2019 | 7.365 | 15 | 73.333 | 4.575 | 2.218 |
| 2020 | 11.929 | 21 | 61.905 | 1.648 | 10.271 |
| 2021 | 6.362 | 19 | 52.632 | 1.728 | 6.856 |
| 2022 | 9.029 | 36 | 55.556 | 1.426 | 7.142 |
| 2023 | 5.491 | 20 | 55.000 | 1.654 | 6.424 |
| 2024 | 4.289 | 14 | 64.286 | 1.995 | 2.655 |
| 2025 | 6.767 | 18 | 66.667 | 1.851 | 5.146 |
| 2026 | 25.769 | 23 | 82.609 | 6.458 | 3.003 |

### Cost Stress Test

| cost_multiplier | total_trades | win_rate_pct | profit_factor | total_return_pct | cagr_pct | sharpe | max_dd_pct | avg_trade_bps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.000 | 237 | 64.135 | 1.956 | 157.431 | 8.863 | 1.056 | 13.154 | 41.533 |
| 1.000 | 237 | 64.135 | 1.835 | 133.912 | 7.930 | 0.955 | 13.319 | 37.472 |
| 1.500 | 237 | 64.135 | 1.777 | 122.969 | 7.467 | 0.904 | 13.401 | 35.442 |
| 2.000 | 237 | 62.869 | 1.721 | 112.537 | 7.005 | 0.854 | 13.484 | 33.413 |

### Parameter Sensitivity

| param_name | param_value | total_trades | win_rate_pct | profit_factor | total_return_pct | sharpe | sortino | max_dd_pct | cvar_5_pct | t_stat | p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sma_days | 20 | 265 | 61.509 | 1.617 | 110.698 | 0.805 | 1.316 | 15.758 | -3.280 | 2.708 | 0.007 |
| sma_days | 25 | 255 | 61.176 | 1.690 | 122.078 | 0.872 | 1.440 | 15.362 | -3.311 | 2.901 | 0.004 |
| sma_days | 30 | 254 | 62.598 | 1.787 | 134.518 | 0.945 | 1.578 | 14.672 | -3.071 | 3.206 | 0.002 |
| sma_days | 35 | 244 | 63.115 | 1.926 | 151.843 | 1.035 | 1.775 | 13.319 | -3.045 | 3.509 | 0.001 |
| sma_days | 40 | 237 | 64.135 | 1.835 | 133.912 | 0.955 | 1.611 | 13.319 | -3.136 | 3.235 | 0.001 |
| sma_days | 45 | 221 | 61.991 | 1.749 | 114.199 | 0.872 | 1.463 | 13.319 | -3.327 | 2.896 | 0.004 |
| sma_days | 50 | 221 | 63.801 | 1.876 | 138.802 | 0.994 | 1.687 | 13.319 | -3.318 | 3.285 | 0.001 |
| sma_days | 55 | 212 | 62.736 | 1.826 | 123.497 | 0.928 | 1.574 | 13.319 | -3.384 | 3.069 | 0.002 |
| sma_days | 60 | 204 | 61.275 | 1.728 | 102.591 | 0.824 | 1.384 | 13.319 | -3.362 | 2.730 | 0.007 |

![Sensitivity turnaround_tuesday](sensitivity_turnaround_tuesday.png)

## H1 Channel Breakout (Gold / XAUUSD)

- **Data Range (UTC):** `2016-01-03 23:00:00+00:00` → `2026-11-30 23:59:00+00:00` (`3,866,454` M1 bars)
- **Max DD / Recovery:** Realized `26.17%` | Bar MTM `26.33%` | Daily EOD `26.17%` / `3520d` | **Max Underwater:** `3520d`
- **MAE (Avg / Worst):** `-0.37%` / `-1.00%`
- **Monte Carlo (1000 iters, IID bootstrap):** Observed DD `26.17%`, Median `13.97%`, 95% CI `[7.75%, 27.80%]`, P95 worst `25.43%`

### Monte Carlo Comparison (IID vs. Circular Block Bootstrap)

| Method | Block_Size | Observed_DD% | Median_DD% | P95_DD% | CI95_High% | Median_Ret% | Prob_Loss% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IID Bootstrap | 1 | 26.175 | 13.972 | 25.426 | 27.803 | 16.659 | 20.200 |
| Circular Block (b=5) | 5 | 26.175 | 14.510 | 26.767 | 29.082 | 16.960 | 20.700 |
| Circular Block (b=10) | 10 | 26.175 | 15.422 | 27.750 | 31.048 | 17.420 | 20.500 |

### Yearly Performance

| year | return_pct | trades | win_rate_pct | profit_factor | max_dd_pct |
| --- | --- | --- | --- | --- | --- |
| 2016 | -4.690 | 85 | 45.882 | 0.806 | 8.659 |
| 2017 | -1.312 | 77 | 41.558 | 0.920 | 5.341 |
| 2018 | -0.229 | 58 | 51.724 | 1.022 | 3.974 |
| 2019 | -2.505 | 65 | 44.615 | 0.893 | 7.270 |
| 2020 | 3.469 | 80 | 52.500 | 1.167 | 4.025 |
| 2021 | 1.097 | 71 | 46.479 | 1.053 | 3.246 |
| 2022 | -9.448 | 89 | 42.697 | 0.632 | 9.131 |
| 2023 | -4.395 | 83 | 48.193 | 0.803 | 8.485 |
| 2024 | -1.892 | 89 | 47.191 | 0.926 | 7.137 |
| 2025 | 21.296 | 106 | 63.208 | 1.970 | 3.428 |
| 2026 | 18.908 | 97 | 59.794 | 1.869 | 2.120 |

### Cost Stress Test

| cost_multiplier | total_trades | win_rate_pct | profit_factor | total_return_pct | cagr_pct | sharpe | max_dd_pct | avg_trade_bps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.000 | 903 | 54.042 | 1.268 | 71.446 | 4.941 | 0.923 | 12.905 | 6.151 |
| 1.000 | 900 | 50.000 | 1.077 | 17.241 | 1.433 | 0.292 | 26.325 | 1.949 |
| 1.500 | 901 | 47.392 | 0.974 | -7.562 | -0.701 | -0.104 | 37.581 | -0.690 |
| 2.000 | 901 | 45.727 | 0.898 | -24.152 | -2.443 | -0.436 | 46.662 | -2.885 |

### Parameter Sensitivity

| param_name | param_value | total_trades | win_rate_pct | profit_factor | total_return_pct | sharpe | sortino | max_dd_pct | cvar_5_pct | t_stat | p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lookback_hours | 100 | 1177 | 50.467 | 1.066 | 19.151 | 0.287 | 0.485 | 26.224 | -0.579 | 0.956 | 0.339 |
| lookback_hours | 125 | 1061 | 50.707 | 1.078 | 20.908 | 0.323 | 0.547 | 27.207 | -0.576 | 1.071 | 0.285 |
| lookback_hours | 150 | 972 | 50.309 | 1.070 | 16.587 | 0.275 | 0.464 | 25.832 | -0.580 | 0.914 | 0.361 |
| lookback_hours | 175 | 900 | 50.000 | 1.077 | 17.241 | 0.292 | 0.494 | 26.325 | -0.578 | 0.968 | 0.333 |
| lookback_hours | 200 | 848 | 50.000 | 1.092 | 19.889 | 0.337 | 0.573 | 23.147 | -0.577 | 1.116 | 0.265 |
| lookback_hours | 225 | 796 | 50.754 | 1.099 | 19.898 | 0.347 | 0.586 | 20.296 | -0.574 | 1.156 | 0.248 |
| lookback_hours | 250 | 754 | 50.531 | 1.109 | 21.183 | 0.374 | 0.636 | 20.586 | -0.574 | 1.239 | 0.216 |

![Sensitivity channel_breakout](sensitivity_channel_breakout.png)

## Daily Range Breakout OCO (USD/JPY)

- **Data Range (UTC):** `2016-01-03 22:00:00+00:00` → `2026-11-30 23:59:00+00:00` (`4,065,925` M1 bars)
- **Max DD / Recovery:** Realized `10.21%` | Bar MTM `11.06%` | Daily EOD `10.21%` / `1327d` | **Max Underwater:** `1327d`
- **MAE (Avg / Worst):** `-0.22%` / `-3.96%`
- **Monte Carlo (1000 iters, IID bootstrap):** Observed DD `10.21%`, Median `12.90%`, 95% CI `[7.71%, 25.32%]`, P95 worst `22.34%`

### Monte Carlo Comparison (IID vs. Circular Block Bootstrap)

| Method | Block_Size | Observed_DD% | Median_DD% | P95_DD% | CI95_High% | Median_Ret% | Prob_Loss% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IID Bootstrap | 1 | 10.205 | 12.904 | 22.339 | 25.324 | 45.864 | 3.800 |
| Circular Block (b=5) | 5 | 10.205 | 11.915 | 20.405 | 24.064 | 42.887 | 3.200 |
| Circular Block (b=10) | 10 | 10.205 | 11.242 | 19.908 | 22.220 | 43.912 | 3.100 |

### Yearly Performance

| year | return_pct | trades | win_rate_pct | profit_factor | max_dd_pct |
| --- | --- | --- | --- | --- | --- |
| 2016 | -2.026 | 251 | 44.622 | 0.968 | 8.327 |
| 2017 | -1.523 | 256 | 43.750 | 0.963 | 5.512 |
| 2018 | 4.641 | 249 | 48.193 | 1.177 | 2.662 |
| 2019 | -3.469 | 249 | 39.357 | 0.856 | 4.863 |
| 2020 | 12.574 | 255 | 49.412 | 1.468 | 2.626 |
| 2021 | 4.938 | 258 | 46.124 | 1.209 | 1.702 |
| 2022 | 18.006 | 250 | 49.600 | 1.457 | 2.669 |
| 2023 | -3.851 | 259 | 41.313 | 0.920 | 9.366 |
| 2024 | 2.826 | 255 | 45.098 | 1.077 | 6.137 |
| 2025 | 10.074 | 255 | 50.196 | 1.270 | 3.249 |
| 2026 | -2.826 | 234 | 39.744 | 0.899 | 8.139 |

### Cost Stress Test

| cost_multiplier | total_trades | win_rate_pct | profit_factor | total_return_pct | cagr_pct | sharpe | max_dd_pct | avg_trade_bps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.000 | 2768 | 47.218 | 1.223 | 114.255 | 6.900 | 1.125 | 8.410 | 2.830 |
| 1.000 | 2771 | 45.254 | 1.103 | 43.673 | 3.224 | 0.551 | 11.055 | 1.384 |
| 1.500 | 2772 | 44.553 | 1.043 | 15.512 | 1.271 | 0.238 | 15.324 | 0.596 |
| 2.000 | 2773 | 43.743 | 0.984 | -8.262 | -0.752 | -0.094 | 21.122 | -0.235 |

### Parameter Sensitivity

| param_name | param_value | total_trades | win_rate_pct | profit_factor | total_return_pct | sharpe | sortino | max_dd_pct | cvar_5_pct | t_stat | p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| range_hours | 4 | 2820 | 41.135 | 1.058 | 22.892 | 0.327 | 0.576 | 12.169 | -0.609 | 1.104 | 0.270 |
| range_hours | 5 | 2799 | 44.230 | 1.105 | 45.958 | 0.565 | 0.970 | 13.896 | -0.639 | 1.910 | 0.056 |
| range_hours | 6 | 2771 | 45.254 | 1.103 | 43.673 | 0.551 | 0.906 | 11.055 | -0.670 | 1.863 | 0.063 |
| range_hours | 7 | 2749 | 46.017 | 1.096 | 38.937 | 0.515 | 0.827 | 11.346 | -0.680 | 1.741 | 0.082 |
| range_hours | 8 | 2726 | 46.038 | 1.070 | 26.169 | 0.387 | 0.625 | 12.601 | -0.669 | 1.309 | 0.191 |

![Sensitivity daily_range_breakout](sensitivity_daily_range_breakout.png)
