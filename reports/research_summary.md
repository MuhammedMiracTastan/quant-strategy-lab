# Quantitative M1 Backtest & Robustness Report

- **Broker Server Timezone:** `Europe/Athens` (EET/EEST, DST-aware)
- **Baseline Cost Multiplier:** `1.0x`
- **Intra-Bar Execution Rule:** Conservative (SL always precedes TP on the same M1 bar)

## Overview KPIs

| strategy | symbol | bars | trades | win_rate | profit_factor | total_return | sharpe | sortino | calmar | max_dd | bar_dd | cvar_5 | t_stat | p_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| turnaround_tuesday | DEUIDXEUR | 3360036 | 237 | 64.14% | 1.85 | 136.35% | 0.97 | 1.63 | 0.60 | 13.30% | 13.30% | -3.13% | 3.27 | 0.0012 |
| channel_breakout | XAUUSD | 3866454 | 903 | 50.50% | 1.11 | 25.88% | 0.41 | 0.70 | 0.10 | 21.43% | 21.43% | -0.57% | 1.37 | 0.1722 |
| daily_range_breakout | USDJPY | 4065925 | 2768 | 45.05% | 1.07 | 28.73% | 0.39 | 0.64 | 0.17 | 13.49% | 13.49% | -0.68% | 1.33 | 0.1839 |
| PORTFOLIO (Risk-Parity) | ALL | - | - | - | - | 142.09% | 0.81 | 1.34 | 0.60 | 13.33% | 13.33% | - | - | - |

## Portfolio Charts

![Equity Curves](equity_curves.png)

![Drawdowns](drawdowns.png)

![Cost Stress](cost_stress.png)

![Monte Carlo Bootstrap](monte_carlo.png)

## Daily Return Correlation Matrix

| strategy | turnaround_tuesday | channel_breakout | daily_range_breakout |
| --- | --- | --- | --- |
| turnaround_tuesday | 1.000 | 0.015 | 0.011 |
| channel_breakout | 0.015 | 1.000 | 0.043 |
| daily_range_breakout | 0.011 | 0.043 | 1.000 |

![Correlation Matrix](correlation_matrix.png)

## Turnaround Tuesday (DAX 40 / DEUIDXEUR)

- **Data Range (UTC):** `2016-01-04 07:00:00+00:00` → `2026-11-30 23:59:00+00:00` (`3,360,036` M1 bars)
- **Max DD / Recovery:** `13.30%` (bar MTM: `13.30%`) / `49d`
- **MAE (Avg / Worst):** `-1.14%` / `-5.73%`
- **Monte Carlo (1000 iters, bootstrap):** Observed DD `8.06%`, Median `10.91%`, 95% CI `[6.45%, 21.30%]`, P95 worst `18.98%`

### Yearly Performance

| year | return_pct | trades | win_rate_pct | profit_factor | max_dd_pct |
| --- | --- | --- | --- | --- | --- |
| 2016.000 | 13.625 | 18.000 | 77.778 | 3.037 | 3.074 |
| 2017.000 | 3.104 | 16.000 | 75.000 | 1.809 | 1.857 |
| 2018.000 | -2.948 | 37.000 | 56.757 | 0.866 | 7.115 |
| 2019.000 | 7.455 | 15.000 | 73.333 | 4.661 | 2.203 |
| 2020.000 | 12.142 | 21.000 | 61.905 | 1.659 | 10.251 |
| 2021.000 | 6.459 | 19.000 | 52.632 | 1.742 | 6.805 |
| 2022.000 | 9.246 | 36.000 | 55.556 | 1.437 | 7.127 |
| 2023.000 | 5.584 | 20.000 | 55.000 | 1.667 | 6.400 |
| 2024.000 | 4.362 | 14.000 | 64.286 | 2.018 | 2.634 |
| 2025.000 | 6.948 | 18.000 | 66.667 | 1.879 | 5.111 |
| 2026.000 | 25.866 | 23.000 | 82.609 | 6.482 | 2.999 |

### Cost Stress Test

| cost_multiplier | total_trades | win_rate_pct | profit_factor | total_return_pct | cagr_pct | sharpe | max_dd_pct | avg_trade_bps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.000 | 237.000 | 64.135 | 1.956 | 157.431 | 8.863 | 1.056 | 13.154 | 41.533 |
| 1.000 | 237.000 | 64.135 | 1.847 | 136.350 | 8.031 | 0.966 | 13.300 | 37.914 |
| 1.500 | 237.000 | 64.135 | 1.795 | 126.464 | 7.617 | 0.920 | 13.373 | 36.105 |
| 2.000 | 237.000 | 62.869 | 1.744 | 116.989 | 7.205 | 0.875 | 13.446 | 34.296 |

### Parameter Sensitivity

| param_name | param_value | total_trades | win_rate_pct | profit_factor | total_return_pct | sharpe | sortino | max_dd_pct | cvar_5_pct | t_stat | p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sma_days | 20 | 265 | 61.509 | 1.627 | 112.852 | 0.815 | 1.334 | 15.698 | -3.276 | 2.741 | 0.007 |
| sma_days | 25 | 255 | 61.176 | 1.700 | 124.473 | 0.883 | 1.460 | 15.303 | -3.308 | 2.935 | 0.004 |
| sma_days | 30 | 254 | 62.598 | 1.799 | 137.079 | 0.956 | 1.599 | 14.618 | -3.067 | 3.243 | 0.001 |
| sma_days | 35 | 244 | 63.115 | 1.939 | 154.364 | 1.045 | 1.795 | 13.300 | -3.042 | 3.543 | 0.000 |
| sma_days | 40 | 237 | 64.135 | 1.847 | 136.350 | 0.966 | 1.631 | 13.300 | -3.133 | 3.270 | 0.001 |
| sma_days | 45 | 221 | 61.991 | 1.762 | 116.419 | 0.883 | 1.484 | 13.300 | -3.323 | 2.931 | 0.004 |
| sma_days | 50 | 221 | 63.801 | 1.890 | 141.457 | 1.005 | 1.709 | 13.300 | -3.314 | 3.322 | 0.001 |
| sma_days | 55 | 212 | 62.736 | 1.839 | 125.963 | 0.940 | 1.597 | 13.300 | -3.380 | 3.106 | 0.002 |
| sma_days | 60 | 204 | 61.275 | 1.742 | 104.869 | 0.836 | 1.407 | 13.300 | -3.358 | 2.769 | 0.006 |

![Sensitivity turnaround_tuesday](sensitivity_turnaround_tuesday.png)

## H1 Channel Breakout (Gold / XAUUSD)

- **Data Range (UTC):** `2016-01-03 23:00:00+00:00` → `2026-11-30 23:59:00+00:00` (`3,866,454` M1 bars)
- **Max DD / Recovery:** `21.43%` (bar MTM: `21.43%`) / `3418d`
- **MAE (Avg / Worst):** `-0.35%` / `-0.98%`
- **Monte Carlo (1000 iters, bootstrap):** Observed DD `21.27%`, Median `12.61%`, 95% CI `[6.97%, 25.39%]`, P95 worst `22.24%`

### Yearly Performance

| year | return_pct | trades | win_rate_pct | profit_factor | max_dd_pct |
| --- | --- | --- | --- | --- | --- |
| 2016.000 | -4.037 | 84.000 | 48.810 | 0.825 | 7.955 |
| 2017.000 | -2.149 | 77.000 | 42.857 | 0.878 | 5.939 |
| 2018.000 | -0.146 | 59.000 | 50.847 | 1.027 | 4.560 |
| 2019.000 | -1.076 | 65.000 | 44.615 | 0.967 | 6.509 |
| 2020.000 | 3.368 | 81.000 | 51.852 | 1.160 | 4.741 |
| 2021.000 | 2.157 | 71.000 | 47.887 | 1.111 | 2.933 |
| 2022.000 | -8.359 | 89.000 | 42.697 | 0.665 | 8.066 |
| 2023.000 | -3.673 | 83.000 | 48.193 | 0.832 | 8.271 |
| 2024.000 | 0.428 | 89.000 | 49.438 | 1.026 | 6.125 |
| 2025.000 | 22.527 | 107.000 | 63.551 | 2.038 | 3.425 |
| 2026.000 | 18.311 | 98.000 | 58.163 | 1.866 | 2.063 |

### Cost Stress Test

| cost_multiplier | total_trades | win_rate_pct | profit_factor | total_return_pct | cagr_pct | sharpe | max_dd_pct | avg_trade_bps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.000 | 903.000 | 54.042 | 1.268 | 71.446 | 4.941 | 0.923 | 12.905 | 6.151 |
| 1.000 | 903.000 | 50.498 | 1.111 | 25.877 | 2.080 | 0.412 | 21.434 | 2.728 |
| 1.500 | 903.000 | 48.837 | 1.040 | 7.853 | 0.679 | 0.153 | 30.451 | 1.017 |
| 2.000 | 903.000 | 46.622 | 0.974 | -7.593 | -0.704 | -0.106 | 38.615 | -0.695 |

### Parameter Sensitivity

| param_name | param_value | total_trades | win_rate_pct | profit_factor | total_return_pct | sharpe | sortino | max_dd_pct | cvar_5_pct | t_stat | p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lookback_hours | 100 | 1179 | 51.060 | 1.115 | 36.418 | 0.483 | 0.832 | 20.841 | -0.570 | 1.618 | 0.106 |
| lookback_hours | 125 | 1062 | 51.412 | 1.123 | 34.671 | 0.488 | 0.842 | 22.213 | -0.569 | 1.630 | 0.103 |
| lookback_hours | 150 | 973 | 50.874 | 1.115 | 29.065 | 0.440 | 0.757 | 20.538 | -0.572 | 1.462 | 0.144 |
| lookback_hours | 175 | 903 | 50.498 | 1.111 | 25.877 | 0.412 | 0.705 | 21.434 | -0.572 | 1.366 | 0.172 |
| lookback_hours | 200 | 851 | 50.411 | 1.121 | 26.678 | 0.432 | 0.745 | 17.996 | -0.571 | 1.435 | 0.152 |
| lookback_hours | 225 | 799 | 51.064 | 1.131 | 26.734 | 0.446 | 0.764 | 17.046 | -0.567 | 1.491 | 0.136 |
| lookback_hours | 250 | 757 | 50.727 | 1.137 | 26.798 | 0.457 | 0.786 | 18.404 | -0.567 | 1.518 | 0.130 |

![Sensitivity channel_breakout](sensitivity_channel_breakout.png)

## Daily Range Breakout OCO (USD/JPY)

- **Data Range (UTC):** `2016-01-03 22:00:00+00:00` → `2026-11-30 23:59:00+00:00` (`4,065,925` M1 bars)
- **Max DD / Recovery:** `13.49%` (bar MTM: `13.49%`) / `1828d`
- **MAE (Avg / Worst):** `-0.22%` / `-3.96%`
- **Monte Carlo (1000 iters, bootstrap):** Observed DD `12.58%`, Median `14.68%`, 95% CI `[8.06%, 27.11%]`, P95 worst `25.43%`

### Yearly Performance

| year | return_pct | trades | win_rate_pct | profit_factor | max_dd_pct |
| --- | --- | --- | --- | --- | --- |
| 2016.000 | -2.426 | 250.000 | 45.200 | 0.960 | 8.754 |
| 2017.000 | -2.131 | 256.000 | 43.359 | 0.946 | 6.240 |
| 2018.000 | 3.129 | 249.000 | 47.390 | 1.118 | 3.343 |
| 2019.000 | -4.645 | 248.000 | 39.113 | 0.810 | 5.335 |
| 2020.000 | 11.003 | 255.000 | 49.020 | 1.402 | 2.771 |
| 2021.000 | 3.249 | 258.000 | 45.349 | 1.135 | 1.785 |
| 2022.000 | 16.829 | 250.000 | 49.600 | 1.423 | 2.766 |
| 2023.000 | -4.556 | 259.000 | 41.313 | 0.904 | 9.809 |
| 2024.000 | 2.008 | 254.000 | 44.882 | 1.056 | 6.303 |
| 2025.000 | 9.300 | 255.000 | 50.196 | 1.249 | 3.290 |
| 2026.000 | -3.793 | 234.000 | 39.744 | 0.866 | 8.745 |

### Cost Stress Test

| cost_multiplier | total_trades | win_rate_pct | profit_factor | total_return_pct | cagr_pct | sharpe | max_dd_pct | avg_trade_bps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.000 | 2768.000 | 47.218 | 1.223 | 114.255 | 6.900 | 1.125 | 8.410 | 2.830 |
| 1.000 | 2768.000 | 45.051 | 1.072 | 28.731 | 2.236 | 0.393 | 13.495 | 0.989 |
| 1.500 | 2768.000 | 44.328 | 1.005 | -0.219 | -0.019 | 0.027 | 20.104 | 0.069 |
| 2.000 | 2768.000 | 43.497 | 0.942 | -22.661 | -2.225 | -0.339 | 29.007 | -0.852 |

### Parameter Sensitivity

| param_name | param_value | total_trades | win_rate_pct | profit_factor | total_return_pct | sharpe | sortino | max_dd_pct | cvar_5_pct | t_stat | p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| range_hours | 4 | 2819 | 41.043 | 1.031 | 10.710 | 0.177 | 0.308 | 13.052 | -0.613 | 0.597 | 0.551 |
| range_hours | 5 | 2797 | 44.119 | 1.076 | 31.299 | 0.415 | 0.705 | 15.025 | -0.644 | 1.404 | 0.161 |
| range_hours | 6 | 2768 | 45.051 | 1.072 | 28.731 | 0.393 | 0.639 | 13.495 | -0.675 | 1.329 | 0.184 |
| range_hours | 7 | 2745 | 45.719 | 1.062 | 23.161 | 0.337 | 0.535 | 12.545 | -0.685 | 1.139 | 0.255 |
| range_hours | 8 | 2720 | 45.699 | 1.040 | 13.460 | 0.223 | 0.356 | 13.016 | -0.675 | 0.755 | 0.451 |

![Sensitivity daily_range_breakout](sensitivity_daily_range_breakout.png)
