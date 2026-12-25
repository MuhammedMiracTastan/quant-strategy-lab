# Simulation Engine Benchmark (`Pure Python` vs. `Numba JIT` vs. `C++20 pybind11`)

- **C++20 Compiler:** `MSVC 1944 (C++20 /O2 /fp:precise)`
- **Aggregate Portfolio Bars:** `11,292,415` M1 bars (`DEUIDXEUR` + `XAUUSD Gold V3` + `USDJPY`)
- **Methodology:** Warm runs = median of `5` consecutive executions on full contiguous NumPy arrays (GIL released inside C++20). Pure Python measured on a `200,000`-bar representative slice per instrument (`3` repeats median) and linearly extrapolated to full bar counts.
- **Cold Start (DEUIDXEUR 3.36M bars, fresh subprocess):** Numba JIT Cold = **`8101.2 ms`** vs. C++20 Import + First Run = **`34.5 ms`** (**`234.9x` faster cold start**).

## 1. Aggregate Benchmark (`11,292,415` M1 Bars)

| Engine | Bars | Time_11_29M_ms | Throughput_Mbars_s | Speedup_vs_Python | Speedup_vs_Numba_Warm |
| --- | --- | --- | --- | --- | --- |
| Pure Python (200k extrap.) | 11,292,415 | 32362.42 | 0.35 | 1.00 | 0.00 |
| Numba JIT (Cold) | 11,292,415 | 8185.42 | 1.38 | 3.95 | 0.01 |
| Numba JIT (Warm) | 11,292,415 | 112.57 | 100.32 | 287.50 | 1.00 |
| C++20 pybind11 (Warm) | 11,292,415 | 132.11 | 85.47 | 244.96 | 0.85 |

## 2. Per-Dataset Breakdown

| Dataset | Bars | Py_200k_ms | Py_Throughput_M_s | Py_Extrap_Full_ms | Numba_Warm_ms | Numba_M_s | Cpp20_Warm_ms | Cpp20_M_s | Speedup_Cpp_vs_Py | Speedup_Cpp_vs_Numba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DEUIDXEUR (DAX_NoSL) | 3,360,036 | 481.30 | 0.42 | 8085.95 | 28.38 | 118.41 | 31.96 | 105.14 | 253.02 | 0.89 |
| XAUUSD (Baseline H1) | 3,866,454 | 441.51 | 0.45 | 8535.41 | 43.86 | 88.16 | 43.91 | 88.05 | 194.38 | 1.00 |
| XAUUSD (Gold V3) | 3,866,454 | 385.37 | 0.52 | 7450.08 | 29.71 | 130.15 | 37.17 | 104.03 | 200.45 | 0.80 |
| USDJPY (DRB OCO) | 4,065,925 | 852.84 | 0.23 | 17337.94 | 54.48 | 74.63 | 62.99 | 64.55 | 275.25 | 0.86 |

![Engine Benchmark](engine_benchmark.png)
