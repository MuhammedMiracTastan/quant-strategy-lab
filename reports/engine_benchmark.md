# Simulation Engine Benchmark (`Pure Python` vs. `Numba JIT` vs. `C++20 pybind11`)

- **C++20 Compiler:** `MSVC 1944 (C++20 /O2 /fp:precise)`
- **Aggregate Portfolio Bars:** `11,292,415` M1 bars (`DEUIDXEUR` + `XAUUSD Gold V3` + `USDJPY`)
- **Methodology:** Warm runs = median of `5` consecutive executions on full contiguous NumPy arrays (GIL released inside C++20). Pure Python measured on a `200,000`-bar representative slice per instrument (`3` repeats median) and linearly extrapolated to full bar counts.
- **Cold Start (DEUIDXEUR 3.36M bars, fresh subprocess):** Numba JIT Cold = **`7116.3 ms`** vs. C++20 Import + First Run = **`34.5 ms`** (**`206.4x` faster cold start**).

## 1. Aggregate Benchmark (`11,292,415` M1 Bars)

| Engine | Bars | Time_11_29M_ms | Throughput_Mbars_s | Speedup_vs_Python | Speedup_vs_Numba_Warm |
| --- | --- | --- | --- | --- | --- |
| Pure Python (200k extrap.) | 11,292,415 | 30697.31 | 0.37 | 1.00 | 0.00 |
| Numba JIT (Cold) | 11,292,415 | 7205.96 | 1.57 | 4.26 | 0.02 |
| Numba JIT (Warm) | 11,292,415 | 116.12 | 97.25 | 264.36 | 1.00 |
| C++20 pybind11 (Warm) | 11,292,415 | 123.76 | 91.24 | 248.04 | 0.94 |

## 2. Per-Dataset Breakdown

| Dataset | Bars | Py_200k_ms | Py_Throughput_M_s | Py_Extrap_Full_ms | Numba_Warm_ms | Numba_M_s | Cpp20_Warm_ms | Cpp20_M_s | Speedup_Cpp_vs_Py | Speedup_Cpp_vs_Numba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DEUIDXEUR (DAX_NoSL) | 3,360,036 | 494.66 | 0.40 | 8310.29 | 26.51 | 126.75 | 32.75 | 102.60 | 253.76 | 0.81 |
| XAUUSD (Baseline H1) | 3,866,454 | 436.83 | 0.46 | 8444.83 | 33.84 | 114.24 | 37.27 | 103.74 | 226.59 | 0.91 |
| XAUUSD (Gold V3) | 3,866,454 | 370.07 | 0.54 | 7154.30 | 31.74 | 121.82 | 34.36 | 112.52 | 208.19 | 0.92 |
| USDJPY (DRB OCO) | 4,065,925 | 766.31 | 0.26 | 15578.89 | 57.87 | 70.26 | 56.65 | 71.77 | 275.01 | 1.02 |

![Engine Benchmark](engine_benchmark.png)
