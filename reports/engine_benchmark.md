# Simulation Engine Benchmark (`Pure Python` vs. `Numba JIT` vs. `C++20 pybind11` & `std::jthread` Batch)

- **C++20 Compiler:** `MSVC 1950 (C++20 /O2 /fp:precise /W4)` (`16` logical cores)
- **Aggregate Portfolio Bars:** `11,292,415` M1 bars (`DEUIDXEUR` + `XAUUSD Gold V3` + `USDJPY`)
- **Methodology:** Single-core warm runs = median of `5` consecutive executions (GIL released inside C++20). Pure Python measured on a `200,000`-bar representative slice per instrument (`3` repeats median) and linearly extrapolated. Batch sweep = median of `3` runs; bootstrap = median of `5` runs.
- **Cold Start (DEUIDXEUR 3.36M bars, fresh subprocess):** Numba JIT Cold = **`2872.3 ms`** vs. C++20 Import + First Run = **`2.7 ms`** (**`1066.6x` faster cold start**).
- **Parity Verification:** All 60 batch sweep tasks match Numba to `atol=1e-12` (`1T` vs `16T` bit-for-bit equal). Bootstrap `1T` vs `16T` is bit-for-bit equal (`SplitMix64` per-iteration deterministic seeds).

## 1. Single-Core Aggregate Benchmark (`11,292,415` M1 Bars)

| Engine | Bars | Time_11_29M_ms | Throughput_Mbars_s | Speedup_vs_Python | Speedup_vs_Numba_Warm |
| --- | --- | --- | --- | --- | --- |
| Pure Python (200k extrap.) | 11,292,415 | 12446.42 | 0.91 | 1.00 | 0.00 |
| Numba JIT (Cold) | 11,292,415 | 2908.92 | 3.88 | 4.28 | 0.02 |
| Numba JIT (Warm) | 11,292,415 | 47.66 | 236.93 | 261.15 | 1.00 |
| C++20 pybind11 (Warm) | 11,292,415 | 9.10 | 1240.45 | 1367.21 | 5.24 |

## 2. Single-Core Per-Dataset Breakdown

| Dataset | Bars | Py_200k_ms | Py_Throughput_M_s | Py_Extrap_Full_ms | Numba_Warm_ms | Numba_M_s | Cpp20_Warm_ms | Cpp20_M_s | Speedup_Cpp_vs_Py | Speedup_Cpp_vs_Numba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DEUIDXEUR (DAX_NoSL) | 3,360,036 | 189.08 | 1.06 | 3176.57 | 10.99 | 305.66 | 1.43 | 2351.98 | 2223.56 | 7.69 |
| XAUUSD (Baseline H1) | 3,866,454 | 184.09 | 1.09 | 3558.86 | 14.05 | 275.23 | 2.33 | 1656.22 | 1524.46 | 6.02 |
| XAUUSD (Gold V3) | 3,866,454 | 157.59 | 1.27 | 3046.53 | 13.20 | 292.86 | 1.68 | 2297.49 | 1810.29 | 7.85 |
| USDJPY (DRB OCO) | 4,065,925 | 314.65 | 0.64 | 6396.67 | 23.47 | 173.27 | 5.99 | 678.56 | 1067.54 | 3.92 |

## 3. 60-Variant M1 Parameter Sweep (`XAUUSD` `3,866,454` bars × `60` = `231,987,240` bar-evals)

| Engine | Bar_Evaluations | Time_ms | Throughput_Gbars_s | Speedup_vs_Numba | Speedup_vs_Cpp1T |
| --- | --- | --- | --- | --- | --- |
| Numba JIT (Seq, 1T) | 231,987,240 | 899.69 | 0.26 | 1.00 | 0.14 |
| C++20 Batch (1T) | 231,987,240 | 127.96 | 1.81 | 7.03 | 1.00 |
| C++20 Batch (jthread, 16T) | 231,987,240 | 21.52 | 10.78 | 41.80 | 5.95 |

## 4. 10,000-Iteration Circular Block Bootstrap (`block_size=5`, `T=2,817` real `XAUUSD` daily returns)

| Engine | Iterations | Series_Len | Time_ms | Speedup_vs_Python | Speedup_vs_Cpp1T |
| --- | --- | --- | --- | --- | --- |
| Python / NumPy (Vec) | 10,000 | 2,817 | 880.89 | 1.00 | 0.04 |
| C++20 Bootstrap (1T) | 10,000 | 2,817 | 33.72 | 26.12 | 1.00 |
| C++20 Bootstrap (jthread, 16T) | 10,000 | 2,817 | 6.60 | 133.44 | 5.11 |

![Engine Benchmark](engine_benchmark.png)
