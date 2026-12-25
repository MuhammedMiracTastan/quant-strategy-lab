"""Engine performance benchmark: Pure Python vs Numba (Cold/Warm) vs C++20 pybind11.

Benchmarks real 11-year M1 datasets (11,292,415 total bars):
  - DEUIDXEUR (3.36M bars) — Turnaround Tuesday
  - XAUUSD (3.87M bars) — Baseline H1 Channel Breakout & Gold V3 (M1 + VolFilter)
  - USDJPY (4.07M bars) — Daily Range Breakout OCO

Outputs
-------
- ``reports/engine_benchmark.md``
- ``reports/engine_benchmark.png``
"""

from __future__ import annotations

import statistics
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loader import dataframe_to_arrays, load_m1_parquet
from engine.costs import get_cost_spec
from engine.simulator import HAS_CPP_BACKEND, _cpp_sim, build_effective_ask_arrays, simulate_core
from engine.timezone import DEFAULT_SERVER_TZ, utc_ns_to_server_components
from research.gold_deep_dive import compute_causal_h1_features
from research.gold_m1_validation import build_m1_volfilter_signals
from strategies import (
    channel_breakout_signals,
    daily_range_breakout_signals,
    turnaround_tuesday_signals,
)

_DATA_DIR = Path("data/parquet")
_REPORTS_DIR = Path("reports")
_PY_SLICE_BARS = 200_000
_WARM_REPEATS = 5
_PY_REPEATS = 3


def _make_kernel_args(arrays, st, sig, cost_spec):
    base_spread_price = float(cost_spec.spread_pts * cost_spec.point_size)
    _, slip_p, comm_r, sw_l, sw_s, sw_3x = cost_spec.to_kernel_params(1.0)
    ask_o, ask_h, ask_l, ask_c = build_effective_ask_arrays(arrays, base_spread_price, 1.0)
    return (
        np.ascontiguousarray(arrays["timestamps_ns"], dtype=np.int64),
        np.ascontiguousarray(arrays["open"], dtype=np.float64),
        np.ascontiguousarray(arrays["high"], dtype=np.float64),
        np.ascontiguousarray(arrays["low"], dtype=np.float64),
        np.ascontiguousarray(arrays["close"], dtype=np.float64),
        ask_o, ask_h, ask_l, ask_c,
        np.ascontiguousarray(st.server_date_id, dtype=np.int32),
        np.ascontiguousarray(st.weekday, dtype=np.int8),
        np.ascontiguousarray(sig.action_type, dtype=np.int8),
        np.ascontiguousarray(sig.buy_stop_price, dtype=np.float64),
        np.ascontiguousarray(sig.sell_stop_price, dtype=np.float64),
        np.ascontiguousarray(sig.long_sl_price, dtype=np.float64),
        np.ascontiguousarray(sig.long_tp_price, dtype=np.float64),
        np.ascontiguousarray(sig.short_sl_price, dtype=np.float64),
        np.ascontiguousarray(sig.short_tp_price, dtype=np.float64),
        np.ascontiguousarray(sig.trail_activation_dist, dtype=np.float64),
        np.ascontiguousarray(sig.trail_offset_dist, dtype=np.float64),
        np.ascontiguousarray(sig.force_exit, dtype=np.int8),
        np.ascontiguousarray(sig.cancel_pending, dtype=np.int8),
        slip_p, comm_r, sw_l, sw_s, sw_3x,
    )


def _measure_median_ms(fn, args, repeats: int) -> float:
    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times_ms))


def _measure_cold_numba_ms(parquet_path: Path, symbol: str) -> float:
    """Measure cold Numba compile + first run in a fresh subprocess (no JIT cache)."""
    code = (
        "import time; "
        "from data.loader import load_m1_parquet, dataframe_to_arrays; "
        "from engine.timezone import utc_ns_to_server_components; "
        "from engine.costs import get_cost_spec; "
        "from engine.simulator import build_effective_ask_arrays, simulate_core; "
        "from strategies import turnaround_tuesday_signals; "
        f"df=load_m1_parquet('{parquet_path.as_posix()}'); "
        "a=dataframe_to_arrays(df); st=utc_ns_to_server_components(a['timestamps_ns']); "
        "sig=turnaround_tuesday_signals(a,st,40); "
        f"cs=get_cost_spec('{symbol}'); sp=float(cs.spread_pts*cs.point_size); "
        "c=cs.to_kernel_params(1.0)[1:]; "
        "ao,ah,al,ac=build_effective_ask_arrays(a,sp,1.0); "
        "t0=time.perf_counter(); "
        "simulate_core(a['timestamps_ns'],a['open'],a['high'],a['low'],a['close'],ao,ah,al,ac,"
        "st.server_date_id,st.weekday,sig.action_type,sig.buy_stop_price,sig.sell_stop_price,"
        "sig.long_sl_price,sig.long_tp_price,sig.short_sl_price,sig.short_tp_price,"
        "sig.trail_activation_dist,sig.trail_offset_dist,sig.force_exit,sig.cancel_pending,*c); "
        "print(f'{(time.perf_counter()-t0)*1000.0:.3f}')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(proc.stdout.strip().splitlines()[-1])


def _measure_cold_cpp_ms(parquet_path: Path, symbol: str) -> float:
    """Measure fresh subprocess C++20 import + first run latency."""
    code = (
        "import time; "
        "from data.loader import load_m1_parquet, dataframe_to_arrays; "
        "from engine.timezone import utc_ns_to_server_components; "
        "from engine.costs import get_cost_spec; "
        "from engine.simulator import build_effective_ask_arrays; "
        "from strategies import turnaround_tuesday_signals; "
        f"df=load_m1_parquet('{parquet_path.as_posix()}'); "
        "a=dataframe_to_arrays(df); st=utc_ns_to_server_components(a['timestamps_ns']); "
        "sig=turnaround_tuesday_signals(a,st,40); "
        f"cs=get_cost_spec('{symbol}'); sp=float(cs.spread_pts*cs.point_size); "
        "c=cs.to_kernel_params(1.0)[1:]; "
        "ao,ah,al,ac=build_effective_ask_arrays(a,sp,1.0); "
        "t0=time.perf_counter(); "
        "from engine import _cpp_simulator; "
        "_cpp_simulator.simulate_core(a['timestamps_ns'],a['open'],a['high'],a['low'],a['close'],ao,ah,al,ac,"
        "st.server_date_id,st.weekday,sig.action_type,sig.buy_stop_price,sig.sell_stop_price,"
        "sig.long_sl_price,sig.long_tp_price,sig.short_sl_price,sig.short_tp_price,"
        "sig.trail_activation_dist,sig.trail_offset_dist,sig.force_exit,sig.cancel_pending,*c); "
        "print(f'{(time.perf_counter()-t0)*1000.0:.3f}')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(proc.stdout.strip().splitlines()[-1])


def _plot_benchmark(summary_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    engines = summary_df["Engine"].tolist()
    x = np.arange(len(engines))
    colors = ["#a0aec0", "#dd6b20", "#3182ce", "#2f855a"][: len(engines)]

    tp_vals = summary_df["Throughput_Mbars_s"].to_numpy(dtype=np.float64)
    bars1 = ax1.bar(x, tp_vals, color=colors, width=0.58, alpha=0.92)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(engines, rotation=15, ha="right", fontsize=8.8)
    ax1.set_ylabel("Throughput (M bars / sec, log scale)")
    ax1.set_title("Aggregate Throughput (11.29M M1 Bars, Log Scale)")
    ax1.grid(True, axis="y", alpha=0.28)
    for b, v in zip(bars1, tp_vals):
        ax1.text(b.get_x() + b.get_width() / 2.0, v * 1.18, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ms_vals = summary_df["Time_11_29M_ms"].to_numpy(dtype=np.float64)
    bars2 = ax2.bar(x, ms_vals, color=colors, width=0.58, alpha=0.92)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(engines, rotation=15, ha="right", fontsize=8.8)
    ax2.set_ylabel("Wall-Clock Time for 11.29M Bars (ms, log scale)")
    ax2.set_title("Aggregate Execution Latency (ms, Log Scale)")
    ax2.grid(True, axis="y", alpha=0.28)
    for b, v in zip(bars2, ms_vals):
        lbl = f"{v / 1000:.1f}s" if v >= 1000.0 else f"{v:.1f}ms"
        ax2.text(b.get_x() + b.get_width() / 2.0, v * 1.18, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    if not HAS_CPP_BACKEND:
        raise RuntimeError("C++20 backend not built; run `python setup.py build_ext --inplace` first.")

    compiler = _cpp_sim.compiler_info()
    print(f"Benchmarking C++20 backend: {compiler}", flush=True)

    # Load all 3 datasets once
    datasets = []
    dax_df = load_m1_parquet(_DATA_DIR / "DEUIDXEUR_M1.parquet")
    dax_a = dataframe_to_arrays(dax_df)
    dax_st = utc_ns_to_server_components(dax_a["timestamps_ns"], DEFAULT_SERVER_TZ)
    dax_sig = turnaround_tuesday_signals(dax_a, dax_st, sma_days=40)
    dax_args = _make_kernel_args(dax_a, dax_st, dax_sig, get_cost_spec("DEUIDXEUR"))
    datasets.append(("DEUIDXEUR (DAX_NoSL)", len(dax_df), dax_args))
    del dax_df

    gold_df = load_m1_parquet(_DATA_DIR / "XAUUSD_M1.parquet")
    gold_a = dataframe_to_arrays(gold_df)
    gold_st = utc_ns_to_server_components(gold_a["timestamps_ns"], DEFAULT_SERVER_TZ)
    gold_h1_sig = channel_breakout_signals(gold_a, gold_st, lookback_hours=175)
    gold_h1_args = _make_kernel_args(gold_a, gold_st, gold_h1_sig, get_cost_spec("XAUUSD"))
    h1_feat = compute_causal_h1_features(gold_a, lookback_hours=175)
    gold_v3_sig = build_m1_volfilter_signals(gold_a, h1_feat, sl_pct=0.005, trail_act_pct=0.005, trail_off_pct=0.005)
    gold_v3_args = _make_kernel_args(gold_a, gold_st, gold_v3_sig, get_cost_spec("XAUUSD"))
    datasets.append(("XAUUSD (Baseline H1)", len(gold_df), gold_h1_args))
    datasets.append(("XAUUSD (Gold V3)", len(gold_df), gold_v3_args))
    del gold_df

    jpy_df = load_m1_parquet(_DATA_DIR / "USDJPY_M1.parquet")
    jpy_a = dataframe_to_arrays(jpy_df)
    jpy_st = utc_ns_to_server_components(jpy_a["timestamps_ns"], DEFAULT_SERVER_TZ)
    jpy_sig = daily_range_breakout_signals(jpy_a, jpy_st, range_hours=6)
    jpy_args = _make_kernel_args(jpy_a, jpy_st, jpy_sig, get_cost_spec("USDJPY"))
    datasets.append(("USDJPY (DRB OCO)", len(jpy_df), jpy_args))
    del jpy_df

    # Cold latencies (fresh subprocesses on DEUIDXEUR 3.36M bars)
    print("Measuring cold Numba & C++20 latencies ...", flush=True)
    cold_numba_ms = _measure_cold_numba_ms(_DATA_DIR / "DEUIDXEUR_M1.parquet", "DEUIDXEUR")
    cold_cpp_ms = _measure_cold_cpp_ms(_DATA_DIR / "DEUIDXEUR_M1.parquet", "DEUIDXEUR")

    # Warmup both kernels in current process
    simulate_core(*dax_args)
    _cpp_sim.simulate_core(*dax_args)

    # Pure Python measured on 200k-bar representative slice per unique dataset
    py_total_bars_extrap = 0
    py_slice_bars_tot = 0
    py_slice_ms_tot = 0.0
    per_ds_rows = []
    agg_bars_3 = 0
    agg_nb_ms_3 = 0.0
    agg_cpp_ms_3 = 0.0

    for label, n_bars, args in datasets:
        nb_ms = _measure_median_ms(simulate_core, args, _WARM_REPEATS)
        cpp_ms = _measure_median_ms(_cpp_sim.simulate_core, args, _WARM_REPEATS)

        # Slice first 200k bars for Pure Python timing
        sl_n = min(_PY_SLICE_BARS, n_bars)
        py_args = tuple(a[:sl_n] if isinstance(a, np.ndarray) else a for a in args)
        py_sl_ms = _measure_median_ms(simulate_core.py_func, py_args, _PY_REPEATS)
        py_tp = (sl_n / 1e6) / (py_sl_ms / 1000.0)
        py_extrap_ms = (n_bars / 1e6) / py_tp * 1000.0

        nb_tp = (n_bars / 1e6) / (nb_ms / 1000.0)
        cpp_tp = (n_bars / 1e6) / (cpp_ms / 1000.0)
        per_ds_rows.append(
            {
                "Dataset": label,
                "Bars": n_bars,
                "Py_200k_ms": py_sl_ms,
                "Py_Throughput_M_s": py_tp,
                "Py_Extrap_Full_ms": py_extrap_ms,
                "Numba_Warm_ms": nb_ms,
                "Numba_M_s": nb_tp,
                "Cpp20_Warm_ms": cpp_ms,
                "Cpp20_M_s": cpp_tp,
                "Speedup_Cpp_vs_Py": cpp_tp / py_tp,
                "Speedup_Cpp_vs_Numba": cpp_tp / nb_tp,
            }
        )
        print(
            f"  {label}: bars={n_bars:,} | Py={py_tp:.2f} M/s | Numba={nb_ms:.1f}ms ({nb_tp:.1f} M/s) | "
            f"C++20={cpp_ms:.1f}ms ({cpp_tp:.1f} M/s) | C++/Numba={cpp_tp / nb_tp:.2f}x",
            flush=True,
        )

        # Aggregate unique 3 instruments (11,292,415 bars): DAX + Gold V3 + USDJPY
        if label != "XAUUSD (Baseline H1)":
            agg_bars_3 += n_bars
            agg_nb_ms_3 += nb_ms
            agg_cpp_ms_3 += cpp_ms
            py_total_bars_extrap += n_bars
            py_slice_bars_tot += sl_n
            py_slice_ms_tot += py_sl_ms

    py_agg_tp = (py_slice_bars_tot / 1e6) / (py_slice_ms_tot / 1000.0)
    py_agg_ms = (agg_bars_3 / 1e6) / py_agg_tp * 1000.0
    nb_agg_tp = (agg_bars_3 / 1e6) / (agg_nb_ms_3 / 1000.0)
    cpp_agg_tp = (agg_bars_3 / 1e6) / (agg_cpp_ms_3 / 1000.0)

    # Approximate cold Numba total on 11.29M bars = (cold compile overhead on DAX - warm DAX) + warm 11.29M
    dax_warm_nb = per_ds_rows[0]["Numba_Warm_ms"]
    nb_cold_agg_ms = max(cold_numba_ms, (cold_numba_ms - dax_warm_nb) + agg_nb_ms_3)
    nb_cold_agg_tp = (agg_bars_3 / 1e6) / (nb_cold_agg_ms / 1000.0)

    summary_df = pd.DataFrame(
        [
            {
                "Engine": "Pure Python (200k extrap.)",
                "Bars": agg_bars_3,
                "Time_11_29M_ms": py_agg_ms,
                "Throughput_Mbars_s": py_agg_tp,
                "Speedup_vs_Python": 1.0,
                "Speedup_vs_Numba_Warm": py_agg_tp / nb_agg_tp,
            },
            {
                "Engine": "Numba JIT (Cold)",
                "Bars": agg_bars_3,
                "Time_11_29M_ms": nb_cold_agg_ms,
                "Throughput_Mbars_s": nb_cold_agg_tp,
                "Speedup_vs_Python": nb_cold_agg_tp / py_agg_tp,
                "Speedup_vs_Numba_Warm": nb_cold_agg_tp / nb_agg_tp,
            },
            {
                "Engine": "Numba JIT (Warm)",
                "Bars": agg_bars_3,
                "Time_11_29M_ms": agg_nb_ms_3,
                "Throughput_Mbars_s": nb_agg_tp,
                "Speedup_vs_Python": nb_agg_tp / py_agg_tp,
                "Speedup_vs_Numba_Warm": 1.0,
            },
            {
                "Engine": "C++20 pybind11 (Warm)",
                "Bars": agg_bars_3,
                "Time_11_29M_ms": agg_cpp_ms_3,
                "Throughput_Mbars_s": cpp_agg_tp,
                "Speedup_vs_Python": cpp_agg_tp / py_agg_tp,
                "Speedup_vs_Numba_Warm": cpp_agg_tp / nb_agg_tp,
            },
        ]
    )

    per_ds_df = pd.DataFrame(per_ds_rows)

    def _to_md(df: pd.DataFrame, int_cols: set[str]) -> str:
        cols = list(df.columns)
        lines = [
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join("---" for _ in cols) + " |",
        ]
        for row in df.to_dict(orient="records"):
            cells = []
            for c in cols:
                v = row[c]
                if c in int_cols:
                    cells.append(f"{int(v):,}")
                elif isinstance(v, (float, np.floating)):
                    cells.append(f"{v:.2f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    chart_path = _REPORTS_DIR / "engine_benchmark.png"
    _plot_benchmark(summary_df, chart_path)

    md_lines = [
        "# Simulation Engine Benchmark (`Pure Python` vs. `Numba JIT` vs. `C++20 pybind11`)",
        "",
        f"- **C++20 Compiler:** `{compiler}`",
        f"- **Aggregate Portfolio Bars:** `{agg_bars_3:,}` M1 bars (`DEUIDXEUR` + `XAUUSD Gold V3` + `USDJPY`)",
        f"- **Methodology:** Warm runs = median of `{_WARM_REPEATS}` consecutive executions on full contiguous NumPy arrays (GIL released inside C++20). Pure Python measured on a `{_PY_SLICE_BARS:,}`-bar representative slice per instrument (`{_PY_REPEATS}` repeats median) and linearly extrapolated to full bar counts.",
        f"- **Cold Start (DEUIDXEUR 3.36M bars, fresh subprocess):** Numba JIT Cold = **`{cold_numba_ms:.1f} ms`** vs. C++20 Import + First Run = **`{cold_cpp_ms:.1f} ms`** (**`{cold_numba_ms / cold_cpp_ms:.1f}x` faster cold start**).",
        "",
        "## 1. Aggregate Benchmark (`11,292,415` M1 Bars)",
        "",
        _to_md(summary_df, int_cols={"Bars"}),
        "",
        "## 2. Per-Dataset Breakdown",
        "",
        _to_md(per_ds_df, int_cols={"Bars"}),
        "",
        "![Engine Benchmark](engine_benchmark.png)",
        "",
    ]
    report_path = _REPORTS_DIR / "engine_benchmark.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Benchmark complete -> {report_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
