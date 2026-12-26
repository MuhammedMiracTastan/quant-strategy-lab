"""Engine performance benchmark: Pure Python vs Numba (Cold/Warm) vs C++20 pybind11 & std::jthread Batch.

Benchmarks real 11-year M1 datasets (11,292,415 total bars):
  1. Single-Core Kernel (11.29M bars): Pure Python (200k extrap.), Numba Cold/Warm, C++20 SWAR Warm
  2. 60-Variant M1 Parameter Sweep (XAUUSD 3.87M bars x 60 = 232.0M bar-evaluations):
       Numba Sequential vs C++20 simulate_batch (1T) vs C++20 simulate_batch (std::jthread)
  3. 10,000-Iteration Circular Block Bootstrap (block_size=5, T=2,817 real XAUUSD daily returns):
       Python/NumPy vectorized vs C++20 block_bootstrap_batch (1T) vs C++20 (std::jthread)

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
from research.gold_deep_dive import build_m1_breakout_signals, compute_causal_h1_features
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
_SWEEP_REPEATS = 3
_BOOT_REPEATS = 5
_PY_REPEATS = 3
_BOOT_ITERS = 10_000
_BOOT_BLOCK = 5


def _make_kernel_args(arrays, st, sig, cost_spec, mult: float = 1.0):
    base_spread_price = float(cost_spec.spread_pts * cost_spec.point_size)
    _, slip_p, comm_r, sw_l, sw_s, sw_3x = cost_spec.to_kernel_params(mult)
    ask_o, ask_h, ask_l, ask_c = build_effective_ask_arrays(arrays, base_spread_price, mult)
    return (
        np.ascontiguousarray(arrays["timestamps_ns"], dtype=np.int64),
        np.ascontiguousarray(arrays["open"], dtype=np.float64),
        np.ascontiguousarray(arrays["high"], dtype=np.float64),
        np.ascontiguousarray(arrays["low"], dtype=np.float64),
        np.ascontiguousarray(arrays["close"], dtype=np.float64),
        ask_o,
        ask_h,
        ask_l,
        ask_c,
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
        slip_p,
        comm_r,
        sw_l,
        sw_s,
        sw_3x,
    )


def _measure_median_ms(fn, args, repeats: int) -> float:
    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times_ms))


def _python_circular_block_bootstrap_only(
    returns: np.ndarray,
    n_iterations: int,
    block_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure circular block bootstrap (no shuffle pass) for apples-to-apples timing."""
    rets = returns[np.isfinite(returns)]
    n_tr = int(rets.size)
    b = min(int(block_size), n_tr)
    n_blocks = int(np.ceil(n_tr / b))
    rng = np.random.default_rng(seed)
    offs = np.arange(b, dtype=np.int64)
    starts = rng.integers(0, n_tr, size=(n_iterations, n_blocks))
    idx = ((starts[:, :, None] + offs[None, None, :]) % n_tr).reshape(n_iterations, n_blocks * b)[:, :n_tr]
    eq = np.cumprod(np.maximum(1.0 + rets[idx], 1e-12), axis=1)
    ones = np.ones((n_iterations, 1), dtype=np.float64)
    eq_full = np.concatenate([ones, eq], axis=1)
    peaks = np.maximum.accumulate(eq_full, axis=1)
    max_dds = ((peaks - eq_full) / np.maximum(peaks, 1e-12)).max(axis=1)
    total_rets = eq[:, -1] - 1.0
    return max_dds, total_rets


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
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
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
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return float(proc.stdout.strip().splitlines()[-1])


def _build_60_gold_tasks(gold_a, gold_st, gold_cost):
    """Build 60 distinct XAUUSD tasks (15 causal signal sets x 4 friction configs)."""
    lookbacks = (100, 125, 150, 175, 200)
    base_sigs = []
    for lb in lookbacks:
        base_sigs.append(channel_breakout_signals(gold_a, gold_st, lookback_hours=lb))
        h1_feat = compute_causal_h1_features(gold_a, lookback_hours=lb)
        base_sigs.append(
            build_m1_breakout_signals(
                gold_a, h1_feat, sl_pct=0.005, tp_pct=None, trail_act_pct=0.005, trail_off_pct=0.005
            )
        )
        base_sigs.append(build_m1_volfilter_signals(gold_a, h1_feat, sl_pct=0.005, trail_act_pct=0.005, trail_off_pct=0.005))

    _, slip_b, comm_b, sw_l, sw_s, sw_3x = gold_cost.to_kernel_params(1.0)
    friction_grid = (
        (0.0, 0.0, 0.0, 0.0),
        (slip_b, comm_b, sw_l, sw_s),
        (slip_b * 2.0, comm_b, sw_l, sw_s),
        (slip_b * 3.0, comm_b * 1.5, sw_l * 1.5, sw_s * 1.5),
    )

    tasks = []
    for sig in base_sigs:
        arr_part = (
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
        )
        for slp, cm, wl, ws in friction_grid:
            tasks.append((*arr_part, float(slp), float(cm), float(wl), float(ws), int(sw_3x)))
    assert len(tasks) == 60
    return tasks


def _plot_benchmark(
    summary_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    boot_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # 1. Single-core throughput (11.29M bars)
    eng = summary_df["Engine"].tolist()
    x1 = np.arange(len(eng))
    c1 = ["#a0aec0", "#dd6b20", "#3182ce", "#2f855a"][: len(eng)]
    tp = summary_df["Throughput_Mbars_s"].to_numpy(dtype=np.float64)
    b1 = ax1.bar(x1, tp, color=c1, width=0.58, alpha=0.92)
    ax1.set_yscale("log")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(eng, rotation=15, ha="right", fontsize=8.3)
    ax1.set_ylabel("Throughput (M bars / sec, log scale)")
    ax1.set_title("Single-Core Throughput (11.29M M1 Bars)")
    ax1.grid(True, axis="y", alpha=0.28)
    for b, v in zip(b1, tp):
        ax1.text(b.get_x() + b.get_width() / 2.0, v * 1.18, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # 2. Single-core latency (11.29M bars)
    ms = summary_df["Time_11_29M_ms"].to_numpy(dtype=np.float64)
    b2 = ax2.bar(x1, ms, color=c1, width=0.58, alpha=0.92)
    ax2.set_yscale("log")
    ax2.set_xticks(x1)
    ax2.set_xticklabels(eng, rotation=15, ha="right", fontsize=8.3)
    ax2.set_ylabel("Wall-Clock Time (ms, log scale)")
    ax2.set_title("Single-Core Latency (11.29M M1 Bars)")
    ax2.grid(True, axis="y", alpha=0.28)
    for b, v in zip(b2, ms):
        lbl = f"{v / 1000:.1f}s" if v >= 1000.0 else f"{v:.1f}ms"
        ax2.text(b.get_x() + b.get_width() / 2.0, v * 1.18, lbl, ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # 3. 60-Variant M1 Parameter Sweep
    s_lbl = sweep_df["Engine"].tolist()
    x3 = np.arange(len(s_lbl))
    c3 = ["#3182ce", "#2b6cb0", "#2f855a"][: len(s_lbl)]
    s_ms = sweep_df["Time_ms"].to_numpy(dtype=np.float64)
    b3 = ax3.bar(x3, s_ms, color=c3, width=0.52, alpha=0.92)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(s_lbl, rotation=12, ha="right", fontsize=8.5)
    ax3.set_ylabel("Wall-Clock Time (ms)")
    ax3.set_title("60-Variant M1 Sweep (232.0M Bar-Evaluations)")
    ax3.grid(True, axis="y", alpha=0.28)
    ax3.set_ylim(0, s_ms.max() * 1.22)
    for b, v in zip(b3, s_ms):
        ax3.text(b.get_x() + b.get_width() / 2.0, v + s_ms.max() * 0.03, f"{v:.1f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # 4. 10,000-Iteration Circular Block Bootstrap
    bt_lbl = boot_df["Engine"].tolist()
    x4 = np.arange(len(bt_lbl))
    c4 = ["#dd6b20", "#3182ce", "#2f855a"][: len(bt_lbl)]
    bt_ms = boot_df["Time_ms"].to_numpy(dtype=np.float64)
    b4 = ax4.bar(x4, bt_ms, color=c4, width=0.52, alpha=0.92)
    ax4.set_yscale("log")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(bt_lbl, rotation=12, ha="right", fontsize=8.5)
    ax4.set_ylabel("Wall-Clock Time (ms, log scale)")
    ax4.set_title("10,000-Iter Circular Block Bootstrap (b=5, T=2,817)")
    ax4.grid(True, axis="y", alpha=0.28)
    ax4.set_ylim(bt_ms.min() * 0.5, bt_ms.max() * 2.5)
    for b, v in zip(b4, bt_ms):
        ax4.text(b.get_x() + b.get_width() / 2.0, v * 1.20, f"{v:.2f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    if not HAS_CPP_BACKEND:
        raise RuntimeError("C++20 backend not built; run `python setup.py build_ext --inplace` first.")

    compiler = _cpp_sim.compiler_info()
    hw_threads = _cpp_sim.hardware_concurrency()
    print(f"Benchmarking C++20 backend: {compiler} | hw_threads={hw_threads}", flush=True)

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
    gold_cost = get_cost_spec("XAUUSD")
    gold_h1_sig = channel_breakout_signals(gold_a, gold_st, lookback_hours=175)
    gold_h1_args = _make_kernel_args(gold_a, gold_st, gold_h1_sig, gold_cost)
    h1_feat = compute_causal_h1_features(gold_a, lookback_hours=175)
    gold_v3_sig = build_m1_volfilter_signals(gold_a, h1_feat, sl_pct=0.005, trail_act_pct=0.005, trail_off_pct=0.005)
    gold_v3_args = _make_kernel_args(gold_a, gold_st, gold_v3_sig, gold_cost)
    datasets.append(("XAUUSD (Baseline H1)", len(gold_df), gold_h1_args))
    datasets.append(("XAUUSD (Gold V3)", len(gold_df), gold_v3_args))
    gold_n_bars = len(gold_df)
    del gold_df

    jpy_df = load_m1_parquet(_DATA_DIR / "USDJPY_M1.parquet")
    jpy_a = dataframe_to_arrays(jpy_df)
    jpy_st = utc_ns_to_server_components(jpy_a["timestamps_ns"], DEFAULT_SERVER_TZ)
    jpy_sig = daily_range_breakout_signals(jpy_a, jpy_st, range_hours=6)
    jpy_args = _make_kernel_args(jpy_a, jpy_st, jpy_sig, get_cost_spec("USDJPY"))
    datasets.append(("USDJPY (DRB OCO)", len(jpy_df), jpy_args))
    del jpy_df

    # 1. Single-core cold & warm benchmarks
    print("Measuring cold Numba & C++20 latencies ...", flush=True)
    cold_numba_ms = _measure_cold_numba_ms(_DATA_DIR / "DEUIDXEUR_M1.parquet", "DEUIDXEUR")
    cold_cpp_ms = _measure_cold_cpp_ms(_DATA_DIR / "DEUIDXEUR_M1.parquet", "DEUIDXEUR")

    simulate_core(*dax_args)
    _cpp_sim.simulate_core(*dax_args)

    py_slice_bars_tot = 0
    py_slice_ms_tot = 0.0
    per_ds_rows = []
    agg_bars_3 = 0
    agg_nb_ms_3 = 0.0
    agg_cpp_ms_3 = 0.0

    for label, n_bars, args in datasets:
        nb_ms = _measure_median_ms(simulate_core, args, _WARM_REPEATS)
        cpp_ms = _measure_median_ms(_cpp_sim.simulate_core, args, _WARM_REPEATS)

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

        if label != "XAUUSD (Baseline H1)":
            agg_bars_3 += n_bars
            agg_nb_ms_3 += nb_ms
            agg_cpp_ms_3 += cpp_ms
            py_slice_bars_tot += sl_n
            py_slice_ms_tot += py_sl_ms

    py_agg_tp = (py_slice_bars_tot / 1e6) / (py_slice_ms_tot / 1000.0)
    py_agg_ms = (agg_bars_3 / 1e6) / py_agg_tp * 1000.0
    nb_agg_tp = (agg_bars_3 / 1e6) / (agg_nb_ms_3 / 1000.0)
    cpp_agg_tp = (agg_bars_3 / 1e6) / (agg_cpp_ms_3 / 1000.0)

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

    # 2. 60-Variant M1 Parameter Sweep on real XAUUSD (3.87M bars x 60 = 232.0M bar-evaluations)
    print("Benchmarking 60-variant XAUUSD M1 sweep ...", flush=True)
    gold_shared = gold_v3_args[:11]
    tasks_60 = _build_60_gold_tasks(gold_a, gold_st, gold_cost)
    sweep_total_bars = gold_n_bars * len(tasks_60)

    def _run_numba_60():
        return [simulate_core(*gold_shared, *t) for t in tasks_60]

    # Warmup + parity check
    out_nb_60 = _run_numba_60()
    out_cpp_1t = _cpp_sim.simulate_batch(*gold_shared, tasks_60, num_threads=1)
    out_cpp_mt = _cpp_sim.simulate_batch(*gold_shared, tasks_60, num_threads=0)
    for k in range(len(tasks_60)):
        assert len(out_nb_60[k][0]) == len(out_cpp_1t[k][0]) == len(out_cpp_mt[k][0])
        np.testing.assert_allclose(out_nb_60[k][2], out_cpp_1t[k][2], rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(out_cpp_1t[k][2], out_cpp_mt[k][2])
        assert out_cpp_1t[k][3] == out_cpp_mt[k][3]
    del out_nb_60, out_cpp_1t, out_cpp_mt

    nb_60_ms = _measure_median_ms(_run_numba_60, (), _SWEEP_REPEATS)
    cpp_60_1t_ms = _measure_median_ms(
        lambda: _cpp_sim.simulate_batch(*gold_shared, tasks_60, num_threads=1), (), _SWEEP_REPEATS
    )
    cpp_60_mt_ms = _measure_median_ms(
        lambda: _cpp_sim.simulate_batch(*gold_shared, tasks_60, num_threads=0), (), _SWEEP_REPEATS
    )

    sweep_df = pd.DataFrame(
        [
            {
                "Engine": "Numba JIT (Seq, 1T)",
                "Bar_Evaluations": sweep_total_bars,
                "Time_ms": nb_60_ms,
                "Throughput_Gbars_s": (sweep_total_bars / 1e9) / (nb_60_ms / 1000.0),
                "Speedup_vs_Numba": 1.0,
                "Speedup_vs_Cpp1T": cpp_60_1t_ms / nb_60_ms,
            },
            {
                "Engine": "C++20 Batch (1T)",
                "Bar_Evaluations": sweep_total_bars,
                "Time_ms": cpp_60_1t_ms,
                "Throughput_Gbars_s": (sweep_total_bars / 1e9) / (cpp_60_1t_ms / 1000.0),
                "Speedup_vs_Numba": nb_60_ms / cpp_60_1t_ms,
                "Speedup_vs_Cpp1T": 1.0,
            },
            {
                "Engine": f"C++20 Batch (jthread, {hw_threads}T)",
                "Bar_Evaluations": sweep_total_bars,
                "Time_ms": cpp_60_mt_ms,
                "Throughput_Gbars_s": (sweep_total_bars / 1e9) / (cpp_60_mt_ms / 1000.0),
                "Speedup_vs_Numba": nb_60_ms / cpp_60_mt_ms,
                "Speedup_vs_Cpp1T": cpp_60_1t_ms / cpp_60_mt_ms,
            },
        ]
    )
    print(
        f"  60-Variant Sweep ({sweep_total_bars:,} bar-evals): Numba={nb_60_ms:.1f}ms | "
        f"C++ 1T={cpp_60_1t_ms:.1f}ms ({nb_60_ms / cpp_60_1t_ms:.2f}x) | "
        f"C++ {hw_threads}T={cpp_60_mt_ms:.1f}ms ({nb_60_ms / cpp_60_mt_ms:.2f}x)",
        flush=True,
    )

    # 3. 10,000-Iteration Circular Block Bootstrap on real XAUUSD Gold V3 daily returns
    print("Benchmarking 10,000-iter circular block bootstrap ...", flush=True)
    v3_eq = _cpp_sim.simulate_core(*gold_v3_args)[2]
    v3_prev = np.empty_like(v3_eq)
    v3_prev[0] = 1.0
    v3_prev[1:] = v3_eq[:-1]
    v3_rets = np.ascontiguousarray(np.where(v3_prev > 0.0, v3_eq / v3_prev - 1.0, 0.0), dtype=np.float64)

    # Warmup + bit-for-bit determinism check
    py_dd, py_r = _python_circular_block_bootstrap_only(v3_rets, _BOOT_ITERS, _BOOT_BLOCK, 42)
    b1_dd, b1_r = _cpp_sim.block_bootstrap_batch(v3_rets, _BOOT_ITERS, _BOOT_BLOCK, 42, True, 1)
    bm_dd, bm_r = _cpp_sim.block_bootstrap_batch(v3_rets, _BOOT_ITERS, _BOOT_BLOCK, 42, True, 0)
    np.testing.assert_array_equal(b1_dd, bm_dd)
    np.testing.assert_array_equal(b1_r, bm_r)
    del py_dd, py_r, b1_dd, b1_r, bm_dd, bm_r

    py_boot_ms = _measure_median_ms(
        _python_circular_block_bootstrap_only, (v3_rets, _BOOT_ITERS, _BOOT_BLOCK, 42), _BOOT_REPEATS
    )
    cpp_boot_1t_ms = _measure_median_ms(
        _cpp_sim.block_bootstrap_batch, (v3_rets, _BOOT_ITERS, _BOOT_BLOCK, 42, True, 1), _BOOT_REPEATS
    )
    cpp_boot_mt_ms = _measure_median_ms(
        _cpp_sim.block_bootstrap_batch, (v3_rets, _BOOT_ITERS, _BOOT_BLOCK, 42, True, 0), _BOOT_REPEATS
    )

    boot_df = pd.DataFrame(
        [
            {
                "Engine": "Python / NumPy (Vec)",
                "Iterations": _BOOT_ITERS,
                "Series_Len": int(v3_rets.size),
                "Time_ms": py_boot_ms,
                "Speedup_vs_Python": 1.0,
                "Speedup_vs_Cpp1T": cpp_boot_1t_ms / py_boot_ms,
            },
            {
                "Engine": "C++20 Bootstrap (1T)",
                "Iterations": _BOOT_ITERS,
                "Series_Len": int(v3_rets.size),
                "Time_ms": cpp_boot_1t_ms,
                "Speedup_vs_Python": py_boot_ms / cpp_boot_1t_ms,
                "Speedup_vs_Cpp1T": 1.0,
            },
            {
                "Engine": f"C++20 Bootstrap (jthread, {hw_threads}T)",
                "Iterations": _BOOT_ITERS,
                "Series_Len": int(v3_rets.size),
                "Time_ms": cpp_boot_mt_ms,
                "Speedup_vs_Python": py_boot_ms / cpp_boot_mt_ms,
                "Speedup_vs_Cpp1T": cpp_boot_1t_ms / cpp_boot_mt_ms,
            },
        ]
    )
    print(
        f"  10k Block Bootstrap (T={v3_rets.size:,}, b={_BOOT_BLOCK}): NumPy={py_boot_ms:.1f}ms | "
        f"C++ 1T={cpp_boot_1t_ms:.2f}ms ({py_boot_ms / cpp_boot_1t_ms:.1f}x) | "
        f"C++ {hw_threads}T={cpp_boot_mt_ms:.2f}ms ({py_boot_ms / cpp_boot_mt_ms:.1f}x)",
        flush=True,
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
    _plot_benchmark(summary_df, sweep_df, boot_df, chart_path)

    md_lines = [
        "# Simulation Engine Benchmark (`Pure Python` vs. `Numba JIT` vs. `C++20 pybind11` & `std::jthread` Batch)",
        "",
        f"- **C++20 Compiler:** `{compiler}` (`{hw_threads}` logical cores)",
        f"- **Aggregate Portfolio Bars:** `{agg_bars_3:,}` M1 bars (`DEUIDXEUR` + `XAUUSD Gold V3` + `USDJPY`)",
        f"- **Methodology:** Single-core warm runs = median of `{_WARM_REPEATS}` consecutive executions (GIL released inside C++20). Pure Python measured on a `{_PY_SLICE_BARS:,}`-bar representative slice per instrument (`{_PY_REPEATS}` repeats median) and linearly extrapolated. Batch sweep = median of `{_SWEEP_REPEATS}` runs; bootstrap = median of `{_BOOT_REPEATS}` runs.",
        f"- **Cold Start (DEUIDXEUR 3.36M bars, fresh subprocess):** Numba JIT Cold = **`{cold_numba_ms:.1f} ms`** vs. C++20 Import + First Run = **`{cold_cpp_ms:.1f} ms`** (**`{cold_numba_ms / cold_cpp_ms:.1f}x` faster cold start**).",
        f"- **Parity Verification:** All 60 batch sweep tasks match Numba to `atol=1e-12` (`1T` vs `{hw_threads}T` bit-for-bit equal). Bootstrap `1T` vs `{hw_threads}T` is bit-for-bit equal (`SplitMix64` per-iteration deterministic seeds).",
        "",
        "## 1. Single-Core Aggregate Benchmark (`11,292,415` M1 Bars)",
        "",
        _to_md(summary_df, int_cols={"Bars"}),
        "",
        "## 2. Single-Core Per-Dataset Breakdown",
        "",
        _to_md(per_ds_df, int_cols={"Bars"}),
        "",
        f"## 3. 60-Variant M1 Parameter Sweep (`XAUUSD` `{gold_n_bars:,}` bars × `60` = `{sweep_total_bars:,}` bar-evals)",
        "",
        _to_md(sweep_df, int_cols={"Bar_Evaluations"}),
        "",
        f"## 4. 10,000-Iteration Circular Block Bootstrap (`block_size={_BOOT_BLOCK}`, `T={int(v3_rets.size):,}` real `XAUUSD` daily returns)",
        "",
        _to_md(boot_df, int_cols={"Iterations", "Series_Len"}),
        "",
        "![Engine Benchmark](engine_benchmark.png)",
        "",
    ]
    report_path = _REPORTS_DIR / "engine_benchmark.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Benchmark complete -> {report_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
