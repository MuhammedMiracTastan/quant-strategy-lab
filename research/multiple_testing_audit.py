"""Full 60-variant Multiple-Testing Audit: PSR, DSR, BH-FDR, and Breakeven Slippage.

Evaluates every unique strategy variant counted in ``analytics.multiple_testing.VARIANT_INVENTORY``
(DAX=13, GOLD=42, USDJPY=5; repo total=60) on real Dukascopy Bid+Ask 1.0x data (2016–2026):

- **PSR(0) / DSR_family / DSR_repo:** Computed per Bailey & López de Prado (2014)
  on **non-annualized daily returns** (``sim.daily_returns``) using raw Pearson
  kurtosis (Normal = 3.0) and empirical Sharpe variance ``var_sr`` across each
  family pool (``N_family``) and the full 60-variant repo pool (``N_repo=60``).
- **Bonferroni & BH-FDR q-values:** Computed on the full two-sided trade-level
  ``t-test`` ``p_raw`` vectors across each family (``m = N_family``) and the full
  60-variant pool (``m = 60``) — never on a cherry-picked 6-strategy subset.
- **Breakeven Slippage:** Extra one-way / round-trip slippage (bps) added on top
  of real Dukascopy Ask spread, baseline slippage, commission, and swap where
  net total return hits ``0.0%`` via Brent root-finding.

Output (when run standalone): ``reports/multiple_testing_audit.md``.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analytics.metrics import compute_metrics
from analytics.multiple_testing import (
    N_FAMILY_DAX,
    N_FAMILY_GOLD,
    N_FAMILY_USDJPY,
    N_REPO_TOTAL,
    benjamini_hochberg_fdr,
    bonferroni_adjust,
    compute_dsr_from_stats,
    compute_expected_max_sr,
    compute_return_moments,
)
from analytics.robustness import compute_breakeven_slippage
from data.loader import dataframe_to_arrays, load_m1_parquet
from engine.costs import InstrumentCostSpec, get_cost_spec
from engine.simulator import ACTION_MARKET_LONG, SimulationResult, run_simulation
from engine.timezone import DEFAULT_SERVER_TZ, ServerTimeArrays, utc_ns_to_server_components
from research.gold_deep_dive import (
    _df_to_md,
    build_h1_atr_signals,
    build_h1_vol_regime_signals,
    build_m1_breakout_signals,
    clone_signals_with_exits,
    compute_causal_h1_features,
    run_experiment_simulation,
)
from research.gold_m1_validation import build_m1_volfilter_signals
from strategies import (
    channel_breakout_signals,
    daily_range_breakout_signals,
    turnaround_tuesday_signals,
)
from strategies.base import SignalArrays

_DATA_DIR = Path("data/parquet")
_REPORTS_DIR = Path("reports")

HEADLINE_NAMES: tuple[str, ...] = (
    "DAX_NoSL",
    "DAX_SL_2xATR14",
    "Gold_Baseline_H1",
    "Gold_V1_M1_NoTP",
    "Gold_V3_M1_VolFilter",
    "USDJPY_DRB_OCO_6h",
)


def _compute_causal_daily_atr_local(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays,
    window: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly shifted completed daily ATR(window) (local helper to avoid circular imports)."""
    high = arrays["high"]
    low = arrays["low"]
    close = arrays["close"]
    date_id = server_time.server_date_id
    n = close.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    day_change = np.empty(n, dtype=np.bool_)
    day_change[0] = True
    day_change[1:] = date_id[1:] != date_id[:-1]

    bar_day_idx = np.cumsum(day_change, dtype=np.int64) - 1
    d_starts = np.flatnonzero(day_change)
    d_ends = np.empty_like(d_starts)
    d_ends[:-1] = d_starts[1:] - 1
    d_ends[-1] = n - 1

    d_high = np.maximum.reduceat(high, d_starts)
    d_low = np.minimum.reduceat(low, d_starts)
    d_close = close[d_ends]

    tr = np.empty_like(d_high)
    tr[0] = d_high[0] - d_low[0]
    prev_c = d_close[:-1]
    tr[1:] = np.maximum(
        d_high[1:] - d_low[1:],
        np.maximum(np.abs(d_high[1:] - prev_c), np.abs(d_low[1:] - prev_c)),
    )
    shifted_atr = pd.Series(tr).rolling(window, min_periods=window).mean().shift(1).to_numpy(dtype=np.float64)
    return np.ascontiguousarray(bar_day_idx, dtype=np.int64), np.ascontiguousarray(shifted_atr, dtype=np.float64)


def _apply_dax_stop_local(
    base_sig: SignalArrays,
    open_: np.ndarray,
    stop_pct: float | None = None,
    atr_mult: float | None = None,
    bar_day_idx: np.ndarray | None = None,
    shifted_day_atr: np.ndarray | None = None,
) -> SignalArrays:
    n = len(base_sig)
    long_sl = np.full(n, np.nan, dtype=np.float64)
    entry_idxs = np.flatnonzero(base_sig.action_type == ACTION_MARKET_LONG)
    if stop_pct is not None:
        long_sl[entry_idxs] = open_[entry_idxs] * (1.0 - stop_pct)
    elif atr_mult is not None:
        assert bar_day_idx is not None and shifted_day_atr is not None
        for idx in entry_idxs:
            atr_val = shifted_day_atr[bar_day_idx[idx]]
            if np.isfinite(atr_val) and atr_val > 0.0:
                long_sl[idx] = open_[idx] - atr_mult * atr_val
    return SignalArrays(
        action_type=base_sig.action_type.copy(),
        buy_stop_price=base_sig.buy_stop_price.copy(),
        sell_stop_price=base_sig.sell_stop_price.copy(),
        long_sl_price=long_sl,
        long_tp_price=base_sig.long_tp_price.copy(),
        short_sl_price=base_sig.short_sl_price.copy(),
        short_tp_price=base_sig.short_tp_price.copy(),
        trail_activation_dist=base_sig.trail_activation_dist.copy(),
        trail_offset_dist=base_sig.trail_offset_dist.copy(),
        force_exit=base_sig.force_exit.copy(),
        cancel_pending=base_sig.cancel_pending.copy(),
    )


def _record_variant(
    pool_rows: list[dict[str, Any]],
    variant: str,
    family: str,
    category: str,
    sim: SimulationResult | Any,
    daily_returns_map: dict[str, pd.Series] | None = None,
) -> None:
    if daily_returns_map is not None:
        daily_returns_map[variant] = sim.daily_returns
    m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
    drets = sim.daily_returns.to_numpy(dtype=np.float64)
    sr_daily, skew, kurt_p, t_days = compute_return_moments(drets)
    pool_rows.append(
        {
            "Variant": variant,
            "Family": family,
            "Category": category,
            "Trades": int(m.total_trades),
            "PF": float(m.profit_factor),
            "Total_Ret%": float(m.total_return * 100.0),
            "Sharpe_Ann": float(m.sharpe),
            "T_Days": int(t_days),
            "SR_Daily": float(sr_daily),
            "Skew": float(skew),
            "Kurt_Pearson": float(kurt_p),
            "t_stat": float(m.t_stat),
            "p_raw": float(m.p_value),
        }
    )


def run_full_60_variant_audit(
    dax_arr: dict[str, np.ndarray],
    dax_st: ServerTimeArrays,
    gold_arr: dict[str, np.ndarray],
    gold_st: ServerTimeArrays,
    jpy_arr: dict[str, np.ndarray],
    jpy_st: ServerTimeArrays,
    return_daily_returns: bool = False,
) -> dict[str, Any]:
    """Run all 60 unique strategy variants + PSR/DSR/BH-FDR + Breakeven Slippage."""
    cost_dax = get_cost_spec("DEUIDXEUR")
    cost_gold = get_cost_spec("XAUUSD")
    cost_jpy = get_cost_spec("USDJPY")

    pool_rows: list[dict[str, Any]] = []
    daily_returns_map: dict[str, pd.Series] | None = {} if return_daily_returns else None
    headline_inputs: dict[str, tuple[dict[str, np.ndarray], ServerTimeArrays, SignalArrays, InstrumentCostSpec]] = {}

    # ------------------------------------------------------------------
    # 1. DAX Family (5 structural + 8 non-center grid = 13)
    # ------------------------------------------------------------------
    dax_base_sig = turnaround_tuesday_signals(dax_arr, dax_st, sma_days=40)
    dax_bdi, dax_atr14 = _compute_causal_daily_atr_local(dax_arr, dax_st, window=14)
    dax_struct = {
        "DAX_NoSL": dax_base_sig,
        "DAX_SL_3pct": _apply_dax_stop_local(dax_base_sig, dax_arr["open"], stop_pct=0.03),
        "DAX_SL_4pct": _apply_dax_stop_local(dax_base_sig, dax_arr["open"], stop_pct=0.04),
        "DAX_SL_5pct": _apply_dax_stop_local(dax_base_sig, dax_arr["open"], stop_pct=0.05),
        "DAX_SL_2xATR14": _apply_dax_stop_local(
            dax_base_sig, dax_arr["open"], atr_mult=2.0, bar_day_idx=dax_bdi, shifted_day_atr=dax_atr14
        ),
    }
    for name, sig in dax_struct.items():
        sim = run_simulation(dax_arr, dax_st, sig, cost_dax, 1.0)
        _record_variant(pool_rows, name, "DAX", "structural", sim, daily_returns_map)
        if name in HEADLINE_NAMES:
            headline_inputs[name] = (dax_arr, dax_st, sig, cost_dax)

    for sma_d in (20, 25, 30, 35, 45, 50, 55, 60):
        sig = turnaround_tuesday_signals(dax_arr, dax_st, sma_days=sma_d)
        sim = run_simulation(dax_arr, dax_st, sig, cost_dax, 1.0)
        _record_variant(pool_rows, f"DAX_Grid_SMA{sma_d}", "DAX", "param_grid", sim, daily_returns_map)

    # ------------------------------------------------------------------
    # 2. GOLD Family (20 structural + 22 non-center grid = 42)
    # ------------------------------------------------------------------
    # 2a. Baseline H1 (All, Long-Only, Short-Only = 3)
    h1_175 = compute_causal_h1_features(gold_arr, lookback_hours=175)
    sig_g_base = channel_breakout_signals(gold_arr, gold_st, lookback_hours=175)
    sig_g_base_l = clone_signals_with_exits(sig_g_base, gold_arr["open"], allow_long=True, allow_short=False)
    sig_g_base_s = clone_signals_with_exits(sig_g_base, gold_arr["open"], allow_long=False, allow_short=True)

    for name, sig in (
        ("Gold_Baseline_H1", sig_g_base),
        ("Gold_Baseline_H1_Long", sig_g_base_l),
        ("Gold_Baseline_H1_Short", sig_g_base_s),
    ):
        sim = run_simulation(gold_arr, gold_st, sig, cost_gold, 1.0)
        _record_variant(pool_rows, name, "GOLD", "structural", sim, daily_returns_map)
        if name in HEADLINE_NAMES:
            headline_inputs[name] = (gold_arr, gold_st, sig, cost_gold)

    # 2b. gold_deep_dive Sec.2 remaining ablations (9)
    h1_sig_025 = clone_signals_with_exits(sig_g_base, gold_arr["open"], tp_pct=0.010, trail_off_pct=0.0025)
    h1_sig_015 = clone_signals_with_exits(sig_g_base, gold_arr["open"], tp_pct=0.010, trail_off_pct=0.0015)
    h1_sig_notp = clone_signals_with_exits(sig_g_base, gold_arr["open"], tp_pct=None, trail_off_pct=0.005)

    m1_sig_std = build_m1_breakout_signals(
        gold_arr, h1_175, sl_pct=0.005, tp_pct=0.010, trail_act_pct=0.005, trail_off_pct=0.005
    )
    m1_sig_025 = clone_signals_with_exits(m1_sig_std, gold_arr["open"], tp_pct=0.010, trail_off_pct=0.0025)
    m1_sig_015 = clone_signals_with_exits(m1_sig_std, gold_arr["open"], tp_pct=0.010, trail_off_pct=0.0015)
    sig_v1 = clone_signals_with_exits(m1_sig_std, gold_arr["open"], tp_pct=None, trail_off_pct=0.005)

    for name, sig, be_only in (
        ("Gold_H1_be_lock", sig_g_base, True),
        ("Gold_H1_trail_0.25", h1_sig_025, False),
        ("Gold_H1_trail_0.15", h1_sig_015, False),
        ("Gold_H1_no_tp_0.50", h1_sig_notp, False),
        ("Gold_M1_be_lock", m1_sig_std, True),
        ("Gold_M1_trail_0.50", m1_sig_std, False),
        ("Gold_M1_trail_0.25", m1_sig_025, False),
        ("Gold_M1_trail_0.15", m1_sig_015, False),
        ("Gold_V1_M1_NoTP", sig_v1, False),
    ):
        sim = run_experiment_simulation(
            gold_arr, gold_st, sig, cost_gold, cost_multiplier=1.0, be_lock_only=be_only, stagnant_timeout_hours=0.0
        )
        _record_variant(pool_rows, name, "GOLD", "structural", sim, daily_returns_map)
        if name == "Gold_V1_M1_NoTP":
            headline_inputs[name] = (gold_arr, gold_st, sig_v1, cost_gold)

    # 2c. gold_deep_dive Sec.3 hypotheses beyond H0 on Full 2016-2026 (4)
    sig_h1_atr = build_h1_atr_signals(gold_arr, h1_175, sl_mult=1.5, tp_mult=3.0, trail_act_mult=1.5, trail_off_mult=1.5)
    sig_h2_vol = build_h1_vol_regime_signals(gold_arr, h1_175)
    for name, sig, t_hours in (
        ("Gold_H1_ATR_Scaled", sig_h1_atr, 0.0),
        ("Gold_H2_Vol_Regime", sig_h2_vol, 0.0),
        ("Gold_H3a_Time24h_NoTP", h1_sig_notp, 24.0),
        ("Gold_H3b_Time48h_NoTP", h1_sig_notp, 48.0),
    ):
        sim = run_experiment_simulation(
            gold_arr, gold_st, sig, cost_gold, cost_multiplier=1.0, be_lock_only=False, stagnant_timeout_hours=t_hours
        )
        _record_variant(pool_rows, name, "GOLD", "structural", sim, daily_returns_map)

    # 2d. gold_m1_validation Sec.1 candidates beyond V1 (4)
    sig_v2 = clone_signals_with_exits(
        sig_v1, gold_arr["open"], sl_pct=0.005, tp_pct=None, trail_act_pct=0.005, trail_off_pct=0.005,
        allow_long=True, allow_short=False,
    )
    sig_v1_s = clone_signals_with_exits(
        sig_v1, gold_arr["open"], sl_pct=0.005, tp_pct=None, trail_act_pct=0.005, trail_off_pct=0.005,
        allow_long=False, allow_short=True,
    )
    sig_v3 = build_m1_volfilter_signals(gold_arr, h1_175, sl_pct=0.005, trail_act_pct=0.005, trail_off_pct=0.005)
    sig_v4 = clone_signals_with_exits(
        sig_v3, gold_arr["open"], sl_pct=0.005, tp_pct=None, trail_act_pct=0.005, trail_off_pct=0.005,
        allow_long=True, allow_short=False,
    )
    for name, sig in (
        ("Gold_V2_M1_LongOnly", sig_v2),
        ("Gold_V1_M1_ShortOnly", sig_v1_s),
        ("Gold_V3_M1_VolFilter", sig_v3),
        ("Gold_V4_M1_VolFilter_Long", sig_v4),
    ):
        sim = run_simulation(gold_arr, gold_st, sig, cost_gold, 1.0)
        _record_variant(pool_rows, name, "GOLD", "structural", sim, daily_returns_map)
        if name == "Gold_V3_M1_VolFilter":
            headline_inputs[name] = (gold_arr, gold_st, sig_v3, cost_gold)

    # 2e. run_research.py H1 lookback non-center grid (6)
    for lb in (100, 125, 150, 200, 225, 250):
        sig = channel_breakout_signals(gold_arr, gold_st, lookback_hours=lb)
        sim = run_simulation(gold_arr, gold_st, sig, cost_gold, 1.0)
        _record_variant(pool_rows, f"Gold_H1_Grid_LB{lb}", "GOLD", "param_grid", sim, daily_returns_map)

    # 2f. V1 and V3 3x3 non-center plateau grids (8 + 8 = 16)
    h1_cache = {
        125: compute_causal_h1_features(gold_arr, lookback_hours=125),
        175: h1_175,
        225: compute_causal_h1_features(gold_arr, lookback_hours=225),
    }
    for lb in (125, 175, 225):
        for p in (0.004, 0.005, 0.006):
            if lb == 175 and p == 0.005:
                continue
            p_tag = f"{int(round(p * 10000))}bp"
            sg_v1 = build_m1_breakout_signals(
                gold_arr, h1_cache[lb], sl_pct=p, tp_pct=None, trail_act_pct=p, trail_off_pct=p
            )
            _record_variant(
                pool_rows,
                f"Gold_V1_Grid_{lb}h_{p_tag}",
                "GOLD",
                "param_grid",
                run_simulation(gold_arr, gold_st, sg_v1, cost_gold, 1.0),
                daily_returns_map,
            )
            sg_v3 = build_m1_volfilter_signals(
                gold_arr, h1_cache[lb], sl_pct=p, trail_act_pct=p, trail_off_pct=p
            )
            _record_variant(
                pool_rows,
                f"Gold_V3_Grid_{lb}h_{p_tag}",
                "GOLD",
                "param_grid",
                run_simulation(gold_arr, gold_st, sg_v3, cost_gold, 1.0),
                daily_returns_map,
            )

    # ------------------------------------------------------------------
    # 3. USDJPY Family (1 structural + 4 non-center grid = 5)
    # ------------------------------------------------------------------
    sig_jpy_6 = daily_range_breakout_signals(jpy_arr, jpy_st, range_hours=6)
    sim_jpy_6 = run_simulation(jpy_arr, jpy_st, sig_jpy_6, cost_jpy, 1.0)
    _record_variant(pool_rows, "USDJPY_DRB_OCO_6h", "USDJPY", "structural", sim_jpy_6, daily_returns_map)
    headline_inputs["USDJPY_DRB_OCO_6h"] = (jpy_arr, jpy_st, sig_jpy_6, cost_jpy)

    for rh in (4, 5, 7, 8):
        sig = daily_range_breakout_signals(jpy_arr, jpy_st, range_hours=rh)
        sim = run_simulation(jpy_arr, jpy_st, sig, cost_jpy, 1.0)
        _record_variant(pool_rows, f"USDJPY_Grid_RH{rh}", "USDJPY", "param_grid", sim, daily_returns_map)

    pool_df = pd.DataFrame(pool_rows)
    assert len(pool_df) == N_REPO_TOTAL, f"Expected {N_REPO_TOTAL} variants, got {len(pool_df)}"
    assert int((pool_df["Family"] == "DAX").sum()) == N_FAMILY_DAX
    assert int((pool_df["Family"] == "GOLD").sum()) == N_FAMILY_GOLD
    assert int((pool_df["Family"] == "USDJPY").sum()) == N_FAMILY_USDJPY

    # ------------------------------------------------------------------
    # 4. Empirical Variance, SR_0, PSR(0), DSR & BH-FDR across EXACT pools
    # ------------------------------------------------------------------
    var_repo = float(np.var(pool_df["SR_Daily"].to_numpy(dtype=np.float64), ddof=1))
    sr0_repo = compute_expected_max_sr(N_REPO_TOTAL, var_repo)
    q_repo = benjamini_hochberg_fdr(pool_df["p_raw"].to_numpy(dtype=np.float64))
    pool_df["q_BH_repo"] = q_repo
    pool_df["p_bonf_repo"] = [bonferroni_adjust(p, N_REPO_TOTAL) for p in pool_df["p_raw"]]

    fam_vars: dict[str, float] = {}
    fam_sr0: dict[str, float] = {}
    pool_df["q_BH_fam"] = 0.0
    pool_df["p_bonf_fam"] = 0.0
    pool_df["PSR_0"] = 0.0
    pool_df["DSR_fam"] = 0.0
    pool_df["DSR_repo"] = 0.0

    for fam, expected_n in (("DAX", N_FAMILY_DAX), ("GOLD", N_FAMILY_GOLD), ("USDJPY", N_FAMILY_USDJPY)):
        mask = pool_df["Family"] == fam
        sub_sr = pool_df.loc[mask, "SR_Daily"].to_numpy(dtype=np.float64)
        sub_p = pool_df.loc[mask, "p_raw"].to_numpy(dtype=np.float64)
        fv = float(np.var(sub_sr, ddof=1)) if sub_sr.size > 1 else 0.0
        fam_vars[fam] = fv
        fam_sr0[fam] = compute_expected_max_sr(expected_n, fv)
        pool_df.loc[mask, "q_BH_fam"] = benjamini_hochberg_fdr(sub_p)
        pool_df.loc[mask, "p_bonf_fam"] = [bonferroni_adjust(p, expected_n) for p in sub_p]

        for idx in pool_df.index[mask]:
            row = pool_df.loc[idx]
            d_fam = compute_dsr_from_stats(
                sr_hat=float(row["SR_Daily"]),
                t_obs=int(row["T_Days"]),
                skew=float(row["Skew"]),
                kurt_pearson=float(row["Kurt_Pearson"]),
                n_trials=expected_n,
                var_sr=fv,
            )
            d_rep = compute_dsr_from_stats(
                sr_hat=float(row["SR_Daily"]),
                t_obs=int(row["T_Days"]),
                skew=float(row["Skew"]),
                kurt_pearson=float(row["Kurt_Pearson"]),
                n_trials=N_REPO_TOTAL,
                var_sr=var_repo,
            )
            pool_df.loc[idx, "PSR_0"] = d_fam.psr_0
            pool_df.loc[idx, "DSR_fam"] = d_fam.dsr
            pool_df.loc[idx, "DSR_repo"] = d_rep.dsr

    variance_summary_rows = []
    for fam, n_val in (("DAX", N_FAMILY_DAX), ("GOLD", N_FAMILY_GOLD), ("USDJPY", N_FAMILY_USDJPY)):
        variance_summary_rows.append(
            {
                "Pool": fam,
                "N_Trials": n_val,
                "Var_SR_Daily": f"{fam_vars[fam]:.6f}",
                "Std_SR_Daily": f"{math.sqrt(fam_vars[fam]):.4f}",
                "SR_0_Daily": f"{fam_sr0[fam]:.4f}",
                "SR_0_Ann_Equiv": f"{fam_sr0[fam] * math.sqrt(252.0):.2f}",
                "Min_SR_Daily": f"{pool_df.loc[pool_df['Family'] == fam, 'SR_Daily'].min():.4f}",
                "Max_SR_Daily": f"{pool_df.loc[pool_df['Family'] == fam, 'SR_Daily'].max():.4f}",
            }
        )
    variance_summary_rows.append(
        {
            "Pool": "ALL_REPO",
            "N_Trials": N_REPO_TOTAL,
            "Var_SR_Daily": f"{var_repo:.6f}",
            "Std_SR_Daily": f"{math.sqrt(var_repo):.4f}",
            "SR_0_Daily": f"{sr0_repo:.4f}",
            "SR_0_Ann_Equiv": f"{sr0_repo * math.sqrt(252.0):.2f}",
            "Min_SR_Daily": f"{pool_df['SR_Daily'].min():.4f}",
            "Max_SR_Daily": f"{pool_df['SR_Daily'].max():.4f}",
        }
    )
    variance_summary_df = pd.DataFrame(variance_summary_rows)

    # ------------------------------------------------------------------
    # 5. Headline Summary + Exact Breakeven Slippage (bps)
    # ------------------------------------------------------------------
    headline_rows = []
    for name in HEADLINE_NAMES:
        row = pool_df[pool_df["Variant"] == name].iloc[0]
        arr_h, st_h, sig_h, cost_h = headline_inputs[name]
        be = compute_breakeven_slippage(arr_h, st_h, sig_h, cost_h, cost_multiplier=1.0)
        headline_rows.append(
            {
                "Strategy": name,
                "Skew": float(row["Skew"]),
                "Kurt": float(row["Kurt_Pearson"]),
                "PSR(0)": float(row["PSR_0"]),
                "DSR_fam": float(row["DSR_fam"]),
                "DSR_repo": float(row["DSR_repo"]),
                "p_raw": float(row["p_raw"]),
                "q_BH_fam": float(row["q_BH_fam"]),
                "q_BH_repo": float(row["q_BH_repo"]),
                "BE_Slip_Side_bps": float(be.be_slip_side_bps),
                "BE_Slip_RT_bps": float(be.be_slip_rt_bps),
                "Lin_Approx_Side_bps": float(be.linear_approx_side_bps),
                "Root_PF": float(be.root_pf),
            }
        )
    headline_df = pd.DataFrame(headline_rows)

    out: dict[str, Any] = {
        "headline_df": headline_df,
        "pool_df": pool_df,
        "variance_summary_df": variance_summary_df,
    }
    if return_daily_returns:
        out["daily_returns"] = daily_returns_map
    return out


def _fmt_df(df: pd.DataFrame, int_cols: set[str] | None = None, dec4_cols: set[str] | None = None) -> str:
    ints = set(int_cols or set())
    d4 = set(dec4_cols or set())
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for rec in df.to_dict(orient="records"):
        cells = []
        for c in cols:
            v = rec[c]
            if c in ints and isinstance(v, (int, np.integer)):
                cells.append(f"{int(v)}")
            elif c in d4 and isinstance(v, (float, np.floating)):
                cells.append(f"{float(v):.4f}")
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{float(v):.2f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    t0 = time.perf_counter()
    print("Loading 11-year Bid+Ask M1 datasets for 60-variant multiple-testing audit ...", flush=True)

    dax_df = load_m1_parquet(_DATA_DIR / "DEUIDXEUR_M1.parquet")
    dax_arr = dataframe_to_arrays(dax_df)
    dax_st = utc_ns_to_server_components(dax_arr["timestamps_ns"], DEFAULT_SERVER_TZ)
    del dax_df

    gold_df = load_m1_parquet(_DATA_DIR / "XAUUSD_M1.parquet")
    gold_arr = dataframe_to_arrays(gold_df)
    gold_st = utc_ns_to_server_components(gold_arr["timestamps_ns"], DEFAULT_SERVER_TZ)
    del gold_df

    jpy_df = load_m1_parquet(_DATA_DIR / "USDJPY_M1.parquet")
    jpy_arr = dataframe_to_arrays(jpy_df)
    jpy_st = utc_ns_to_server_components(jpy_arr["timestamps_ns"], DEFAULT_SERVER_TZ)
    del jpy_df

    res = run_full_60_variant_audit(dax_arr, dax_st, gold_arr, gold_st, jpy_arr, jpy_st)
    headline_df = res["headline_df"]
    pool_df = res["pool_df"]
    var_df = res["variance_summary_df"]

    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _REPORTS_DIR / "multiple_testing_audit.md"

    d4_head = {"PSR(0)", "DSR_fam", "DSR_repo", "p_raw", "q_BH_fam", "q_BH_repo"}
    d4_pool = {"SR_Daily", "p_raw", "p_bonf_fam", "p_bonf_repo", "q_BH_fam", "q_BH_repo", "PSR_0", "DSR_fam", "DSR_repo"}

    md_lines = [
        "# Multiple-Testing Audit: DSR, PSR, BH-FDR (`m=60`) & Breakeven Slippage",
        "",
        "- **Data:** Real Dukascopy Bid+Ask M1 (`2016–2026`, `11,292,415` total bars, `1.0x` cost model).",
        "- **PSR / DSR Scale:** Non-annualized **daily calendar returns** (`sim.daily_returns`, `T` trading days), raw **Pearson kurtosis** (Normal = `3.0`, `scipy.stats.kurtosis(..., fisher=False)`), and empirical Sharpe variance `var_sr` across the true variant pools below.",
        "- **BH-FDR & Bonferroni Scale:** Two-sided trade-return `t-test` `p_raw` adjusted over the full family pools (`m=13` DAX, `m=42` GOLD, `m=5` USDJPY) and the full repo pool (`m=60`) — **not** on a cherry-picked 6-strategy subset.",
        "- **Breakeven Slippage:** Exact extra slippage (`bps` per side & round-trip) solved via `brentq` where compounded net total return reaches `0.0%` on top of real Ask spread + baseline `1.0x` slippage/commission/swap. Note: at geometric `0.0%` return, `Root_PF` is slightly above `1.00` due to variance drag.",
        "",
        "## 1. Headline Strategies: PSR, DSR, BH-FDR & Breakeven Slippage",
        "",
        _fmt_df(headline_df, dec4_cols=d4_head),
        "",
        "## 2. Empirical Sharpe Variance & Expected Maximum Null Sharpe (`SR_0`)",
        "",
        _fmt_df(var_df, int_cols={"N_Trials"}),
        "",
        "## 3. Full 60-Variant Pool Appendix",
        "",
        _fmt_df(
            pool_df[
                [
                    "Variant",
                    "Family",
                    "Category",
                    "Trades",
                    "PF",
                    "Total_Ret%",
                    "Sharpe_Ann",
                    "T_Days",
                    "SR_Daily",
                    "p_raw",
                    "p_bonf_fam",
                    "p_bonf_repo",
                    "q_BH_fam",
                    "q_BH_repo",
                    "PSR_0",
                    "DSR_fam",
                    "DSR_repo",
                ]
            ],
            int_cols={"Trades", "T_Days"},
            dec4_cols=d4_pool,
        ),
        "",
    ]
    out_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {out_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
