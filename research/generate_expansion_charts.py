"""Generate showcase PNG charts for the M=70 expansion and DAX+NQ_IBS portfolio.

Produces (strictly from live real-data C++20 simulations, zero synthetic data):
  - reports/dax_nq_ibs_portfolio_equity_dd.png
  - reports/multiple_testing_stepdown_m70.png
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics.metrics import compute_metrics
from analytics.multiple_testing import (
    benjamini_hochberg_fdr,
    bonferroni_adjust,
    compute_return_moments,
    effective_independent_trials,
    romano_wolf_stepdown,
)
from data.loader import dataframe_to_arrays, load_m1_parquet
from engine.costs import get_cost_spec
from engine.simulator import HAS_CPP_BACKEND, run_simulation
from engine.timezone import DEFAULT_SERVER_TZ, utc_ns_to_server_components
from research.ibs_cross_asset_study import _lagged_inv_vol_rp_series
from research.multiple_testing_audit import run_full_60_variant_audit
from strategies.atr_candle_breakout import generate_signals as atr_bo_signals
from strategies.failed_break_retest import generate_signals as fbr_signals
from strategies.ibs_mean_reversion import generate_signals as ibs_signals
from strategies.momentum_12m import generate_signals as mom12_signals

DATA_DIR = ROOT / "data" / "parquet"
REPORTS_DIR = ROOT / "reports"

# Institutional dark theme palette
BG_FIG = "#0d1117"
BG_AX = "#161b22"
GRID_COL = "#30363d"
TEXT_MAIN = "#e6edf3"
TEXT_MUTED = "#8b949e"
C_CHAMP = "#58a6ff"
C_GROUPED = "#d29922"
C_NQ = "#3fb950"
C_DAX = "#8b949e"
C_BONF = "#f85149"
C_BH = "#d29922"
C_RW = "#58a6ff"
C_PF1 = "#3fb950"
C_PF2 = "#58a6ff"


def _apply_dark_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_AX)
    ax.grid(True, color=GRID_COL, linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID_COL)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)


def _drawdown_pct(eq: pd.Series) -> pd.Series:
    return (eq / eq.cummax() - 1.0) * 100.0


def _plot_portfolio_chart(
    panel_70: pd.DataFrame,
    out_path: Path,
) -> None:
    r_dax = panel_70["DAX_NoSL"]
    r_nq = panel_70["NQ_IBS_NoSL"]
    r_sp = panel_70["SP500_IBS_NoSL"]

    r_champ = _lagged_inv_vol_rp_series({"DAX_NoSL": r_dax, "NQ_IBS_NoSL": r_nq})
    us_ibs = _lagged_inv_vol_rp_series({"NQ_IBS_NoSL": r_nq, "SP500_IBS_NoSL": r_sp})
    r_grouped = _lagged_inv_vol_rp_series({"DAX_NoSL": r_dax, "US_IBS_Sleeve": us_ibs})

    eq_dax = (1.0 + r_dax).cumprod()
    eq_nq = (1.0 + r_nq).cumprod()
    eq_champ = (1.0 + r_champ).cumprod()
    eq_grouped = (1.0 + r_grouped).cumprod()

    dd_dax = _drawdown_pct(eq_dax)
    dd_nq = _drawdown_pct(eq_nq)
    dd_champ = _drawdown_pct(eq_champ)
    dd_grouped = _drawdown_pct(eq_grouped)

    m_c = compute_metrics(None, r_champ)
    yr_ret = (1.0 + r_champ).groupby(r_champ.index.year).prod() - 1.0
    pos_yrs = f"{int((yr_ret > 0).sum())}/{len(yr_ret)}"
    corr_dn = float(r_dax.corr(r_nq))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.0, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.55, 1.0]}
    )
    fig.patch.set_facecolor(BG_FIG)
    fig.subplots_adjust(hspace=0.10, left=0.075, right=0.97, top=0.89, bottom=0.08)

    _apply_dark_ax(ax1)
    _apply_dark_ax(ax2)

    # Top panel: Compounded equity curves
    ax1.plot(eq_dax.index, eq_dax.values, color=C_DAX, lw=1.25, alpha=0.9, label="DAX_NoSL (Standalone)")
    ax1.plot(eq_nq.index, eq_nq.values, color=C_NQ, lw=1.35, alpha=0.92, label="NQ_IBS_NoSL (Standalone)")
    ax1.plot(
        eq_grouped.index, eq_grouped.values, color=C_GROUPED, lw=1.45, ls="--",
        alpha=0.95, label="DAX+(NQ+SP500)_GroupedRP_1x",
    )
    ax1.plot(eq_champ.index, eq_champ.values, color=C_CHAMP, lw=2.3, label="DAX+NQ_IBS_NoSL_RP_1x (Champion)")
    ax1.axhline(1.0, color=TEXT_MUTED, lw=0.7, ls=":", alpha=0.6)
    ax1.set_ylabel("Compounded Equity (1.0 = Start)", color=TEXT_MAIN, fontsize=10, fontweight="bold")
    ax1.legend(
        loc="upper left", frameon=True, facecolor=BG_FIG, edgecolor=GRID_COL,
        labelcolor=TEXT_MAIN, fontsize=8.8, ncol=2,
    )

    # Bottom panel: Drawdown curves + compact metric box
    ax2.plot(dd_dax.index, dd_dax.values, color=C_DAX, lw=1.0, alpha=0.75, label="DAX_NoSL")
    ax2.plot(dd_nq.index, dd_nq.values, color=C_NQ, lw=1.0, alpha=0.75, label="NQ_IBS_NoSL")
    ax2.plot(dd_grouped.index, dd_grouped.values, color=C_GROUPED, lw=1.2, ls="--", alpha=0.85, label="Grouped RP")
    ax2.plot(dd_champ.index, dd_champ.values, color=C_CHAMP, lw=1.9, label="Champion RP")
    ax2.fill_between(dd_champ.index, dd_champ.values, 0.0, color=C_CHAMP, alpha=0.18)
    ax2.axhline(0.0, color=TEXT_MUTED, lw=0.7, alpha=0.7)
    ax2.set_ylabel("Drawdown (%)", color=TEXT_MAIN, fontsize=10, fontweight="bold")
    ax2.set_xlabel("Date (UTC Aligned Daily Returns)", color=TEXT_MAIN, fontsize=10)
    min_dd = float(min(dd_dax.min(), dd_nq.min(), dd_grouped.min(), dd_champ.min()))
    ax2.set_ylim(min_dd * 1.15, 2.2)

    box_txt = (
        f"DAX+NQ_IBS RP_1x: +{m_c.total_return * 100:.2f}% | "
        f"CAGR {m_c.cagr * 100:.2f}% | "
        f"Sharpe {m_c.sharpe:.2f} | "
        f"MaxDD {m_c.max_drawdown * 100:.2f}% | "
        f"{pos_yrs} Yrs | Corr {corr_dn:+.2f}"
    )
    ax2.text(
        0.99, 0.94, box_txt,
        transform=ax2.transAxes,
        ha="right", va="top",
        fontsize=8.3, color=TEXT_MAIN, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=BG_FIG, edgecolor=C_CHAMP, linewidth=1.0, alpha=0.95),
    )

    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.suptitle(
        "Champion 2-Sleeve Risk-Parity Portfolio: DAX Turnaround Tuesday + NQ IBS (2016–2026)",
        color=TEXT_MAIN, fontsize=13, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.922,
        "Real Dukascopy Bid+Ask M1 (1.0x Costs)  |  Strictly Lagged 60d Rolling Inverse-Volatility Weights (shift(1), 1.0x Natural Scale)",
        ha="center", color=TEXT_MUTED, fontsize=9.2,
    )
    fig.savefig(out_path, dpi=150, facecolor=BG_FIG, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def _plot_stepdown_chart(
    panel_names: list[str],
    p_bonf70: np.ndarray,
    q_bh70: np.ndarray,
    p_rw20: np.ndarray,
    n_eff_pr: float,
    ibs_pf_1x: dict[str, float],
    ibs_pf_2x: dict[str, float],
    out_path: Path,
) -> None:
    strats_8 = [
        "NQ_IBS_NoSL",
        "DAX_NoSL",
        "SP500_IBS_NoSL",
        "NQ_IBS_SL_2xATR14",
        "DAX_SL_2xATR14",
        "Gold_V3_M1_VolFilter",
        "USDJPY_DRB_OCO_6h",
        "DAX_IBS_NoSL",
    ]
    labels_8 = [
        "NQ_IBS_NoSL",
        "DAX_NoSL",
        "SP500_IBS_NoSL",
        "NQ_IBS_SL_2xATR14",
        "DAX_SL_2xATR14",
        "Gold_V3_VolFilter",
        "USDJPY_DRB_OCO",
        "DAX_IBS_NoSL",
    ]
    idxs = [panel_names.index(s) for s in strats_8]
    v_bonf = np.array([p_bonf70[i] for i in idxs], dtype=np.float64)
    v_bh = np.array([q_bh70[i] for i in idxs], dtype=np.float64)
    v_rw = np.array([p_rw20[i] for i in idxs], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 6.6), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.patch.set_facecolor(BG_FIG)
    fig.subplots_adjust(wspace=0.22, left=0.14, right=0.97, top=0.84, bottom=0.13)

    _apply_dark_ax(ax1)
    _apply_dark_ax(ax2)

    # Left panel: horizontal grouped bar chart (best strategy at top)
    y = np.arange(len(strats_8))[::-1]
    h = 0.25
    b1 = ax1.barh(y + h, v_bonf, height=h, color=C_BONF, alpha=0.92, label="p_bonf_r70 (Independence)")
    b2 = ax1.barh(y, v_bh, height=h, color=C_BH, alpha=0.92, label="q_BH_r70 (BH-FDR)")
    b3 = ax1.barh(y - h, v_rw, height=h, color=C_RW, alpha=0.95, label="p_RW_blk20 (Romano-Wolf)")

    ax1.axvline(0.05, color="#f0f6fc", lw=1.2, ls="--", alpha=0.85, zorder=1, label="α = 0.05")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_8, color=TEXT_MAIN, fontsize=9.2, fontweight="bold")
    ax1.set_xlim(0.0, 1.18)
    ax1.set_xlabel("Adjusted p-value / q-value (lower is stronger)", color=TEXT_MAIN, fontsize=9.8, fontweight="bold")
    ax1.set_title(
        f"Adjusted Significance  (M_panel = 70  |  N_eff_PR = {n_eff_pr:.2f}  |  B = 10,000 CBB)",
        color=TEXT_MAIN, fontsize=10.5, fontweight="bold", pad=10,
    )

    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            lbl = "<0.001" if w < 0.001 else f"{w:.3f}"
            ax1.text(
                w + 0.014, bar.get_y() + bar.get_height() / 2.0,
                lbl, va="center", ha="left", color=TEXT_MUTED, fontsize=7.2, zorder=4,
                bbox=dict(boxstyle="square,pad=0.1", facecolor=BG_AX, edgecolor="none", alpha=0.88),
            )

    ax1.legend(
        loc="upper right", frameon=True, facecolor=BG_FIG, edgecolor=GRID_COL,
        labelcolor=TEXT_MAIN, fontsize=8.3,
    )

    # Right panel: Out-of-Asset IBS PF (1.0x vs 2.0x Real Ask)
    ibs_keys = ["NQ_IBS_NoSL", "SP500_IBS_NoSL", "DAX_IBS_NoSL"]
    ibs_lbls = ["NQ_IBS_NoSL\n(US Tech, 15:55 NY)", "SP500_IBS_NoSL\n(US SPX, 15:55 NY)", "DAX_IBS_NoSL\n(DE 40, 17:25 BER)"]
    x = np.arange(len(ibs_keys))
    bw = 0.34
    p1 = [ibs_pf_1x[k] for k in ibs_keys]
    p2 = [ibs_pf_2x[k] for k in ibs_keys]
    bars1 = ax2.bar(x - bw / 2.0, p1, width=bw, color=C_PF1, alpha=0.92, label="1.0x Real Ask")
    bars2 = ax2.bar(x + bw / 2.0, p2, width=bw, color=C_PF2, alpha=0.92, label="2.0x Real Ask")
    ax2.axhline(1.0, color=C_BONF, lw=1.2, ls="--", alpha=0.9, zorder=1, label="Breakeven (PF = 1.0)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ibs_lbls, color=TEXT_MAIN, fontsize=8.7, fontweight="bold")
    ax2.set_ylim(0.0, max(p1) * 1.22)
    ax2.set_ylabel("Profit Factor (2016–2026)", color=TEXT_MAIN, fontsize=9.8, fontweight="bold")
    ax2.set_title(
        "Out-of-Asset IBS Robustness (Zero Param Change)",
        color=TEXT_MAIN, fontsize=10.5, fontweight="bold", pad=10,
    )
    for bars in (bars1, bars2):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0, hv + 0.045,
                f"{hv:.2f}", ha="center", va="bottom", color=TEXT_MAIN, fontsize=8.8, fontweight="bold",
                zorder=4, bbox=dict(boxstyle="square,pad=0.12", facecolor=BG_AX, edgecolor="none", alpha=0.92),
            )
    ax2.legend(
        loc="upper right", frameon=True, facecolor=BG_FIG, edgecolor=GRID_COL,
        labelcolor=TEXT_MAIN, fontsize=8.2,
    )

    fig.suptitle(
        "Correlation-Aware Multiple Testing (M = 70) & Out-of-Asset IBS Validation (2016–2026)",
        color=TEXT_MAIN, fontsize=13, fontweight="bold", y=0.955,
    )
    fig.text(
        0.5, 0.905,
        "Aligned Real Dukascopy Daily Returns (T = 2,878 × 70)  |  Zero Synthetic Data  |  Newey-West Bartlett HAC Studentized Step-Down",
        ha="center", color=TEXT_MUTED, fontsize=9.2,
    )
    fig.savefig(out_path, dpi=150, facecolor=BG_FIG, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    assert HAS_CPP_BACKEND, "C++20 backend required!"
    print("Loading 5 real Dukascopy M1 Bid+Ask datasets...")
    datasets = {}
    for sym in ("USATECHIDXUSD", "USA500IDXUSD", "DEUIDXEUR", "XAUUSD", "USDJPY"):
        df = load_m1_parquet(DATA_DIR / f"{sym}_M1.parquet")
        arr = dataframe_to_arrays(df)
        st = utc_ns_to_server_components(arr["timestamps_ns"], tz_name=DEFAULT_SERVER_TZ)
        cost = get_cost_spec(sym)
        datasets[sym] = (arr, st, cost)

    nq_arr, nq_st, nq_cost = datasets["USATECHIDXUSD"]
    spx_arr, spx_st, spx_cost = datasets["USA500IDXUSD"]
    dax_arr, dax_st, dax_cost = datasets["DEUIDXEUR"]
    xau_arr, xau_st, xau_cost = datasets["XAUUSD"]
    jpy_arr, jpy_st, jpy_cost = datasets["USDJPY"]

    print("Building real T x 70 daily-return panel...")
    mt60 = run_full_60_variant_audit(
        dax_arr, dax_st, xau_arr, xau_st, jpy_arr, jpy_st, return_daily_returns=True
    )
    pool60_df = mt60["pool_df"]
    ret60_map = mt60["daily_returns"]

    panel_series: dict[str, pd.Series] = {v: ret60_map[v] for v in pool60_df["Variant"]}
    panel_names: list[str] = list(pool60_df["Variant"])
    p_raw_list: list[float] = list(pool60_df["p_raw"].to_numpy(dtype=np.float64))

    exp_specs = [
        ("NQ_IBS_NoSL", "USATECHIDXUSD", ibs_signals(nq_arr, session_tz="America/New_York", close_time="15:55", sl_atr_mult=None)),
        ("NQ_IBS_SL_2xATR14", "USATECHIDXUSD", ibs_signals(nq_arr, session_tz="America/New_York", close_time="15:55", sl_atr_mult=2.0, atr_days=14)),
        ("XAU_ATR_BO", "XAUUSD", atr_bo_signals(xau_arr)),
        ("NQ_MOM12", "USATECHIDXUSD", mom12_signals(nq_arr)),
        ("SP500_MOM12", "USA500IDXUSD", mom12_signals(spx_arr)),
        ("SP500_4H_FBR", "USA500IDXUSD", fbr_signals(spx_arr)),
        ("SP500_IBS_NoSL", "USA500IDXUSD", ibs_signals(spx_arr, session_tz="America/New_York", close_time="15:55", sl_atr_mult=None)),
        ("SP500_IBS_SL_2xATR14", "USA500IDXUSD", ibs_signals(spx_arr, session_tz="America/New_York", close_time="15:55", sl_atr_mult=2.0, atr_days=14)),
        ("DAX_IBS_NoSL", "DEUIDXEUR", ibs_signals(dax_arr, session_tz="Europe/Berlin", close_time="17:25", sl_atr_mult=None)),
        ("DAX_IBS_SL_2xATR14", "DEUIDXEUR", ibs_signals(dax_arr, session_tz="Europe/Berlin", close_time="17:25", sl_atr_mult=2.0, atr_days=14)),
    ]

    ibs_pf_1x: dict[str, float] = {}
    ibs_pf_2x: dict[str, float] = {}
    for nm, sym, sig in exp_specs:
        arr, st, cost = datasets[sym]
        sim1 = run_simulation(arr, st, sig, cost, cost_multiplier=1.0, backend="cpp")
        m1 = compute_metrics(sim1.trades, sim1.daily_returns, bar_max_drawdown=sim1.bar_max_drawdown)
        panel_names.append(nm)
        panel_series[nm] = sim1.daily_returns
        p_raw_list.append(m1.p_value)
        if nm in ("NQ_IBS_NoSL", "SP500_IBS_NoSL", "DAX_IBS_NoSL"):
            ibs_pf_1x[nm] = float(m1.profit_factor)
            sim2 = run_simulation(arr, st, sig, cost, cost_multiplier=2.0, backend="cpp")
            m2 = compute_metrics(sim2.trades, sim2.daily_returns, bar_max_drawdown=sim2.bar_max_drawdown)
            ibs_pf_2x[nm] = float(m2.profit_factor)

    panel_70 = pd.DataFrame(panel_series).sort_index().fillna(0.0)[panel_names]
    assert panel_70.shape[1] == 70

    p_panel70 = np.asarray(p_raw_list, dtype=np.float64)
    p_bonf70 = np.array([bonferroni_adjust(float(p), 70) for p in p_panel70], dtype=np.float64)
    q_bh70 = benjamini_hochberg_fdr(p_panel70)
    neff70 = effective_independent_trials(panel_70)
    rw20 = romano_wolf_stepdown(panel_70, block_size=20, n_boot=10000, seed=42)

    out1 = REPORTS_DIR / "dax_nq_ibs_portfolio_equity_dd.png"
    out2 = REPORTS_DIR / "multiple_testing_stepdown_m70.png"
    print(f"Rendering {out1.name} & {out2.name}...")
    _plot_portfolio_chart(panel_70, out1)
    _plot_stepdown_chart(
        panel_names, p_bonf70, q_bh70, rw20.p_values, neff70.n_eff_pr, ibs_pf_1x, ibs_pf_2x, out2
    )
    print(f"Done in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
