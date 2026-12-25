"""End-to-end M1 backtest, stress-test, portfolio, and reporting CLI.

Example
-------
    python run_research.py --strategies all
    python run_research.py --strategies channel_breakout daily_range_breakout
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analytics.metrics import (
    PerformanceMetrics,
    compute_drawdown_series,
    compute_metrics,
    format_underwater_days,
)
from analytics.multiple_testing import (
    N_REPO_TOTAL,
    bonferroni_adjust,
    build_variant_inventory_df,
    get_family_n,
)
from analytics.portfolio import PortfolioResult, build_risk_parity_portfolio
from analytics.robustness import (
    DEFAULT_COST_MULTIPLIERS,
    DEFAULT_PARAM_GRIDS,
    MonteCarloResult,
    run_cost_stress_test,
    run_monte_carlo_block_bootstrap,
    run_monte_carlo_bootstrap,
    run_parameter_scan,
)
from data.loader import dataframe_to_arrays, load_m1_parquet
from engine.costs import get_cost_spec
from engine.simulator import SimulationResult, run_simulation
from engine.timezone import DEFAULT_SERVER_TZ, ServerTimeArrays, utc_ns_to_server_components
from strategies import (
    channel_breakout_signals,
    daily_range_breakout_signals,
    turnaround_tuesday_signals,
)
from strategies.base import SignalArrays


@dataclass(frozen=True)
class StrategySpec:
    key: str
    display_name: str
    symbol: str
    signal_fn: Callable[..., SignalArrays]
    default_kwargs: dict
    param_name: str
    param_values: list[int]


STRATEGY_REGISTRY: dict[str, StrategySpec] = {
    "turnaround_tuesday": StrategySpec(
        key="turnaround_tuesday",
        display_name="Turnaround Tuesday (DAX 40 / DEUIDXEUR)",
        symbol="DEUIDXEUR",
        signal_fn=turnaround_tuesday_signals,
        default_kwargs={"sma_days": 40, "entry_hour": 9, "entry_minute": 5, "exit_hour": 22, "exit_minute": 55},
        param_name=DEFAULT_PARAM_GRIDS["turnaround_tuesday"][0],
        param_values=DEFAULT_PARAM_GRIDS["turnaround_tuesday"][1],
    ),
    "channel_breakout": StrategySpec(
        key="channel_breakout",
        display_name="H1 Channel Breakout (Gold / XAUUSD)",
        symbol="XAUUSD",
        signal_fn=channel_breakout_signals,
        default_kwargs={
            "lookback_hours": 175,
            "sl_pct": 0.005,
            "tp_pct": 0.010,
            "trail_activation_pct": 0.005,
            "trail_offset_pct": 0.005,
        },
        param_name=DEFAULT_PARAM_GRIDS["channel_breakout"][0],
        param_values=DEFAULT_PARAM_GRIDS["channel_breakout"][1],
    ),
    "daily_range_breakout": StrategySpec(
        key="daily_range_breakout",
        display_name="Daily Range Breakout OCO (USD/JPY)",
        symbol="USDJPY",
        signal_fn=daily_range_breakout_signals,
        default_kwargs={"range_hours": 6, "exit_hour": 21, "exit_minute": 0},
        param_name=DEFAULT_PARAM_GRIDS["daily_range_breakout"][0],
        param_values=DEFAULT_PARAM_GRIDS["daily_range_breakout"][1],
    ),
}


@dataclass
class StrategyReportBundle:
    spec: StrategySpec
    bar_count: int
    start_utc: str
    end_utc: str
    simulation: SimulationResult
    metrics: PerformanceMetrics
    cost_stress: pd.DataFrame
    sensitivity: pd.DataFrame
    monte_carlo: MonteCarloResult
    monte_carlo_b5: MonteCarloResult
    monte_carlo_b10: MonteCarloResult


def _fmt_pct(val: float) -> str:
    return f"{val * 100.0:.2f}%"


def _fmt_pf(val: float) -> str:
    if np.isinf(val):
        return "inf"
    return f"{val:.2f}"


def _plot_equity_curves(
    bundles: list[StrategyReportBundle],
    portfolio: PortfolioResult | None,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for b in bundles:
        if not b.simulation.daily_equity.empty:
            ax.plot(
                b.simulation.daily_equity.index,
                b.simulation.daily_equity.values,
                label=f"{b.spec.key} ({b.spec.symbol})",
                linewidth=1.6,
            )
    if portfolio is not None and not portfolio.daily_equity.empty:
        ax.plot(
            portfolio.daily_equity.index,
            portfolio.daily_equity.values,
            label="Risk-Parity Portfolio",
            linewidth=2.2,
            linestyle="--",
            color="black",
        )
    ax.axhline(1.0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_title("Equity Curves (Base = 1.0, Cost = 1.0x)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_drawdowns(
    bundles: list[StrategyReportBundle],
    portfolio: PortfolioResult | None,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.0))
    for b in bundles:
        if not b.simulation.daily_equity.empty:
            dd = compute_drawdown_series(b.simulation.daily_equity) * 100.0
            ax.plot(dd.index, dd.values, label=b.spec.key, linewidth=1.4)
    if portfolio is not None and not portfolio.daily_equity.empty:
        pdd = compute_drawdown_series(portfolio.daily_equity) * 100.0
        ax.plot(
            pdd.index,
            pdd.values,
            label="Risk-Parity Portfolio",
            linewidth=2.0,
            linestyle="--",
            color="black",
        )
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_title("Daily Mark-to-Market Drawdown (%)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_sensitivity_heatmap(bundle: StrategyReportBundle, out_path: Path) -> None:
    df = bundle.sensitivity
    metrics_cols = ["sharpe", "total_return_pct", "profit_factor", "max_dd_pct"]
    labels = ["Sharpe", "Return %", "PF", "Max DD %"]

    mat = df[metrics_cols].to_numpy(dtype=np.float64).T
    # Replace inf for visualization scaling only
    finite_mat = np.where(np.isfinite(mat), mat, np.nan)
    norm_mat = np.zeros_like(mat)
    for r in range(mat.shape[0]):
        row = finite_mat[r]
        if np.all(np.isnan(row)):
            continue
        rmin = np.nanmin(row)
        rmax = np.nanmax(row)
        if rmax > rmin:
            norm_mat[r] = np.nan_to_num((row - rmin) / (rmax - rmin), nan=0.5)
        else:
            norm_mat[r] = 0.5
        # Invert DD coloring so lower drawdown looks better
        if metrics_cols[r] == "max_dd_pct":
            norm_mat[r] = 1.0 - norm_mat[r]

    fig, ax = plt.subplots(figsize=(max(7.5, len(df) * 0.95), 3.8))
    im = ax.imshow(norm_mat, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels([str(v) for v in df["param_value"].tolist()])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel(bundle.spec.param_name)
    ax.set_title(f"Parameter Sensitivity Heatmap: {bundle.spec.display_name}")

    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            txt = "inf" if np.isinf(val) else f"{val:.2f}"
            ax.text(c, r, txt, ha="center", va="center", color="black", fontsize=8.5)

    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Relative Score")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_cost_stress(bundles: list[StrategyReportBundle], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for b in bundles:
        df = b.cost_stress
        axes[0].plot(
            df["cost_multiplier"], df["total_return_pct"], marker="o", label=b.spec.key
        )
        axes[1].plot(df["cost_multiplier"], df["sharpe"], marker="o", label=b.spec.key)
    axes[0].axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    axes[1].axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    axes[0].set_title("Cost Stress: Total Return (%)")
    axes[0].set_xlabel("Cost Multiplier")
    axes[0].set_ylabel("Total Return (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].set_title("Cost Stress: Sharpe Ratio")
    axes[1].set_xlabel("Cost Multiplier")
    axes[1].set_ylabel("Sharpe")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_monte_carlo(bundles: list[StrategyReportBundle], out_path: Path) -> None:
    n = len(bundles)
    fig, axes = plt.subplots(1, n, figsize=(max(5.0, 4.4 * n), 4.0), squeeze=False)
    for idx, b in enumerate(bundles):
        ax = axes[0, idx]
        mc = b.monte_carlo
        if mc.n_trades > 0:
            ax.hist(mc.bootstrap_max_dds * 100.0, bins=25, alpha=0.75, color="#2b6cb0", edgecolor="white")
            ax.axvline(mc.observed_max_dd * 100.0, color="black", linestyle="--", linewidth=1.6, label="Observed")
            ax.axvline(mc.ci95_high_dd * 100.0, color="#c53030", linestyle=":", linewidth=1.6, label="95% CI High")
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No trades in sample", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{b.spec.key}\n({mc.n_iterations} iters, {mc.n_trades} trades)")
        ax.set_xlabel("Bootstrap Max DD (%)")
        ax.set_ylabel("Frequency")
        ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_correlation_matrix(portfolio: PortfolioResult, out_path: Path) -> None:
    corr = portfolio.correlation_matrix
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    labels = list(corr.columns)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    for r in range(len(labels)):
        for c in range(len(labels)):
            ax.text(
                c,
                r,
                f"{corr.iloc[r, c]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=10,
            )
    ax.set_title("Daily Return Correlation Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _df_to_markdown(df: pd.DataFrame, int_cols: set[str] | None = None) -> str:
    """Simple dependency-free Markdown table renderer with clean integer formatting."""
    if df.empty:
        return "_No rows._"
    ints = set(int_cols or {"year", "trades", "total_trades", "bars"})
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for row in df.to_dict(orient="records"):
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            elif c in ints and isinstance(v, (float, np.floating)) and np.isfinite(v) and float(v).is_integer():
                cells.append(str(int(round(float(v)))))
            elif isinstance(v, (float, np.floating)):
                cells.append("inf" if np.isinf(v) else f"{float(v):.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write_markdown_report(
    bundles: list[StrategyReportBundle],
    portfolio: PortfolioResult | None,
    cost_multiplier: float,
    out_path: Path,
) -> None:
    lines: list[str] = [
        "# Quantitative M1 Backtest & Robustness Report",
        "",
        f"- **Broker Server Timezone:** `{DEFAULT_SERVER_TZ}` (EET/EEST, DST-aware)",
        f"- **Baseline Cost Multiplier:** `{cost_multiplier:.1f}x`",
        f"- **Intra-Bar Execution Rule:** Conservative (SL always precedes TP on the same M1 bar)",
        "",
        "## Overview KPIs",
        "",
    ]

    summary_rows = []
    for b in bundles:
        m = b.metrics
        n_fam = get_family_n(b.spec.key)
        p_bf = bonferroni_adjust(m.p_value, n_fam)
        p_br = bonferroni_adjust(m.p_value, N_REPO_TOTAL)
        uw_lbl = format_underwater_days(m.max_underwater_days, m.max_underwater_unrecovered)
        summary_rows.append(
            {
                "strategy": b.spec.key,
                "symbol": b.spec.symbol,
                "bars": b.bar_count,
                "trades": m.total_trades,
                "win_rate": _fmt_pct(m.win_rate),
                "profit_factor": _fmt_pf(m.profit_factor),
                "total_return": _fmt_pct(m.total_return),
                "sharpe": f"{m.sharpe:.2f}",
                "sortino": f"{m.sortino:.2f}",
                "calmar": f"{m.calmar:.2f}",
                "realized_dd": _fmt_pct(m.realized_max_drawdown),
                "bar_mtm_dd": _fmt_pct(m.bar_max_drawdown),
                "max_underwater": uw_lbl,
                "cvar_5": _fmt_pct(m.cvar_5),
                "t_stat": f"{m.t_stat:.2f}",
                "p_raw": f"{m.p_value:.4f}",
                "p_bonf_fam": f"{p_bf:.4f} (N={n_fam})",
                "p_bonf_repo": f"{p_br:.4f} (N={N_REPO_TOTAL})",
            }
        )
    if portfolio is not None:
        pm = portfolio.metrics
        p_uw = format_underwater_days(pm.max_underwater_days, pm.max_underwater_unrecovered)
        summary_rows.append(
            {
                "strategy": "PORTFOLIO (Risk-Parity)",
                "symbol": "ALL",
                "bars": "-",
                "trades": "-",
                "win_rate": "-",
                "profit_factor": "-",
                "total_return": _fmt_pct(pm.total_return),
                "sharpe": f"{pm.sharpe:.2f}",
                "sortino": f"{pm.sortino:.2f}",
                "calmar": f"{pm.calmar:.2f}",
                "realized_dd": _fmt_pct(pm.realized_max_drawdown),
                "bar_mtm_dd": _fmt_pct(pm.bar_max_drawdown),
                "max_underwater": p_uw,
                "cvar_5": "-",
                "t_stat": "-",
                "p_raw": "-",
                "p_bonf_fam": "-",
                "p_bonf_repo": "-",
            }
        )

    lines.append(_df_to_markdown(pd.DataFrame(summary_rows)))
    lines.extend(
        [
            "",
            "### Multiple-Testing Variant Inventory",
            "",
            _df_to_markdown(build_variant_inventory_df(), int_cols={"Structural", "Param_Grid", "N_Total"}),
            "",
        ]
    )
    lines.extend(
        [
            "",
            "## Portfolio Charts",
            "",
            "![Equity Curves](equity_curves.png)",
            "",
            "![Drawdowns](drawdowns.png)",
            "",
            "![Cost Stress](cost_stress.png)",
            "",
            "![Monte Carlo Bootstrap](monte_carlo.png)",
            "",
        ]
    )

    if portfolio is not None and len(bundles) >= 1:
        lines.extend(
            [
                "## Daily Return Correlation Matrix",
                "",
                _df_to_markdown(portfolio.correlation_matrix.reset_index().rename(columns={"index": "strategy"})),
                "",
                "![Correlation Matrix](correlation_matrix.png)",
                "",
            ]
        )

    for b in bundles:
        m = b.metrics
        mc = b.monte_carlo
        rec_label = (
            f"{m.max_dd_recovery_days}d"
            if (m.dd_recovered and m.max_dd_recovery_days is not None)
            else f">{m.max_dd_recovery_days}d (unrecovered)"
        )
        uw_label = format_underwater_days(m.max_underwater_days, m.max_underwater_unrecovered)
        mc_df = pd.DataFrame(
            [
                {
                    "Method": lbl,
                    "Block_Size": mr.block_size,
                    "Observed_DD%": mr.observed_max_dd * 100.0,
                    "Median_DD%": mr.median_dd * 100.0,
                    "P95_DD%": mr.p95_worst_dd * 100.0,
                    "CI95_High%": mr.ci95_high_dd * 100.0,
                    "Median_Ret%": mr.median_total_return * 100.0,
                    "Prob_Loss%": mr.prob_loss * 100.0,
                }
                for lbl, mr in (
                    ("IID Bootstrap", mc),
                    ("Circular Block (b=5)", b.monte_carlo_b5),
                    ("Circular Block (b=10)", b.monte_carlo_b10),
                )
            ]
        )
        lines.extend(
            [
                f"## {b.spec.display_name}",
                "",
                f"- **Data Range (UTC):** `{b.start_utc}` → `{b.end_utc}` (`{b.bar_count:,}` M1 bars)",
                f"- **Max DD / Recovery:** Realized `{_fmt_pct(m.realized_max_drawdown)}` | Bar MTM `{_fmt_pct(m.bar_max_drawdown)}` | Daily EOD `{_fmt_pct(m.daily_max_drawdown)}` / `{rec_label}` | **Max Underwater:** `{uw_label}`",
                f"- **MAE (Avg / Worst):** `{_fmt_pct(m.avg_mae)}` / `{_fmt_pct(m.worst_mae)}`",
                f"- **Monte Carlo ({mc.n_iterations} iters, IID bootstrap):** Observed DD `{_fmt_pct(mc.observed_max_dd)}`, Median `{_fmt_pct(mc.median_dd)}`, 95% CI `[{_fmt_pct(mc.ci95_low_dd)}, {_fmt_pct(mc.ci95_high_dd)}]`, P95 worst `{_fmt_pct(mc.p95_worst_dd)}`",
                "",
                "### Monte Carlo Comparison (IID vs. Circular Block Bootstrap)",
                "",
                _df_to_markdown(mc_df, int_cols={"Block_Size"}),
                "",
                "### Yearly Performance",
                "",
                _df_to_markdown(m.yearly_table),
                "",
                "### Cost Stress Test",
                "",
                _df_to_markdown(b.cost_stress),
                "",
                "### Parameter Sensitivity",
                "",
                _df_to_markdown(b.sensitivity),
                "",
                f"![Sensitivity {b.spec.key}](sensitivity_{b.spec.key}.png)",
                "",
            ]
        )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(
    strategy_keys: list[str],
    data_dir: Path,
    reports_dir: Path,
    start: str | None = None,
    end: str | None = None,
    cost_multiplier: float = 1.0,
    mc_iterations: int = 1000,
) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    bundles: list[StrategyReportBundle] = []
    symbol_cache: dict[str, tuple[dict[str, np.ndarray], ServerTimeArrays, str, str, int]] = {}

    for key in strategy_keys:
        spec = STRATEGY_REGISTRY[key]
        if spec.symbol not in symbol_cache:
            parquet_path = data_dir / "parquet" / f"{spec.symbol}_M1.parquet"
            df = load_m1_parquet(parquet_path, start=start, end=end)
            if df.empty:
                raise RuntimeError(f"Loaded empty M1 dataset from {parquet_path}")
            arrays = dataframe_to_arrays(df)
            server_time = utc_ns_to_server_components(arrays["timestamps_ns"], DEFAULT_SERVER_TZ)
            symbol_cache[spec.symbol] = (
                arrays,
                server_time,
                str(df["timestamp"].iloc[0]),
                str(df["timestamp"].iloc[-1]),
                int(len(df)),
            )

        arrays, server_time, start_utc, end_utc, bar_count = symbol_cache[spec.symbol]
        cost_spec = get_cost_spec(spec.symbol)

        signals = spec.signal_fn(arrays, server_time, **spec.default_kwargs)
        sim = run_simulation(arrays, server_time, signals, cost_spec, cost_multiplier=cost_multiplier)
        metrics = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)

        stress_df = run_cost_stress_test(
            arrays, server_time, signals, cost_spec, multipliers=DEFAULT_COST_MULTIPLIERS
        )

        fixed_kwargs = {k: v for k, v in spec.default_kwargs.items() if k != spec.param_name}
        sens_df = run_parameter_scan(
            arrays,
            server_time,
            spec.signal_fn,
            spec.param_name,
            spec.param_values,
            cost_spec,
            cost_multiplier=cost_multiplier,
            fixed_kwargs=fixed_kwargs,
        )

        tr_rets = sim.trades["net_return"] if len(sim.trades) > 0 else np.empty(0, dtype=np.float64)
        mc_res = run_monte_carlo_bootstrap(tr_rets, n_iterations=mc_iterations, seed=42, block_size=1)
        mc_b5 = run_monte_carlo_block_bootstrap(tr_rets, block_size=5, n_iterations=mc_iterations, seed=42)
        mc_b10 = run_monte_carlo_block_bootstrap(tr_rets, block_size=10, n_iterations=mc_iterations, seed=42)

        bundle = StrategyReportBundle(
            spec=spec,
            bar_count=bar_count,
            start_utc=start_utc,
            end_utc=end_utc,
            simulation=sim,
            metrics=metrics,
            cost_stress=stress_df,
            sensitivity=sens_df,
            monte_carlo=mc_res,
            monte_carlo_b5=mc_b5,
            monte_carlo_b10=mc_b10,
        )
        bundles.append(bundle)
        _plot_sensitivity_heatmap(bundle, reports_dir / f"sensitivity_{spec.key}.png")

    portfolio: PortfolioResult | None = None
    if bundles:
        daily_map = {b.spec.key: b.simulation.daily_returns for b in bundles}
        portfolio = build_risk_parity_portfolio(daily_map)
        _plot_correlation_matrix(portfolio, reports_dir / "correlation_matrix.png")

    _plot_equity_curves(bundles, portfolio, reports_dir / "equity_curves.png")
    _plot_drawdowns(bundles, portfolio, reports_dir / "drawdowns.png")
    _plot_cost_stress(bundles, reports_dir / "cost_stress.png")
    _plot_monte_carlo(bundles, reports_dir / "monte_carlo.png")

    report_path = reports_dir / "research_summary.md"
    _write_markdown_report(bundles, portfolio, cost_multiplier=cost_multiplier, out_path=report_path)
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run systematic M1 strategy backtests & reports.")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["all"],
        help="Strategy keys ('all' or any of: turnaround_tuesday, channel_breakout, daily_range_breakout).",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Data root directory.")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"), help="Output reports directory.")
    parser.add_argument("--start", type=str, default=None, help="Optional UTC start timestamp filter.")
    parser.add_argument("--end", type=str, default=None, help="Optional UTC end timestamp filter.")
    parser.add_argument("--cost-multiplier", type=float, default=1.0, help="Baseline cost multiplier.")
    parser.add_argument("--mc-iterations", type=int, default=1000, help="Monte Carlo bootstrap iterations.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if "all" in args.strategies:
        keys = list(STRATEGY_REGISTRY.keys())
    else:
        keys = []
        for s in args.strategies:
            if s not in STRATEGY_REGISTRY:
                raise SystemExit(f"Unknown strategy {s!r}. Choices: {list(STRATEGY_REGISTRY)}")
            keys.append(s)

    report_path = run_pipeline(
        strategy_keys=keys,
        data_dir=args.data_dir,
        reports_dir=args.reports_dir,
        start=args.start,
        end=args.end,
        cost_multiplier=args.cost_multiplier,
        mc_iterations=args.mc_iterations,
    )
    print(f"Report generated: {report_path.resolve()}")


if __name__ == "__main__":
    main()
