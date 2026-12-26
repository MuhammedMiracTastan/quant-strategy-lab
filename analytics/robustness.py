"""Robustness analysis: parameter sensitivity, cost stress, Monte Carlo bootstrap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy import optimize

from analytics.metrics import compute_metrics
from engine.costs import InstrumentCostSpec
from engine.simulator import run_simulation
from engine.timezone import ServerTimeArrays
from strategies.base import SignalArrays

DEFAULT_COST_MULTIPLIERS: tuple[float, ...] = (0.0, 1.0, 1.5, 2.0)

DEFAULT_PARAM_GRIDS: dict[str, tuple[str, list[int]]] = {
    "turnaround_tuesday": ("sma_days", list(range(20, 61, 5))),
    "channel_breakout": ("lookback_hours", list(range(100, 251, 25))),
    "daily_range_breakout": ("range_hours", list(range(4, 9, 1))),
}


def run_parameter_scan(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays,
    signal_fn: Callable[..., SignalArrays],
    param_name: str,
    param_values: list[int] | list[float],
    cost_spec: InstrumentCostSpec,
    cost_multiplier: float = 1.0,
    fixed_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Scan a single strategy parameter across ``param_values`` and record KPIs."""
    fixed = dict(fixed_kwargs or {})
    rows = []
    for val in param_values:
        kwargs = {**fixed, param_name: val}
        sigs = signal_fn(arrays, server_time, **kwargs)
        sim = run_simulation(arrays, server_time, sigs, cost_spec, cost_multiplier=cost_multiplier)
        m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
        rows.append(
            {
                "param_name": param_name,
                "param_value": val,
                "total_trades": m.total_trades,
                "win_rate_pct": m.win_rate * 100.0,
                "profit_factor": m.profit_factor,
                "total_return_pct": m.total_return * 100.0,
                "sharpe": m.sharpe,
                "sortino": m.sortino,
                "max_dd_pct": m.max_drawdown * 100.0,
                "cvar_5_pct": m.cvar_5 * 100.0,
                "t_stat": m.t_stat,
                "p_value": m.p_value,
            }
        )
    return pd.DataFrame(rows)


def run_cost_stress_test(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays,
    signals: SignalArrays,
    cost_spec: InstrumentCostSpec,
    multipliers: tuple[float, ...] = DEFAULT_COST_MULTIPLIERS,
) -> pd.DataFrame:
    """Evaluate a fixed signal set across multiple broker cost multipliers."""
    rows = []
    for mult in multipliers:
        sim = run_simulation(arrays, server_time, signals, cost_spec, cost_multiplier=mult)
        m = compute_metrics(sim.trades, sim.daily_returns, bar_max_drawdown=sim.bar_max_drawdown)
        rows.append(
            {
                "cost_multiplier": float(mult),
                "total_trades": m.total_trades,
                "win_rate_pct": m.win_rate * 100.0,
                "profit_factor": m.profit_factor,
                "total_return_pct": m.total_return * 100.0,
                "cagr_pct": m.cagr * 100.0,
                "sharpe": m.sharpe,
                "max_dd_pct": m.max_drawdown * 100.0,
                "avg_trade_bps": m.avg_trade_return * 10_000.0,
            }
        )
    return pd.DataFrame(rows)


@dataclass
class MonteCarloResult:
    """Results from trade- or daily-return Monte Carlo bootstrap simulation."""

    n_iterations: int
    n_trades: int
    observed_max_dd: float
    observed_total_return: float
    shuffle_max_dds: np.ndarray
    bootstrap_max_dds: np.ndarray
    bootstrap_total_returns: np.ndarray
    ci95_low_dd: float
    ci95_high_dd: float
    median_dd: float
    p95_worst_dd: float
    prob_loss: float
    median_total_return: float = 0.0
    block_size: int = 1


def _max_dd_from_return_matrix(ret_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized max drawdown and terminal return for shape ``(iters, n_trades)``."""
    eq = np.cumprod(np.maximum(1.0 + ret_matrix, 1e-12), axis=1)
    # Prepend initial equity 1.0 so drawdowns from initial capital are captured
    ones = np.ones((eq.shape[0], 1), dtype=np.float64)
    eq_full = np.concatenate([ones, eq], axis=1)
    peaks = np.maximum.accumulate(eq_full, axis=1)
    dds = (peaks - eq_full) / np.maximum(peaks, 1e-12)
    max_dds = dds.max(axis=1)
    total_rets = eq[:, -1] - 1.0
    return max_dds, total_rets


def run_monte_carlo_bootstrap(
    trade_returns: np.ndarray,
    n_iterations: int = 1000,
    seed: int = 42,
    block_size: int = 1,
    circular: bool = True,
) -> MonteCarloResult:
    """Run order-permutation and IID/block bootstrap Monte Carlo tests.

    Parameters
    ----------
    block_size : int, default 1
        ``1`` performs standard IID resampling with replacement (preserving
        backward-compatible draws for the same seed). ``> 1`` performs circular
        (when ``circular=True``) or moving (when ``circular=False``) block
        bootstrap to preserve serial dependence and loss clustering.
    """
    if int(block_size) < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}.")
    b_req = int(block_size)

    rets = np.asarray(trade_returns, dtype=np.float64)
    rets = rets[np.isfinite(rets)]
    n_tr = int(rets.size)

    if n_tr == 0:
        zeros = np.zeros(n_iterations, dtype=np.float64)
        return MonteCarloResult(
            n_iterations=n_iterations,
            n_trades=0,
            observed_max_dd=0.0,
            observed_total_return=0.0,
            shuffle_max_dds=zeros,
            bootstrap_max_dds=zeros,
            bootstrap_total_returns=zeros,
            ci95_low_dd=0.0,
            ci95_high_dd=0.0,
            median_dd=0.0,
            p95_worst_dd=0.0,
            prob_loss=0.0,
            median_total_return=0.0,
            block_size=b_req,
        )

    obs_dd_arr, obs_ret_arr = _max_dd_from_return_matrix(rets.reshape(1, -1))
    obs_dd = float(obs_dd_arr[0])
    obs_ret = float(obs_ret_arr[0])

    rng = np.random.default_rng(seed)

    # 1. Permutation (order shuffling without replacement)
    shuffle_mat = np.empty((n_iterations, n_tr), dtype=np.float64)
    for it in range(n_iterations):
        shuffle_mat[it] = rng.permutation(rets)
    shuffle_dds, _ = _max_dd_from_return_matrix(shuffle_mat)

    # 2. Resampling with replacement (IID when block_size == 1, block otherwise)
    if b_req == 1:
        idx = rng.integers(0, n_tr, size=(n_iterations, n_tr))
    else:
        b = min(b_req, n_tr)
        n_blocks = int(np.ceil(n_tr / b))
        offs = np.arange(b, dtype=np.int64)
        if circular:
            starts = rng.integers(0, n_tr, size=(n_iterations, n_blocks))
            idx = ((starts[:, :, None] + offs[None, None, :]) % n_tr).reshape(
                n_iterations, n_blocks * b
            )[:, :n_tr]
        else:
            max_start = max(1, n_tr - b + 1)
            starts = rng.integers(0, max_start, size=(n_iterations, n_blocks))
            idx = (starts[:, :, None] + offs[None, None, :]).reshape(
                n_iterations, n_blocks * b
            )[:, :n_tr]

    boot_mat = rets[idx]
    boot_dds, boot_rets = _max_dd_from_return_matrix(boot_mat)

    ci_low, ci_high = np.percentile(boot_dds, [2.5, 97.5])
    median_dd = float(np.median(boot_dds))
    p95_worst = float(np.percentile(boot_dds, 95.0))
    prob_loss = float((boot_rets < 0.0).mean())
    median_ret = float(np.median(boot_rets))

    return MonteCarloResult(
        n_iterations=n_iterations,
        n_trades=n_tr,
        observed_max_dd=obs_dd,
        observed_total_return=obs_ret,
        shuffle_max_dds=shuffle_dds,
        bootstrap_max_dds=boot_dds,
        bootstrap_total_returns=boot_rets,
        ci95_low_dd=float(ci_low),
        ci95_high_dd=float(ci_high),
        median_dd=median_dd,
        p95_worst_dd=p95_worst,
        prob_loss=prob_loss,
        median_total_return=median_ret,
        block_size=b_req,
    )


def run_monte_carlo_block_bootstrap(
    returns: np.ndarray,
    block_size: int = 5,
    n_iterations: int = 1000,
    seed: int = 42,
    circular: bool = True,
) -> MonteCarloResult:
    """Convenience wrapper for circular/moving block bootstrap Monte Carlo."""
    return run_monte_carlo_bootstrap(
        returns,
        n_iterations=n_iterations,
        seed=seed,
        block_size=block_size,
        circular=circular,
    )


@dataclass(frozen=True)
class BreakevenSlippageResult:
    """Extra one-way/round-trip slippage (bps) where net total return hits 0.0%."""

    be_slip_side_bps: float
    be_slip_rt_bps: float
    linear_approx_side_bps: float
    base_total_return: float
    base_avg_net_bps: float
    root_total_return: float
    root_pf: float
    eval_count: int


def _pf_from_trade_returns(rets: np.ndarray) -> float:
    if rets.size == 0:
        return 0.0
    wins = float(rets[rets > 0.0].sum())
    losses = float(abs(rets[rets < 0.0].sum()))
    if losses > 0.0:
        return float(wins / losses)
    return float("inf") if wins > 0.0 else 0.0


def compute_breakeven_slippage(
    arrays: dict[str, np.ndarray],
    server_time: ServerTimeArrays,
    signals: SignalArrays,
    cost_spec: InstrumentCostSpec,
    cost_multiplier: float = 1.0,
    max_slip_bps: float = 5000.0,
    xtol: float = 1e-4,
) -> BreakevenSlippageResult:
    """Solve for extra slippage (bps per side) where net total return equals 0.0%.

    Real Ask spread, baseline slippage, baseline commission, and swap remain
    fixed at ``cost_multiplier`` while incremental round-trip execution friction
    ``2 * extra_bps_per_side`` is added on top of entry notional using the
    production simulation engine.
    """
    eval_count = 0

    def _run_extra(extra_side_bps: float) -> tuple[float, np.ndarray]:
        nonlocal eval_count
        eval_count += 1
        extra_rt = 2.0 * float(extra_side_bps) * 1e-4
        if cost_multiplier > 0.0:
            adj_spec = InstrumentCostSpec(
                symbol=cost_spec.symbol,
                point_size=cost_spec.point_size,
                spread_pts=cost_spec.spread_pts,
                slippage_pts=cost_spec.slippage_pts,
                commission=cost_spec.commission + extra_rt / float(cost_multiplier),
                swap_long_daily=cost_spec.swap_long_daily,
                swap_short_daily=cost_spec.swap_short_daily,
                swap_3x_weekday=cost_spec.swap_3x_weekday,
            )
            eff_mult = float(cost_multiplier)
        else:
            adj_spec = InstrumentCostSpec(
                symbol=cost_spec.symbol,
                point_size=cost_spec.point_size,
                spread_pts=0.0,
                slippage_pts=0.0,
                commission=extra_rt,
                swap_long_daily=0.0,
                swap_short_daily=0.0,
                swap_3x_weekday=cost_spec.swap_3x_weekday,
            )
            eff_mult = 1.0

        sim = run_simulation(arrays, server_time, signals, adj_spec, cost_multiplier=eff_mult)
        tot_ret = float(sim.daily_equity.iloc[-1] - 1.0) if not sim.daily_equity.empty else 0.0
        rets = (
            np.asarray(sim.trades["net_return"], dtype=np.float64)
            if len(sim.trades) > 0
            else np.empty(0, dtype=np.float64)
        )
        return tot_ret, rets

    base_ret, base_rets = _run_extra(0.0)
    base_avg_bps = float(np.mean(base_rets) * 10_000.0) if base_rets.size > 0 else 0.0
    lin_side_bps = max(0.0, base_avg_bps / 2.0)

    if base_rets.size == 0 or base_ret <= 0.0:
        return BreakevenSlippageResult(
            be_slip_side_bps=0.0,
            be_slip_rt_bps=0.0,
            linear_approx_side_bps=0.0,
            base_total_return=base_ret,
            base_avg_net_bps=base_avg_bps,
            root_total_return=base_ret,
            root_pf=_pf_from_trade_returns(base_rets),
            eval_count=eval_count,
        )

    hi = max(10.0, min(float(max_slip_bps), max(base_avg_bps * 1.25, 10.0)))
    hi_ret, _ = _run_extra(hi)
    while hi_ret > 0.0 and hi < float(max_slip_bps):
        hi = min(hi * 2.0, float(max_slip_bps))
        hi_ret, _ = _run_extra(hi)

    if hi_ret > 0.0:
        root_side = float(hi)
    else:
        root_side = float(
            optimize.brentq(lambda x: _run_extra(x)[0], 0.0, hi, xtol=xtol, rtol=1e-6)
        )

    root_ret, root_rets = _run_extra(root_side)
    return BreakevenSlippageResult(
        be_slip_side_bps=root_side,
        be_slip_rt_bps=2.0 * root_side,
        linear_approx_side_bps=lin_side_bps,
        base_total_return=base_ret,
        base_avg_net_bps=base_avg_bps,
        root_total_return=root_ret,
        root_pf=_pf_from_trade_returns(root_rets),
        eval_count=eval_count,
    )
