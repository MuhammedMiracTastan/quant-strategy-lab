"""Comprehensive trade- and equity-level performance metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class PerformanceMetrics:
    """Summary KPIs and yearly breakdown for a simulated strategy or portfolio."""

    total_trades: int
    win_rate: float
    profit_factor: float
    total_return: float
    cagr: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    daily_max_drawdown: float
    bar_max_drawdown: float
    realized_max_drawdown: float
    max_dd_recovery_days: int | None
    dd_recovered: bool
    cvar_5: float
    avg_trade_return: float
    avg_mae: float
    worst_mae: float
    t_stat: float
    p_value: float
    yearly_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    max_underwater_days: int = 0
    max_underwater_unrecovered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_trades": self.total_trades,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "total_return": self.total_return,
            "cagr": self.cagr,
            "sharpe": self.sharpe,
            "sortino": self.sortino,
            "calmar": self.calmar,
            "max_drawdown": self.max_drawdown,
            "daily_max_drawdown": self.daily_max_drawdown,
            "bar_max_drawdown": self.bar_max_drawdown,
            "realized_max_drawdown": self.realized_max_drawdown,
            "max_dd_recovery_days": self.max_dd_recovery_days,
            "dd_recovered": self.dd_recovered,
            "max_underwater_days": self.max_underwater_days,
            "max_underwater_unrecovered": self.max_underwater_unrecovered,
            "cvar_5": self.cvar_5,
            "avg_trade_return": self.avg_trade_return,
            "avg_mae": self.avg_mae,
            "worst_mae": self.worst_mae,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
        }


def compute_drawdown_series(equity: pd.Series) -> pd.Series:
    """Return non-positive drawdown series ``(eq / peak) - 1``."""
    if equity.empty:
        return pd.Series(dtype=np.float64, index=equity.index)
    running_peak = equity.cummax()
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(running_peak > 0.0, equity / running_peak - 1.0, 0.0)
    return pd.Series(dd, index=equity.index, name=equity.name)


def _compute_max_dd_and_recovery(daily_equity: pd.Series) -> tuple[float, int | None, bool]:
    """Compute positive max drawdown fraction and peak-to-recovery duration in days."""
    if daily_equity.empty:
        return 0.0, 0, True

    eq = daily_equity.to_numpy(dtype=np.float64)
    idx = daily_equity.index
    peak_val = eq[0]
    peak_pos = 0
    max_dd = 0.0
    trough_pos = 0
    dd_peak_pos = 0

    for i in range(eq.shape[0]):
        if eq[i] > peak_val:
            peak_val = eq[i]
            peak_pos = i
        if peak_val > 0.0:
            dd = (peak_val - eq[i]) / peak_val
            if dd > max_dd:
                max_dd = dd
                trough_pos = i
                dd_peak_pos = peak_pos

    if max_dd <= 0.0:
        return 0.0, 0, True

    # Look for first date after trough where equity recovers to dd_peak value
    target = eq[dd_peak_pos]
    for j in range(trough_pos + 1, eq.shape[0]):
        if eq[j] >= target:
            rec_days = int((idx[j] - idx[dd_peak_pos]).days)
            return float(max_dd), rec_days, True

    # Never recovered within sample
    elapsed = int((idx[-1] - idx[dd_peak_pos]).days)
    return float(max_dd), elapsed, False


def compute_max_underwater_duration(daily_equity: pd.Series) -> tuple[int, bool]:
    """Compute longest calendar-day spell spent strictly below the running HWM.

    Includes any ongoing unrecovered underwater tail at the end of the sample.
    Returns ``(max_underwater_days, is_unrecovered)``.
    """
    if daily_equity.empty:
        return 0, False

    eq = daily_equity.to_numpy(dtype=np.float64)
    idx = daily_equity.index
    peak_val = eq[0]
    peak_pos = 0
    in_underwater = False
    uw_start_pos = 0
    max_uw_days = 0
    max_uw_unrecovered = False

    for i in range(eq.shape[0]):
        if eq[i] >= peak_val:
            if in_underwater:
                dur = int((idx[i] - idx[uw_start_pos]).days)
                if dur > max_uw_days:
                    max_uw_days = dur
                    max_uw_unrecovered = False
                in_underwater = False
            peak_val = eq[i]
            peak_pos = i
        else:
            if not in_underwater:
                in_underwater = True
                uw_start_pos = peak_pos

    if in_underwater:
        dur = int((idx[-1] - idx[uw_start_pos]).days)
        if dur > max_uw_days:
            max_uw_days = dur
            max_uw_unrecovered = True

    return int(max_uw_days), bool(max_uw_unrecovered)


def format_underwater_days(days: int, unrecovered: bool) -> str:
    """Format max underwater duration for Markdown reporting."""
    return f">{int(days)}d (unrec)" if unrecovered else f"{int(days)}d"


def _build_yearly_table(
    trades: np.ndarray | None,
    daily_returns: pd.Series,
) -> pd.DataFrame:
    """Build annual return, trade count, win rate, PF, and max DD table."""
    if daily_returns.empty:
        return pd.DataFrame(
            columns=["year", "return_pct", "trades", "win_rate_pct", "profit_factor", "max_dd_pct"]
        )

    years = sorted(daily_returns.index.year.unique())
    trade_years = None
    trade_rets = None
    if trades is not None and len(trades) > 0:
        exit_ts = pd.to_datetime(trades["exit_time_ns"], unit="ns", utc=True)
        trade_years = exit_ts.year.to_numpy()
        trade_rets = trades["net_return"].astype(np.float64)

    rows = []
    for y in years:
        y_rets = daily_returns[daily_returns.index.year == y]
        y_eq = (1.0 + y_rets).cumprod()
        y_total_ret = float(y_eq.iloc[-1] - 1.0) if not y_eq.empty else 0.0
        y_dd = compute_drawdown_series(y_eq)
        y_max_dd = float(abs(y_dd.min())) if not y_dd.empty else 0.0

        if trade_years is not None and trade_rets is not None:
            mask = trade_years == y
            tr = trade_rets[mask]
            n_tr = int(tr.size)
            if n_tr > 0:
                wr = float((tr > 0.0).mean())
                wins = float(tr[tr > 0.0].sum())
                losses = float(abs(tr[tr < 0.0].sum()))
                pf = float(wins / losses) if losses > 0.0 else (float("inf") if wins > 0.0 else 0.0)
            else:
                wr = 0.0
                pf = 0.0
        else:
            n_tr = 0
            wr = 0.0
            pf = 0.0

        rows.append(
            {
                "year": int(y),
                "return_pct": y_total_ret * 100.0,
                "trades": n_tr,
                "win_rate_pct": wr * 100.0,
                "profit_factor": pf,
                "max_dd_pct": y_max_dd * 100.0,
            }
        )
    return pd.DataFrame(rows)


def compute_metrics(
    trades: np.ndarray | None,
    daily_returns: pd.Series,
    bar_max_drawdown: float | None = None,
    periods_per_year: int = 252,
) -> PerformanceMetrics:
    """Compute full performance metrics from trade array and daily return series."""
    daily_returns = daily_returns.dropna().astype(np.float64)

    if daily_returns.empty:
        daily_eq = pd.Series(dtype=np.float64)
        total_return = 0.0
        cagr = 0.0
        sharpe = 0.0
        sortino = 0.0
        daily_max_dd = 0.0
        rec_days: int | None = 0
        recovered = True
        max_uw_days = 0
        max_uw_unrec = False
    else:
        daily_eq = (1.0 + daily_returns).cumprod()
        total_return = float(daily_eq.iloc[-1] - 1.0)
        n_days = len(daily_returns)
        years = max(n_days / float(periods_per_year), 1.0 / float(periods_per_year))
        if daily_eq.iloc[-1] > 0.0 and n_days >= 1:
            cagr = float(daily_eq.iloc[-1] ** (1.0 / years) - 1.0)
        else:
            cagr = -1.0

        mean_r = float(daily_returns.mean())
        std_r = float(daily_returns.std(ddof=1)) if n_days > 1 else 0.0
        sharpe = float((mean_r / std_r) * np.sqrt(periods_per_year)) if std_r > 0.0 else 0.0

        downside = np.minimum(daily_returns.to_numpy(), 0.0)
        down_dev = float(np.sqrt(np.mean(downside * downside)))
        sortino = (
            float((mean_r / down_dev) * np.sqrt(periods_per_year)) if down_dev > 0.0 else 0.0
        )

        daily_max_dd, rec_days, recovered = _compute_max_dd_and_recovery(daily_eq)
        max_uw_days, max_uw_unrec = compute_max_underwater_duration(daily_eq)

    bar_dd = float(bar_max_drawdown) if bar_max_drawdown is not None else daily_max_dd
    max_dd = max(daily_max_dd, bar_dd)
    calmar = float(cagr / max_dd) if max_dd > 0.0 else 0.0

    # Trade-level statistics
    if trades is not None and len(trades) > 0:
        rets = np.asarray(trades["net_return"], dtype=np.float64)
        maes = np.asarray(trades["mae"], dtype=np.float64)
        n_tr = int(rets.size)
        win_rate = float((rets > 0.0).mean())
        gross_win = float(rets[rets > 0.0].sum())
        gross_loss = float(abs(rets[rets < 0.0].sum()))
        if gross_loss > 0.0:
            profit_factor = float(gross_win / gross_loss)
        elif gross_win > 0.0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0

        avg_ret = float(rets.mean())
        avg_mae = float(maes.mean())
        worst_mae = float(maes.min())

        # CVaR (worst 5% of trades)
        k = max(1, int(np.ceil(0.05 * n_tr)))
        sorted_rets = np.sort(rets)
        cvar_5 = float(sorted_rets[:k].mean())

        # Closed-trade realized max drawdown (compounded from base 1.0)
        trade_eq = np.empty(n_tr + 1, dtype=np.float64)
        trade_eq[0] = 1.0
        trade_eq[1:] = np.cumprod(np.maximum(1.0 + rets, 1e-12))
        trade_peaks = np.maximum.accumulate(trade_eq)
        trade_dds = (trade_peaks - trade_eq) / np.maximum(trade_peaks, 1e-12)
        realized_max_dd = float(trade_dds.max())

        if n_tr >= 2 and float(rets.std(ddof=1)) > 0.0:
            t_res = stats.ttest_1samp(rets, 0.0)
            t_stat = float(t_res.statistic)
            p_val = float(t_res.pvalue)
        else:
            t_stat = 0.0
            p_val = 1.0
    else:
        n_tr = 0
        win_rate = 0.0
        profit_factor = 0.0
        avg_ret = 0.0
        avg_mae = 0.0
        worst_mae = 0.0
        cvar_5 = 0.0
        realized_max_dd = daily_max_dd
        t_stat = 0.0
        p_val = 1.0

    yearly_table = _build_yearly_table(trades, daily_returns)

    return PerformanceMetrics(
        total_trades=n_tr,
        win_rate=win_rate,
        profit_factor=profit_factor,
        total_return=total_return,
        cagr=cagr,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=max_dd,
        daily_max_drawdown=daily_max_dd,
        bar_max_drawdown=bar_dd,
        realized_max_drawdown=realized_max_dd,
        max_dd_recovery_days=rec_days,
        dd_recovered=recovered,
        max_underwater_days=max_uw_days,
        max_underwater_unrecovered=max_uw_unrec,
        cvar_5=cvar_5,
        avg_trade_return=avg_ret,
        avg_mae=avg_mae,
        worst_mae=worst_mae,
        t_stat=t_stat,
        p_value=p_val,
        yearly_table=yearly_table,
    )
