"""Multi-strategy correlation matrix and volatility-targeted risk-parity portfolio."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from analytics.metrics import PerformanceMetrics, compute_metrics


@dataclass
class PortfolioResult:
    """Combined multi-strategy risk-parity portfolio output."""

    strategy_returns: pd.DataFrame
    correlation_matrix: pd.DataFrame
    weights: pd.DataFrame
    daily_returns: pd.Series
    daily_equity: pd.Series
    metrics: PerformanceMetrics
    target_vol: float
    vol_window: int


def build_risk_parity_portfolio(
    strategy_daily_returns: dict[str, pd.Series],
    target_vol: float = 0.10,
    vol_window: int = 20,
    max_leverage: float = 3.0,
    periods_per_year: int = 252,
) -> PortfolioResult:
    """Build a zero-lookahead inverse-volatility (risk-parity) portfolio.

    Weights on day ``t`` use strictly past realized volatility through day
    ``t - 1`` (``shift(1)``). Strategies with zero realized volatility receive
    weight 0 until they produce non-zero variance.
    """
    if not strategy_daily_returns:
        empty_df = pd.DataFrame()
        empty_s = pd.Series(dtype=np.float64, name="PORTFOLIO")
        return PortfolioResult(
            strategy_returns=empty_df,
            correlation_matrix=empty_df,
            weights=empty_df,
            daily_returns=empty_s,
            daily_equity=empty_s,
            metrics=compute_metrics(None, empty_s, periods_per_year=periods_per_year),
            target_vol=target_vol,
            vol_window=vol_window,
        )

    aligned = pd.DataFrame(strategy_daily_returns).sort_index().fillna(0.0)
    corr_matrix = aligned.corr().fillna(0.0)
    # Diagonal entries should remain 1.0 even for constant series if desired
    for col in corr_matrix.columns:
        corr_matrix.loc[col, col] = 1.0

    # Strictly lagged rolling volatility (with expanding fallback during warmup)
    roll_vol = aligned.rolling(window=vol_window, min_periods=min(5, vol_window)).std(ddof=1)
    exp_vol = aligned.expanding(min_periods=2).std(ddof=1)
    est_vol = roll_vol.fillna(exp_vol).shift(1)
    ann_vol = est_vol * np.sqrt(float(periods_per_year))

    # Inverse-volatility weights across active (non-zero vol) strategies
    inv_vol = pd.DataFrame(0.0, index=aligned.index, columns=aligned.columns)
    for col in aligned.columns:
        v = ann_vol[col]
        valid = v.notna() & (v > 1e-8)
        inv_vol.loc[valid, col] = 1.0 / v.loc[valid]

    inv_sum = inv_vol.sum(axis=1)
    base_weights = inv_vol.div(inv_sum.replace(0.0, np.nan), axis=0).fillna(0.0)

    # First day warmup before any lagged vol exists: equal weight
    if len(aligned) > 0:
        no_weight_mask = inv_sum <= 0.0
        # Only fill equal weight on dates where at least one future/past strategy isn't known?
        # Keep 0.0 on truly flat days; for strictly initial warmup row 0 use equal weights.
        if no_weight_mask.iloc[0]:
            base_weights.iloc[0] = 1.0 / float(len(aligned.columns))

    # Compute raw risk-parity portfolio return and scale to target_vol (lagged!)
    raw_port_ret = (base_weights * aligned).sum(axis=1)
    port_vol = (
        raw_port_ret.rolling(window=vol_window, min_periods=min(5, vol_window))
        .std(ddof=1)
        .fillna(raw_port_ret.expanding(min_periods=2).std(ddof=1))
        .shift(1)
        * np.sqrt(float(periods_per_year))
    )

    scale = pd.Series(1.0, index=aligned.index, dtype=np.float64)
    valid_pvol = port_vol.notna() & (port_vol > 1e-8)
    scale.loc[valid_pvol] = (target_vol / port_vol.loc[valid_pvol]).clip(0.0, max_leverage)

    weights = base_weights.mul(scale, axis=0)
    port_ret = (weights * aligned).sum(axis=1)
    port_ret.name = "PORTFOLIO"
    port_eq = (1.0 + port_ret).cumprod()
    port_eq.name = "PORTFOLIO"

    metrics = compute_metrics(None, port_ret, periods_per_year=periods_per_year)

    return PortfolioResult(
        strategy_returns=aligned,
        correlation_matrix=corr_matrix,
        weights=weights,
        daily_returns=port_ret,
        daily_equity=port_eq,
        metrics=metrics,
        target_vol=target_vol,
        vol_window=vol_window,
    )
