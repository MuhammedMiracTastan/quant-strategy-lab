"""Centralized multiple-testing inventory and Bonferroni adjustment helpers.

Counts every unique strategy variant evaluated across the repository
(separating structural variants from non-center parameter-scan grid cells,
with zero double-counting of grid centers):

- Cost-stress / slippage scenarios evaluate friction on *fixed* signal sets
  and are excluded from strategy-variant counts.
- Portfolio weighting/vol-target overlays in ``research/final_portfolio_study.py``
  (7 configs) combine existing sleeves and are disclosed separately in metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA: float = 0.5772156649015329


@dataclass(frozen=True)
class FamilyInventory:
    family_key: str
    strategy_name: str
    structural_variants: int
    param_grid_variants: int
    structural_detail: str
    param_grid_detail: str

    @property
    def n_family(self) -> int:
        return self.structural_variants + self.param_grid_variants


VARIANT_INVENTORY: dict[str, FamilyInventory] = {
    "DAX": FamilyInventory(
        family_key="DAX",
        strategy_name="Turnaround Tuesday (DEUIDXEUR)",
        structural_variants=5,
        param_grid_variants=8,
        structural_detail=(
            "DAX_NoSL (sma=40), DAX_SL_3pct, DAX_SL_4pct, DAX_SL_5pct, DAX_SL_2xATR14"
        ),
        param_grid_detail=(
            "run_research.py sma_days scan excluding center 40: {20,25,30,35,45,50,55,60}"
        ),
    ),
    "GOLD": FamilyInventory(
        family_key="GOLD",
        strategy_name="Channel Breakout (XAUUSD)",
        structural_variants=20,
        param_grid_variants=22,
        structural_detail=(
            "Baseline H1_close/trail_0.50% (All, Long-Only, Short-Only = 3) + "
            "gold_deep_dive Sec.2 remaining ablations (H1 be_lock/0.25%/0.15%/no_tp_0.50%; "
            "M1 be_lock/0.50%/0.25%/0.15%/no_tp_0.50%[V1] = 9) + "
            "gold_deep_dive Sec.3 hypotheses beyond H0 (H1_ATR, H2_VolRegime, H3a_24h, H3b_48h = 4) + "
            "gold_m1_validation Sec.1 beyond V1 (V2_Long, V1_Short, V3_VolFilter_All, V4_VolFilter_Long = 4)"
        ),
        param_grid_detail=(
            "run_research.py H1 lookback excl. 175: {100,125,150,200,225,250} (6) + "
            "gold_m1_validation V1 3x3 plateau excl. center (8) + "
            "gold_m1_validation V3 3x3 plateau excl. center (8)"
        ),
    ),
    "USDJPY": FamilyInventory(
        family_key="USDJPY",
        strategy_name="Daily Range Breakout OCO (USDJPY)",
        structural_variants=1,
        param_grid_variants=4,
        structural_detail="DRB_OCO_6h",
        param_grid_detail="run_research.py range_hours scan excluding center 6: {4,5,7,8}",
    ),
}

N_FAMILY_DAX: int = VARIANT_INVENTORY["DAX"].n_family        # 13
N_FAMILY_GOLD: int = VARIANT_INVENTORY["GOLD"].n_family      # 42
N_FAMILY_USDJPY: int = VARIANT_INVENTORY["USDJPY"].n_family  # 5

N_REPO_STRUCTURAL: int = sum(f.structural_variants for f in VARIANT_INVENTORY.values())  # 26
N_REPO_GRID: int = sum(f.param_grid_variants for f in VARIANT_INVENTORY.values())        # 34
N_REPO_TOTAL: int = N_REPO_STRUCTURAL + N_REPO_GRID                                      # 60
N_PORTFOLIO_OVERLAYS: int = 7

STRATEGY_KEY_TO_FAMILY: dict[str, str] = {
    "turnaround_tuesday": "DAX",
    "channel_breakout": "GOLD",
    "daily_range_breakout": "USDJPY",
}


def get_family_n(family_or_strategy_key: str) -> int:
    """Return within-family variant count ``N_family`` for a family or strategy key."""
    key = family_or_strategy_key.upper()
    if key in VARIANT_INVENTORY:
        return VARIANT_INVENTORY[key].n_family
    fam = STRATEGY_KEY_TO_FAMILY.get(family_or_strategy_key)
    if fam is not None:
        return VARIANT_INVENTORY[fam].n_family
    raise KeyError(f"Unknown family/strategy key: {family_or_strategy_key!r}")


def bonferroni_adjust(p_raw: float, n_tests: int) -> float:
    """Return Bonferroni-adjusted two-sided p-value capped to ``[0, 1]``."""
    if n_tests < 1:
        raise ValueError(f"n_tests must be >= 1, got {n_tests}.")
    return float(min(1.0, max(0.0, float(p_raw)) * int(n_tests)))


def classify_bonferroni_verdict(
    p_raw: float,
    p_bonf_family: float,
    p_bonf_repo: float,
    alpha: float = 0.05,
) -> str:
    """Honest statistical classification after multiple-testing adjustment."""
    if p_bonf_repo <= alpha:
        return "SURVIVES FAMILY & REPO BONFERRONI"
    if p_bonf_family <= alpha:
        return "SURVIVES FAMILY BONFERRONI (FAILS REPO)"
    if p_raw <= alpha:
        return "BORDERLINE / FAILS BONFERRONI"
    return "NOT SIGNIFICANT (p_raw > 0.05)"


def build_variant_inventory_df() -> pd.DataFrame:
    """Return auditable DataFrame detailing structural vs. grid counts across the repo."""
    rows = []
    for fam in ("DAX", "GOLD", "USDJPY"):
        inv = VARIANT_INVENTORY[fam]
        rows.append(
            {
                "Family": inv.family_key,
                "Strategy": inv.strategy_name,
                "Structural": inv.structural_variants,
                "Param_Grid": inv.param_grid_variants,
                "N_Total": inv.n_family,
                "Structural_Breakdown": inv.structural_detail,
                "Grid_Breakdown": inv.param_grid_detail,
            }
        )
    rows.append(
        {
            "Family": "ALL_REPO",
            "Strategy": "Total Unique Strategy Variants",
            "Structural": N_REPO_STRUCTURAL,
            "Param_Grid": N_REPO_GRID,
            "N_Total": N_REPO_TOTAL,
            "Structural_Breakdown": "Sum across DAX + GOLD + USDJPY (excludes cost-stress runs on fixed signals)",
            "Grid_Breakdown": f"Non-center grid cells only (no double counting); +{N_PORTFOLIO_OVERLAYS} portfolio overlays noted separately",
        }
    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Probabilistic Sharpe Ratio (PSR), Deflated Sharpe Ratio (DSR) & BH-FDR
# Reference: Bailey & López de Prado (2014), JPM / SSRN 2460551
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PSRResult:
    """Probabilistic Sharpe Ratio evaluated on non-annualized per-observation scale."""

    sr_hat: float
    sr_benchmark: float
    sigma_sr: float
    z_stat: float
    psr: float
    skew: float
    kurt_pearson: float
    t_obs: int


@dataclass(frozen=True)
class DSRResult:
    """Deflated Sharpe Ratio evaluated on non-annualized per-observation scale."""

    sr_hat: float
    sr_0: float
    sigma_sr: float
    z_stat: float
    psr_0: float
    dsr: float
    skew: float
    kurt_pearson: float
    t_obs: int
    n_trials: int
    var_sr: float


def compute_return_moments(returns: np.ndarray | Sequence[float]) -> tuple[float, float, float, int]:
    """Return ``(sr_hat, skew, kurt_pearson, T)`` on non-annualized per-observation scale.

    ``kurt_pearson`` is raw (non-excess) kurtosis where Normal = ``3.0``
    (``scipy.stats.kurtosis(..., fisher=False)``).
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_obs = int(r.size)
    if t_obs < 2:
        return 0.0, 0.0, 3.0, t_obs

    std_r = float(np.std(r, ddof=1))
    if std_r <= 0.0:
        return 0.0, 0.0, 3.0, t_obs

    sr_hat = float(np.mean(r) / std_r)
    skew = float(stats.skew(r, bias=True))
    kurt_pearson = float(stats.kurtosis(r, fisher=False, bias=True))
    if not math.isfinite(skew):
        skew = 0.0
    if not math.isfinite(kurt_pearson):
        kurt_pearson = 3.0
    return sr_hat, skew, kurt_pearson, t_obs


def compute_psr_from_stats(
    sr_hat: float,
    t_obs: int,
    skew: float = 0.0,
    kurt_pearson: float = 3.0,
    sr_benchmark: float = 0.0,
) -> PSRResult:
    """Compute Bailey & López de Prado (2014) PSR from per-observation moments.

    Uses raw Pearson kurtosis (Normal = ``3.0``):
        sigma_sr = sqrt((1 - skew * sr_hat + ((kurt_pearson - 1) / 4) * sr_hat^2) / (T - 1))
    """
    if t_obs <= 1:
        return PSRResult(
            sr_hat=float(sr_hat),
            sr_benchmark=float(sr_benchmark),
            sigma_sr=float("inf"),
            z_stat=0.0,
            psr=0.5,
            skew=float(skew),
            kurt_pearson=float(kurt_pearson),
            t_obs=int(t_obs),
        )

    sr = float(sr_hat)
    sk = float(skew)
    kp = float(kurt_pearson)
    sb = float(sr_benchmark)

    denom_var = max(1.0 - sk * sr + ((kp - 1.0) / 4.0) * (sr * sr), 1e-12)
    sigma_sr = math.sqrt(denom_var / (float(t_obs) - 1.0))
    z_stat = (sr - sb) / sigma_sr
    psr = float(stats.norm.cdf(z_stat))

    return PSRResult(
        sr_hat=sr,
        sr_benchmark=sb,
        sigma_sr=sigma_sr,
        z_stat=z_stat,
        psr=psr,
        skew=sk,
        kurt_pearson=kp,
        t_obs=int(t_obs),
    )


def compute_psr(
    returns: np.ndarray | Sequence[float],
    sr_benchmark: float = 0.0,
) -> PSRResult:
    """Compute PSR directly from a per-observation return array."""
    sr_hat, skew, kurt_pearson, t_obs = compute_return_moments(returns)
    return compute_psr_from_stats(
        sr_hat=sr_hat,
        t_obs=t_obs,
        skew=skew,
        kurt_pearson=kurt_pearson,
        sr_benchmark=sr_benchmark,
    )


def compute_expected_max_sr(n_trials: int, var_sr: float) -> float:
    """Expected maximum non-annualized Sharpe ratio across ``n_trials`` null trials.

    Returns ``0.0`` when ``n_trials <= 1`` or ``var_sr <= 0.0``.
    """
    n = int(n_trials)
    v = float(var_sr)
    if n <= 1 or v <= 0.0:
        return 0.0
    z1 = float(stats.norm.ppf(1.0 - 1.0 / float(n)))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (float(n) * math.e)))
    return float(math.sqrt(v) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def compute_dsr_from_stats(
    sr_hat: float,
    t_obs: int,
    skew: float,
    kurt_pearson: float,
    n_trials: int,
    var_sr: float,
) -> DSRResult:
    """Compute Deflated Sharpe Ratio from per-observation moments and trial variance."""
    sr_0 = compute_expected_max_sr(n_trials=n_trials, var_sr=var_sr)
    psr_0_res = compute_psr_from_stats(
        sr_hat=sr_hat,
        t_obs=t_obs,
        skew=skew,
        kurt_pearson=kurt_pearson,
        sr_benchmark=0.0,
    )
    dsr_res = compute_psr_from_stats(
        sr_hat=sr_hat,
        t_obs=t_obs,
        skew=skew,
        kurt_pearson=kurt_pearson,
        sr_benchmark=sr_0,
    )
    return DSRResult(
        sr_hat=dsr_res.sr_hat,
        sr_0=sr_0,
        sigma_sr=dsr_res.sigma_sr,
        z_stat=dsr_res.z_stat,
        psr_0=psr_0_res.psr,
        dsr=dsr_res.psr,
        skew=dsr_res.skew,
        kurt_pearson=dsr_res.kurt_pearson,
        t_obs=dsr_res.t_obs,
        n_trials=int(n_trials),
        var_sr=float(var_sr),
    )


def compute_dsr(
    returns: np.ndarray | Sequence[float],
    n_trials: int,
    var_sr: float,
) -> DSRResult:
    """Compute Deflated Sharpe Ratio directly from a per-observation return array."""
    sr_hat, skew, kurt_pearson, t_obs = compute_return_moments(returns)
    return compute_dsr_from_stats(
        sr_hat=sr_hat,
        t_obs=t_obs,
        skew=skew,
        kurt_pearson=kurt_pearson,
        n_trials=n_trials,
        var_sr=var_sr,
    )


def benjamini_hochberg_fdr(p_values: np.ndarray | Sequence[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg step-up adjusted FDR q-values.

    Applies ``q_(i) = min_{k >= i} min(1, (m / k) * p_(k))`` on the sorted
    p-values and maps adjusted q-values back to the original input order.
    """
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"p_values must be 1D, got shape {p.shape}.")
    m = int(p.size)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("All p_values must be finite numbers between 0 and 1.")

    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    scaled = (float(m) / ranks) * p_sorted
    # Cumulative minimum from right to left ensures monotonicity
    q_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)

    q = np.empty(m, dtype=np.float64)
    q[order] = q_sorted
    return q
