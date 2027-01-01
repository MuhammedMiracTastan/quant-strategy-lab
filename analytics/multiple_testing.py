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

import numba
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


# ---------------------------------------------------------------------------
# Correlation-Aware Step-Down & Reality-Check Multiple Testing
# References:
#   - Holm (1979), Scandinavian Journal of Statistics
#   - White (2000), Econometrica (Reality Check)
#   - Hansen (2005), JBES (Superior Predictive Ability)
#   - Romano & Wolf (2005, 2016), Econometrica / Stats & Prob Letters (StepM)
# ---------------------------------------------------------------------------


def holm_bonferroni_adjust(p_values: np.ndarray | Sequence[float]) -> np.ndarray:
    """Compute Holm (1979) step-down FWER-adjusted p-values.

    Applies ``p_tilde_(k) = min(1, max_{j <= k} [(M - j + 1) * p_(j)])`` on
    ascending sorted p-values and maps back to the original input order.
    Always satisfies ``p_raw <= p_holm <= p_bonf <= 1``.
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
    mult = np.arange(m, 0, -1, dtype=np.float64)
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(mult * p_sorted))

    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


@dataclass(frozen=True)
class EffectiveTrialsResult:
    """Eigenvalue-based effective number of independent trials (N_eff)."""

    m_total: int
    m_active: int
    n_eff_pr: float
    n_eff_nyholt: float
    n_eff_gao995: int
    eigenvalues: np.ndarray


def _prepare_returns_matrix(returns_matrix: np.ndarray | pd.DataFrame) -> np.ndarray:
    arr = (
        returns_matrix.to_numpy(dtype=np.float64)
        if isinstance(returns_matrix, pd.DataFrame)
        else np.asarray(returns_matrix, dtype=np.float64)
    )
    if arr.ndim != 2:
        raise ValueError(f"returns_matrix must be 2D (T x M), got shape {arr.shape}.")
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"returns_matrix requires T >= 2 and M >= 1, got shape {arr.shape}.")
    out = np.where(np.isfinite(arr), arr, 0.0)
    return np.ascontiguousarray(out, dtype=np.float64)


def effective_independent_trials(
    daily_returns_matrix: np.ndarray | pd.DataFrame,
) -> EffectiveTrialsResult:
    """Estimate effective number of independent strategies (N_eff) from correlation eigenvalues.

    Reports:
      - ``n_eff_pr``: Participation Ratio ``(sum(lambda))^2 / sum(lambda^2)``.
      - ``n_eff_nyholt``: Nyholt (2004) ``1 + (M - 1) * (1 - Var(lambda) / M)``.
      - ``n_eff_gao995``: Gao et al. (2008) count explaining >= 99.5% of variance.
    """
    r = _prepare_returns_matrix(daily_returns_matrix)
    m_total = int(r.shape[1])
    stds = np.std(r, axis=0, ddof=1)
    active = stds > 1e-12
    m_active = int(active.sum())
    if m_active == 0:
        return EffectiveTrialsResult(
            m_total=m_total,
            m_active=0,
            n_eff_pr=0.0,
            n_eff_nyholt=0.0,
            n_eff_gao995=0,
            eigenvalues=np.empty(0, dtype=np.float64),
        )
    if m_active == 1:
        return EffectiveTrialsResult(
            m_total=m_total,
            m_active=1,
            n_eff_pr=1.0,
            n_eff_nyholt=1.0,
            n_eff_gao995=1,
            eigenvalues=np.array([1.0], dtype=np.float64),
        )

    r_act = r[:, active]
    corr = np.corrcoef(r_act, rowvar=False)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)

    eig = np.linalg.eigvalsh(corr)
    eig = np.maximum(eig, 0.0)[::-1]
    eig_sum = float(eig.sum())
    eig_sq_sum = float(np.sum(eig * eig))

    n_eff_pr = (eig_sum * eig_sum) / eig_sq_sum if eig_sq_sum > 0.0 else 0.0
    var_eig = float(np.sum((eig - 1.0) ** 2)) / float(m_active - 1)
    n_eff_nyholt = float(1.0 + float(m_active - 1) * (1.0 - var_eig / float(m_active)))
    n_eff_nyholt = max(1.0, min(float(m_active), n_eff_nyholt))

    cum_share = np.cumsum(eig) / eig_sum if eig_sum > 0.0 else np.ones(m_active)
    n_eff_gao995 = int(np.searchsorted(cum_share, 0.995, side="left") + 1)
    n_eff_gao995 = min(m_active, max(1, n_eff_gao995))

    return EffectiveTrialsResult(
        m_total=m_total,
        m_active=m_active,
        n_eff_pr=float(n_eff_pr),
        n_eff_nyholt=float(n_eff_nyholt),
        n_eff_gao995=n_eff_gao995,
        eigenvalues=eig,
    )


def _newey_west_hac_se(r: np.ndarray, lag: int) -> np.ndarray:
    """Compute column-wise Newey-West Bartlett HAC long-run std ``omega`` (1/T scaling)."""
    t_len, m = r.shape
    means = np.mean(r, axis=0)
    e = r - means[None, :]
    eff_lag = max(0, min(int(lag), t_len - 1))

    gamma0 = np.mean(e * e, axis=0)
    omega_sq = gamma0.copy()
    for l in range(1, eff_lag + 1):
        w = 1.0 - float(l) / float(eff_lag + 1)
        gamma_l = np.sum(e[l:, :] * e[:-l, :], axis=0) / float(t_len)
        omega_sq += 2.0 * w * gamma_l

    # Guard against near-zero/non-finite HAC variance on sparse series
    bad = (~np.isfinite(omega_sq)) | (omega_sq <= 1e-18)
    omega_sq = np.where(bad, gamma0, omega_sq)
    omega = np.where(np.isfinite(omega_sq) & (omega_sq > 1e-18), np.sqrt(np.maximum(omega_sq, 0.0)), 0.0)
    return omega


def _precompute_circular_block_sums(
    r: np.ndarray, block_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute circular wrap-around block sums of length ``block_size`` and ``T % block_size``."""
    t_len, m = r.shape
    b = max(1, min(int(block_size), t_len))
    r_ext = np.vstack([r, r[:b, :]])
    csum = np.zeros((t_len + b + 1, m), dtype=np.float64)
    np.cumsum(r_ext, axis=0, out=csum[1:])
    b_full = np.ascontiguousarray(csum[b : b + t_len, :] - csum[:t_len, :], dtype=np.float64)
    rem = t_len % b
    if rem > 0:
        b_rem = np.ascontiguousarray(csum[rem : rem + t_len, :] - csum[:t_len, :], dtype=np.float64)
    else:
        b_rem = np.empty((0, m), dtype=np.float64)
    return b_full, b_rem


@numba.njit
def _cbb_bootstrap_means_numba(
    b_full: np.ndarray,
    b_rem: np.ndarray,
    starts: np.ndarray,
    t_len: int,
    has_rem: bool,
) -> np.ndarray:
    """Compute joint circular block bootstrap sample means sharing block indices across all M."""
    n_boot = starts.shape[0]
    n_blocks = starts.shape[1]
    m = b_full.shape[1]
    out = np.zeros((n_boot, m), dtype=np.float64)
    inv_t = 1.0 / float(t_len)
    n_full = n_blocks - 1 if has_rem else n_blocks

    for i in range(n_boot):
        for blk in range(n_full):
            s = starts[i, blk]
            for k in range(m):
                out[i, k] += b_full[s, k]
        if has_rem:
            s_last = starts[i, n_blocks - 1]
            for k in range(m):
                out[i, k] += b_rem[s_last, k]
        for k in range(m):
            out[i, k] *= inv_t
    return out


def _run_joint_cbb_means(
    r: np.ndarray,
    block_size: int = 20,
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return ``(mean_r, boot_means, omega, eff_block_size)`` with shared block indices."""
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}.")

    t_len = int(r.shape[0])
    b = max(1, min(int(block_size), t_len))
    mean_r = np.mean(r, axis=0)
    omega = _newey_west_hac_se(r, lag=b - 1)

    b_full, b_rem = _precompute_circular_block_sums(r, b)
    has_rem = b_rem.shape[0] > 0
    n_blocks = int(math.ceil(float(t_len) / float(b)))

    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, t_len, size=(int(n_boot), n_blocks), dtype=np.int64)
    boot_means = _cbb_bootstrap_means_numba(b_full, b_rem, starts, t_len, has_rem)
    return mean_r, boot_means, omega, b


@dataclass(frozen=True)
class WRCResult:
    """White's Reality Check (2000) joint bootstrap test result."""

    p_value: float
    observed_stat: float
    best_idx: int
    bootstrap_p95: float
    bootstrap_median: float
    n_boot: int
    block_size: int
    studentized: bool
    m_total: int
    m_active: int


def whites_reality_check(
    returns_matrix: np.ndarray | pd.DataFrame,
    block_size: int = 20,
    n_boot: int = 10000,
    studentized: bool = True,
    seed: int = 42,
) -> WRCResult:
    """White's Reality Check (2000) under the Least Favorable Configuration (LFC)."""
    r = _prepare_returns_matrix(returns_matrix)
    t_len, m_total = int(r.shape[0]), int(r.shape[1])
    mean_r, boot_means, omega, b = _run_joint_cbb_means(r, block_size=block_size, n_boot=n_boot, seed=seed)
    sqrt_t = math.sqrt(float(t_len))
    active = omega > 0.0
    m_active = int(active.sum())

    if m_active == 0:
        return WRCResult(1.0, 0.0, 0, 0.0, 0.0, int(n_boot), b, bool(studentized), m_total, 0)

    if studentized:
        inv_om = np.where(active, 1.0 / np.where(active, omega, 1.0), 0.0)
        obs_vec = sqrt_t * mean_r * inv_om
        boot_mat = sqrt_t * (boot_means - mean_r[None, :]) * inv_om[None, :]
        # Exclude degenerate zero-variance columns from max
        obs_active = obs_vec[active]
        best_pos = int(np.argmax(obs_active))
        best_idx = int(np.flatnonzero(active)[best_pos])
        stat_obs = float(obs_active[best_pos])
        stat_boot = np.max(boot_mat[:, active], axis=1)
    else:
        obs_vec = sqrt_t * mean_r
        boot_mat = sqrt_t * (boot_means - mean_r[None, :])
        best_idx = int(np.argmax(obs_vec))
        stat_obs = float(obs_vec[best_idx])
        stat_boot = np.max(boot_mat, axis=1)

    p_val = float((1 + int(np.sum(stat_boot >= stat_obs))) / (int(n_boot) + 1))
    return WRCResult(
        p_value=p_val,
        observed_stat=stat_obs,
        best_idx=best_idx,
        bootstrap_p95=float(np.percentile(stat_boot, 95.0)),
        bootstrap_median=float(np.median(stat_boot)),
        n_boot=int(n_boot),
        block_size=b,
        studentized=bool(studentized),
        m_total=m_total,
        m_active=m_active,
    )


@dataclass(frozen=True)
class SPAResult:
    """Hansen's Superior Predictive Ability (2005) test result (lower/consistent/upper)."""

    p_spa_lower: float
    p_spa_consistent: float
    p_spa_upper: float
    observed_stat: float
    best_idx: int
    n_eliminated_consistent: int
    n_boot: int
    block_size: int
    m_total: int
    m_active: int


def hansens_spa_test(
    returns_matrix: np.ndarray | pd.DataFrame,
    block_size: int = 20,
    n_boot: int = 10000,
    seed: int = 42,
) -> SPAResult:
    """Hansen (2005) studentized SPA test returning ``(lower, consistent, upper)`` p-values."""
    r = _prepare_returns_matrix(returns_matrix)
    t_len, m_total = int(r.shape[0]), int(r.shape[1])
    mean_r, boot_means, omega, b = _run_joint_cbb_means(r, block_size=block_size, n_boot=n_boot, seed=seed)
    sqrt_t = math.sqrt(float(t_len))
    active = omega > 0.0
    m_active = int(active.sum())

    if m_active == 0:
        return SPAResult(1.0, 1.0, 1.0, 0.0, 0, 0, int(n_boot), b, m_total, 0)

    inv_om = np.where(active, 1.0 / np.where(active, omega, 1.0), 0.0)
    t_obs = sqrt_t * mean_r * inv_om
    t_obs_act = t_obs[active]
    best_idx = int(np.flatnonzero(active)[int(np.argmax(t_obs_act))])
    stat_obs = float(max(0.0, float(np.max(t_obs_act))))

    c_n = math.sqrt(2.0 * math.log(math.log(float(t_len)))) if t_len > 3 else 0.0
    mu_lower = np.minimum(mean_r, 0.0)
    elim_mask = active & (t_obs <= -c_n)
    mu_cons = np.where(elim_mask, mean_r, 0.0)
    mu_upper = np.zeros_like(mean_r)

    centered = boot_means[:, active] - mean_r[None, active]
    scale = sqrt_t * inv_om[None, active]

    def _p_for_mu(mu: np.ndarray) -> float:
        stat_boot = np.maximum(0.0, np.max((centered + mu[None, active]) * scale, axis=1))
        return float((1 + int(np.sum(stat_boot >= stat_obs))) / (int(n_boot) + 1))

    p_lo = _p_for_mu(mu_lower)
    p_co = _p_for_mu(mu_cons)
    p_up = _p_for_mu(mu_upper)

    return SPAResult(
        p_spa_lower=p_lo,
        p_spa_consistent=p_co,
        p_spa_upper=p_up,
        observed_stat=stat_obs,
        best_idx=best_idx,
        n_eliminated_consistent=int(elim_mask.sum()),
        n_boot=int(n_boot),
        block_size=b,
        m_total=m_total,
        m_active=m_active,
    )


@dataclass(frozen=True)
class RomanoWolfResult:
    """Romano & Wolf (2005, 2016) StepM FWER-adjusted individual p-values."""

    p_values: np.ndarray
    observed_t_stats: np.ndarray
    order_desc: np.ndarray
    n_boot: int
    block_size: int
    m_total: int
    m_active: int


def romano_wolf_stepdown(
    returns_matrix: np.ndarray | pd.DataFrame,
    block_size: int = 20,
    n_boot: int = 10000,
    seed: int = 42,
) -> RomanoWolfResult:
    """Romano & Wolf (2005/2016) StepM correlation-aware step-down multiple testing."""
    r = _prepare_returns_matrix(returns_matrix)
    t_len, m_total = int(r.shape[0]), int(r.shape[1])
    mean_r, boot_means, omega, b = _run_joint_cbb_means(r, block_size=block_size, n_boot=n_boot, seed=seed)
    sqrt_t = math.sqrt(float(t_len))
    active = omega > 0.0
    m_active = int(active.sum())

    if m_active == 0:
        return RomanoWolfResult(
            p_values=np.ones(m_total, dtype=np.float64),
            observed_t_stats=np.zeros(m_total, dtype=np.float64),
            order_desc=np.arange(m_total, dtype=np.int64),
            n_boot=int(n_boot),
            block_size=b,
            m_total=m_total,
            m_active=0,
        )

    inv_om = np.where(active, 1.0 / np.where(active, omega, 1.0), 0.0)
    t_obs = sqrt_t * mean_r * inv_om
    t_star = sqrt_t * (boot_means - mean_r[None, :]) * inv_om[None, :]

    order = np.argsort(-t_obs, kind="mergesort")
    t_sorted = t_obs[order]
    t_star_sorted = t_star[:, order]
    active_sorted = active[order]

    # Mask degenerate zero-variance columns out of the suffix max using -inf
    t_star_masked = np.where(active_sorted[None, :], t_star_sorted, -np.inf)
    suffix_max = np.maximum.accumulate(t_star_masked[:, ::-1], axis=1)[:, ::-1]
    suffix_max = np.where(np.isfinite(suffix_max), suffix_max, 0.0)

    counts = np.sum(suffix_max >= t_sorted[None, :], axis=0)
    p_step = (1.0 + counts.astype(np.float64)) / float(int(n_boot) + 1)
    p_step = np.where(active_sorted, p_step, 1.0)
    p_rw_sorted = np.clip(np.maximum.accumulate(p_step), 0.0, 1.0)

    p_values = np.empty(m_total, dtype=np.float64)
    p_values[order] = p_rw_sorted

    return RomanoWolfResult(
        p_values=p_values,
        observed_t_stats=t_obs,
        order_desc=order,
        n_boot=int(n_boot),
        block_size=b,
        m_total=m_total,
        m_active=m_active,
    )
