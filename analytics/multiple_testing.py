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

import pandas as pd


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
