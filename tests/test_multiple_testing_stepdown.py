"""TDD unit tests for Holm-Bonferroni, N_eff, WRC, Hansen SPA & Romano-Wolf StepM."""

from __future__ import annotations

import numpy as np

from analytics.multiple_testing import (
    bonferroni_adjust,
    effective_independent_trials,
    hansens_spa_test,
    holm_bonferroni_adjust,
    romano_wolf_stepdown,
    whites_reality_check,
)


def test_holm_bonferroni_exact_and_dominates_bonferroni() -> None:
    """Verify hand-calculated Holm (1979) values, monotonicity, M=1, and <= Bonferroni."""
    p = np.array([0.04, 0.005, 0.03, 0.02])
    # Sorted: [0.005, 0.02, 0.03, 0.04]
    # Multipliers: [4, 3, 2, 1] -> [0.02, 0.06, 0.06, 0.04]
    # Cummax -> [0.02, 0.06, 0.06, 0.06]
    # Unsorted back: [0.06, 0.02, 0.06, 0.06]
    expected = np.array([0.06, 0.02, 0.06, 0.06])
    p_holm = holm_bonferroni_adjust(p)
    np.testing.assert_allclose(p_holm, expected, atol=1e-12)

    p_bonf = np.array([bonferroni_adjust(x, len(p)) for x in p])
    assert np.all(p <= p_holm + 1e-15)
    assert np.all(p_holm <= p_bonf + 1e-15)

    # M=1 boundary case
    np.testing.assert_allclose(holm_bonferroni_adjust([0.037]), [0.037], atol=1e-12)
    assert holm_bonferroni_adjust([]).size == 0

    # Strict step-down dominance over Bonferroni when smallest rejects
    p2 = np.array([0.001, 0.020, 0.500])
    h2 = holm_bonferroni_adjust(p2)
    b2 = np.array([bonferroni_adjust(x, 3) for x in p2])
    assert h2[1] == 0.040 < b2[1] == 0.060


def test_correlated_duplicates_invariance() -> None:
    """20 identical copies of 1 strategy must inflate Bonferroni 20x, NOT WRC/SPA/RW."""
    rng = np.random.default_rng(123)
    t_len = 800
    base = rng.normal(loc=0.0008, scale=0.01, size=(t_len, 1))
    dup20 = np.repeat(base, 20, axis=1)

    neff = effective_independent_trials(dup20)
    assert neff.m_total == 20 and neff.m_active == 20
    assert np.isclose(neff.n_eff_pr, 1.0, atol=1e-9)
    assert np.isclose(neff.n_eff_nyholt, 1.0, atol=1e-9)
    assert neff.n_eff_gao995 == 1

    # WRC (studentized & raw), Hansen SPA, and Romano-Wolf match M=1 identically
    wrc1 = whites_reality_check(base, block_size=10, n_boot=2000, studentized=True, seed=42)
    wrc20 = whites_reality_check(dup20, block_size=10, n_boot=2000, studentized=True, seed=42)
    assert np.isclose(wrc1.p_value, wrc20.p_value, atol=1e-12)
    assert np.isclose(wrc1.observed_stat, wrc20.observed_stat, atol=1e-12)

    spa1 = hansens_spa_test(base, block_size=10, n_boot=2000, seed=42)
    spa20 = hansens_spa_test(dup20, block_size=10, n_boot=2000, seed=42)
    assert np.isclose(spa1.p_spa_lower, spa20.p_spa_lower, atol=1e-12)
    assert np.isclose(spa1.p_spa_consistent, spa20.p_spa_consistent, atol=1e-12)
    assert np.isclose(spa1.p_spa_upper, spa20.p_spa_upper, atol=1e-12)

    rw1 = romano_wolf_stepdown(base, block_size=10, n_boot=2000, seed=42)
    rw20 = romano_wolf_stepdown(dup20, block_size=10, n_boot=2000, seed=42)
    np.testing.assert_allclose(rw20.p_values, np.full(20, rw1.p_values[0]), atol=1e-12)

    # Contrast: Bonferroni inflates 20x
    p_single = rw1.p_values[0]
    assert bonferroni_adjust(p_single, 20) > 10.0 * p_single or bonferroni_adjust(p_single, 20) == 1.0


def test_null_fwer_calibration() -> None:
    """20 independent zero-mean noise series must not trigger false rejection at alpha=0.05."""
    rng = np.random.default_rng(7)
    noise = rng.normal(loc=0.0, scale=0.01, size=(1000, 20))

    wrc = whites_reality_check(noise, block_size=20, n_boot=3000, studentized=True, seed=42)
    spa = hansens_spa_test(noise, block_size=20, n_boot=3000, seed=42)
    rw = romano_wolf_stepdown(noise, block_size=20, n_boot=3000, seed=42)

    assert wrc.p_value > 0.05
    assert spa.p_spa_lower > 0.05
    assert spa.p_spa_consistent > 0.05
    assert spa.p_spa_upper > 0.05
    assert float(np.min(rw.p_values)) > 0.05
    assert spa.p_spa_lower <= spa.p_spa_consistent <= spa.p_spa_upper


def test_hansen_spa_bounds_and_junk_robustness() -> None:
    """p_spa_lower <= p_spa_consistent <= p_spa_upper and consistent ignores 30 junk series."""
    rng = np.random.default_rng(99)
    t_len = 1000
    winner = rng.normal(loc=0.00075, scale=0.01, size=(t_len, 1))
    junk = rng.normal(loc=-0.0030, scale=0.01, size=(t_len, 30))
    mat = np.hstack([winner, junk])

    spa = hansens_spa_test(mat, block_size=10, n_boot=4000, seed=42)
    assert spa.p_spa_lower <= spa.p_spa_consistent <= spa.p_spa_upper
    assert spa.n_eliminated_consistent == 30
    assert spa.p_spa_consistent < spa.p_spa_upper
    # Adding 30 terrible strategies leaves consistent SPA essentially equal to winner-only!
    spa_solo = hansens_spa_test(winner, block_size=10, n_boot=4000, seed=42)
    assert np.isclose(spa.p_spa_consistent, spa_solo.p_spa_consistent, atol=1e-12)


def test_romano_wolf_stepdown_detects_multiple_winners_and_sparse_guard() -> None:
    """StepM catches both true winners, guards 99%-zero column, and is deterministic."""
    rng = np.random.default_rng(2025)
    t_len = 1200
    win1 = rng.normal(loc=0.0015, scale=0.01, size=(t_len, 1))
    win2 = rng.normal(loc=0.0014, scale=0.01, size=(t_len, 1))
    noise = rng.normal(loc=0.0, scale=0.01, size=(t_len, 15))
    sparse = np.zeros((t_len, 1), dtype=np.float64)
    sparse[500, 0] = -0.005  # single nonzero observation (99.9% zeros)
    mat = np.hstack([win1, win2, noise, sparse])

    rw1 = romano_wolf_stepdown(mat, block_size=10, n_boot=3000, seed=42)
    rw2 = romano_wolf_stepdown(mat, block_size=10, n_boot=3000, seed=42)

    np.testing.assert_array_equal(rw1.p_values, rw2.p_values)
    assert np.all(np.isfinite(rw1.p_values))
    assert np.all((rw1.p_values >= 0.0) & (rw1.p_values <= 1.0))
    assert rw1.p_values[0] < 0.05
    assert rw1.p_values[1] < 0.05
    assert float(np.median(rw1.p_values[2:17])) > 0.20
