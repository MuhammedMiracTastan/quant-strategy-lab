"""TDD unit tests for PSR, DSR, Benjamini-Hochberg FDR, and Breakeven Slippage."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from analytics.multiple_testing import (
    EULER_GAMMA,
    benjamini_hochberg_fdr,
    bonferroni_adjust,
    compute_dsr,
    compute_dsr_from_stats,
    compute_expected_max_sr,
    compute_psr,
    compute_psr_from_stats,
)
from analytics.robustness import compute_breakeven_slippage
from engine.costs import InstrumentCostSpec
from engine.simulator import ACTION_MARKET_LONG, run_simulation
from strategies.base import empty_signals
from tests.conftest import make_synthetic_m1, prepare_sim_inputs


def test_psr_and_dsr_normal_distribution_exact_formula() -> None:
    """Under normality (skew=0, kurt_pearson=3), sigma_sr reduces to sqrt((1 + 0.5*sr^2)/(T-1))."""
    sr_hat = 0.08
    sr_bench = 0.02
    t_obs = 2500

    res = compute_psr_from_stats(
        sr_hat=sr_hat,
        t_obs=t_obs,
        skew=0.0,
        kurt_pearson=3.0,
        sr_benchmark=sr_bench,
    )
    expected_sigma = math.sqrt((1.0 + 0.5 * sr_hat**2) / (t_obs - 1.0))
    expected_z = (sr_hat - sr_bench) / expected_sigma
    expected_psr = float(stats.norm.cdf(expected_z))

    assert np.isclose(res.sigma_sr, expected_sigma, rtol=0.0, atol=1e-12)
    assert np.isclose(res.z_stat, expected_z, rtol=0.0, atol=1e-12)
    assert np.isclose(res.psr, expected_psr, rtol=0.0, atol=1e-12)

    # N <= 1 -> SR_0 == 0 and DSR == PSR(0)
    dsr_1 = compute_dsr_from_stats(
        sr_hat=sr_hat,
        t_obs=t_obs,
        skew=0.0,
        kurt_pearson=3.0,
        n_trials=1,
        var_sr=0.002,
    )
    psr_0 = compute_psr_from_stats(
        sr_hat=sr_hat,
        t_obs=t_obs,
        skew=0.0,
        kurt_pearson=3.0,
        sr_benchmark=0.0,
    )
    assert dsr_1.sr_0 == 0.0
    assert np.isclose(dsr_1.dsr, psr_0.psr, rtol=0.0, atol=1e-12)
    assert np.isclose(dsr_1.psr_0, psr_0.psr, rtol=0.0, atol=1e-12)

    # Array-based wrapper matches compute_psr_from_stats
    rng = np.random.default_rng(123)
    rets = rng.normal(0.0005, 0.01, size=1000)
    p_arr = compute_psr(rets, sr_benchmark=0.0)
    d_arr = compute_dsr(rets, n_trials=1, var_sr=0.001)
    assert np.isclose(d_arr.dsr, p_arr.psr, rtol=0.0, atol=1e-12)
    assert np.isclose(d_arr.psr_0, p_arr.psr, rtol=0.0, atol=1e-12)


def test_dsr_penalizes_negative_skew_and_high_kurtosis() -> None:
    """Negative skew and fat tails (high Pearson kurtosis) must inflate sigma_sr and lower DSR."""
    sr_hat = 0.08
    t_obs = 1000
    n_trials = 10
    var_sr = 0.0004

    normal_res = compute_dsr_from_stats(sr_hat, t_obs, skew=0.0, kurt_pearson=3.0, n_trials=n_trials, var_sr=var_sr)
    neg_skew = compute_dsr_from_stats(sr_hat, t_obs, skew=-1.5, kurt_pearson=3.0, n_trials=n_trials, var_sr=var_sr)
    fat_tail = compute_dsr_from_stats(sr_hat, t_obs, skew=0.0, kurt_pearson=10.0, n_trials=n_trials, var_sr=var_sr)
    both_bad = compute_dsr_from_stats(sr_hat, t_obs, skew=-1.5, kurt_pearson=10.0, n_trials=n_trials, var_sr=var_sr)

    assert normal_res.sr_hat > normal_res.sr_0
    assert neg_skew.sigma_sr > normal_res.sigma_sr
    assert fat_tail.sigma_sr > normal_res.sigma_sr
    assert both_bad.sigma_sr > neg_skew.sigma_sr
    assert both_bad.sigma_sr > fat_tail.sigma_sr

    assert neg_skew.dsr < normal_res.dsr
    assert fat_tail.dsr < normal_res.dsr
    assert both_bad.dsr < neg_skew.dsr
    assert both_bad.dsr < fat_tail.dsr


def test_dsr_monotonic_in_n_trials() -> None:
    """Increasing N must strictly raise SR_0 and strictly reduce DSR."""
    sr_hat = 0.07
    t_obs = 2500
    var_sr = 0.0005
    ns = [1, 5, 13, 42, 60]

    # Verify exact Euler-Mascheroni formula for N=13
    sr0_13 = compute_expected_max_sr(13, var_sr)
    exp_13 = math.sqrt(var_sr) * (
        (1.0 - EULER_GAMMA) * stats.norm.ppf(1.0 - 1.0 / 13.0)
        + EULER_GAMMA * stats.norm.ppf(1.0 - 1.0 / (13.0 * math.e))
    )
    assert np.isclose(sr0_13, exp_13, rtol=0.0, atol=1e-12)

    sr0s = []
    dsrs = []
    for n in ns:
        res = compute_dsr_from_stats(sr_hat, t_obs, skew=-0.2, kurt_pearson=4.5, n_trials=n, var_sr=var_sr)
        sr0s.append(res.sr_0)
        dsrs.append(res.dsr)

    assert all(sr0s[i] < sr0s[i + 1] for i in range(len(ns) - 1))
    assert all(dsrs[i] > dsrs[i + 1] for i in range(len(ns) - 1))


def test_benjamini_hochberg_fdr_exact_and_bounds() -> None:
    """Verify exact BH step-up values, monotonicity, order preservation, and p <= q <= bonf."""
    # Empty
    assert benjamini_hochberg_fdr([]).size == 0

    # Non-monotone step-up example: sorted [0.01, 0.03, 0.04], m=3
    # Raw (m/k)*p_(k) = [0.03, 0.045, 0.04] -> cumulative min from right = [0.03, 0.04, 0.04]
    p_nonmono = np.array([0.04, 0.01, 0.03])
    q_nonmono = benjamini_hochberg_fdr(p_nonmono)
    np.testing.assert_allclose(q_nonmono, np.array([0.04, 0.03, 0.04]), rtol=0.0, atol=1e-12)

    # Known monotone example (m=5)
    p_vals = np.array([0.20, 0.001, 0.50, 0.03, 0.01])
    q_vals = benjamini_hochberg_fdr(p_vals)
    # Sorted: 0.001 (k=1->0.005), 0.01 (k=2->0.025), 0.03 (k=3->0.05), 0.20 (k=4->0.25), 0.50 (k=5->0.50)
    expected = np.array([0.25, 0.005, 0.50, 0.05, 0.025])
    np.testing.assert_allclose(q_vals, expected, rtol=0.0, atol=1e-12)

    # Monotonicity and bounds: p_raw <= q_bh <= p_bonf
    order = np.argsort(p_vals)
    assert np.all(np.diff(q_vals[order]) >= -1e-15)
    p_bonf = np.array([bonferroni_adjust(float(p), len(p_vals)) for p in p_vals])
    assert np.all(q_vals >= p_vals - 1e-15)
    assert np.all(q_vals <= p_bonf + 1e-15)

    # Validation
    with pytest.raises(ValueError, match="between 0 and 1"):
        benjamini_hochberg_fdr([-0.01, 0.2])


def test_breakeven_slippage_synthetic_exact_root_and_losing_case() -> None:
    """Breakeven slippage must drive net total return to ~0.0% and report 0.0 for losing strategies."""
    # Construct 4 identical deterministic Long trades, each entering at 100.0 and exiting at 101.0 (+100 bps gross)
    df = make_synthetic_m1("2025-01-06 10:00:00", n_bars=40, base_price=100.0, freq="1h")
    for k in range(4):
        b0 = k * 8
        df.loc[b0 : b0 + 3, ["open", "high", "low", "close"]] = 100.0
        df.loc[b0 + 4 : b0 + 7, ["open", "high", "low", "close"]] = 101.0

    arrays, st = prepare_sim_inputs(df)
    sig = empty_signals(len(df))
    for k in range(4):
        b0 = k * 8
        sig.action_type[b0] = ACTION_MARKET_LONG
        sig.force_exit[b0 + 4] = 1

    # Base cost: spread=0.10 (10 bps), slippage=0.05/side (10 bps RT), comm=2 bps RT, swap=0
    # Gross = +100 bps, total base friction = 22 bps -> net ≈ +78 bps/trade -> BE extra ≈ 39 bps/side
    spec = InstrumentCostSpec("SYNTH", 0.01, 10.0, 5.0, 0.0002, 0.0, 0.0, 2)
    base_res = run_simulation(arrays, st, sig, spec, cost_multiplier=1.0)
    assert base_res.daily_equity.iloc[-1] > 1.0

    be = compute_breakeven_slippage(arrays, st, sig, spec, cost_multiplier=1.0)
    assert be.be_slip_side_bps > 0.0
    assert np.isclose(be.be_slip_rt_bps, 2.0 * be.be_slip_side_bps, rtol=0.0, atol=1e-12)
    assert abs(be.root_total_return) < 1e-5
    assert abs(be.be_slip_side_bps - be.linear_approx_side_bps) < 0.5

    # Losing strategy: swap/commission overwhelm the +100 bps gain -> BE must be 0.0 bps
    spec_loss = InstrumentCostSpec("SYNTH", 0.01, 10.0, 5.0, 0.02, 0.0, 0.0, 2)
    be_loss = compute_breakeven_slippage(arrays, st, sig, spec_loss, cost_multiplier=1.0)
    assert be_loss.be_slip_side_bps == 0.0
    assert be_loss.be_slip_rt_bps == 0.0
    assert be_loss.linear_approx_side_bps == 0.0
    assert be_loss.base_total_return < 0.0
