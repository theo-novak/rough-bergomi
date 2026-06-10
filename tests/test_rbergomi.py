"""Rough Bergomi: martingale spot, forward-variance level, skew sign and scaling."""

import numpy as np
import pytest

from rough_bergomi.rbergomi.model import (
    RBergomiParams,
    simulate_rbergomi,
    mc_smile,
    atm_skew_term_structure,
    power_law_exponent,
    heston_atm_skew,
)


def test_spot_is_martingale_and_variance_level(params, rng):
    """E[S_T] = S_0 and E[v_t] = xi0 (flat forward-variance curve)."""
    S, v, t = simulate_rbergomi(params, 1.0, 200, 30000, S0=1.0, rng=rng)
    assert S[:, -1].mean() == pytest.approx(1.0, abs=0.01)
    assert v[:, -1].mean() == pytest.approx(params.xi0, rel=0.1)


def test_negative_rho_gives_downside_skew(params, rng):
    """rho < 0 makes OTM-put implied vol exceed OTM-call implied vol."""
    ivs = mc_smile(params, 0.1, np.array([-0.05, 0.0, 0.05]),
                   n_paths=40000, rng=rng)
    assert ivs[0] > ivs[2]  # iv(K below) > iv(K above): downside skew


def test_atm_skew_scales_like_T_pow_H_minus_half(params):
    """The ATM skew term structure scales as T^{H-1/2} (the rough signature)."""
    mats = np.array([1, 2, 3, 6, 12, 24]) / 12.0
    mats, skews = atm_skew_term_structure(params, mats, n_paths=50000)
    a = power_law_exponent(mats, skews)
    assert a == pytest.approx(params.H - 0.5, abs=0.12)
    # Short-maturity skew is much steeper than long-maturity skew.
    assert skews[0] > 2.0 * skews[-1]


def test_heston_atm_skew_is_bounded_at_short_end():
    """Heston's ATM skew stays finite as T -> 0 — what rough vol fixes."""
    short = heston_atm_skew(1 / 252)
    longer = heston_atm_skew(1.0)
    assert np.isfinite(short)
    assert short < 5.0           # bounded, unlike the rBergomi blow-up
    assert short > longer        # still downward-sloping


def test_smaller_H_is_rougher_more_skew(rng):
    """Lower H produces a steeper short-dated ATM skew."""
    rough = RBergomiParams(H=0.08, eta=1.9, rho=-0.9)
    smooth = RBergomiParams(H=0.25, eta=1.9, rho=-0.9)
    _, s_rough = atm_skew_term_structure(rough, np.array([1 / 12]), n_paths=50000)
    _, s_smooth = atm_skew_term_structure(smooth, np.array([1 / 12]), n_paths=50000)
    assert s_rough[0] > s_smooth[0]
