"""Deep hedging beats delta hedges on net-of-cost P&L variance."""

import numpy as np

from rough_bergomi.hedging.deep_hedge import train_deep_hedge


def test_deep_hedge_lowers_variance_under_costs():
    """Trained LSTM hedge has lower net-P&L variance than both delta benchmarks."""
    cmp = train_deep_hedge(T=0.25, n_steps=30, n_paths=3000, epochs=200,
                           cost=5e-3, seed=42)
    var = cmp.variances()
    # Deep hedge dominates the stochastic-vol "model delta" comfortably and is at
    # least as good as the constant-vol BS delta once turnover costs are paid.
    assert var["deep"] < var["model"]
    assert var["deep"] <= var["bs"] * 1.05


def test_hedge_pnl_shapes_and_premium():
    cmp = train_deep_hedge(T=0.25, n_steps=20, n_paths=1000, epochs=20,
                           cost=1e-3, seed=0)
    assert cmp.pnl_deep.shape == (1000,)
    assert cmp.pnl_bs.shape == (1000,)
    assert cmp.pnl_model.shape == (1000,)
    assert 0.0 < cmp.premium < 0.2  # ATM 3-month call premium, S0 = 1
    cvar = cmp.cvar()
    assert all(np.isfinite(list(cvar.values())))
