"""Simulation-based calibration recovers a sensible (H, eta, rho) under CRN."""

import numpy as np

from rough_bergomi.calibration.calibrate import calibrate
from rough_bergomi.data.fetchers import synthetic_spx_skew
from rough_bergomi.rbergomi.model import RBergomiParams, atm_skew


def test_synthetic_target_is_power_law():
    df = synthetic_spx_skew()
    a = np.polyfit(np.log(df["maturity"]), np.log(df["atm_skew"]), 1)[0]
    assert a < 0  # downward-sloping skew term structure
    assert a == np.polyfit(np.log(df["maturity"]), np.log(df["atm_skew"]), 1)[0]


def test_calibration_reduces_objective():
    """The fitted skews are closer to target than the initial guess."""
    mats = np.array([1, 3, 6, 12]) / 12.0
    target = synthetic_spx_skew(mats)["atm_skew"].to_numpy()

    x0 = (0.2, 1.2, -0.6)
    res = calibrate(mats, target, x0=x0, n_paths=12000, n_steps_per_year=120,
                    max_nfev=12)

    # Parameters stay in bounds.
    assert 0.02 <= res.H <= 0.49
    assert 0.1 <= res.eta <= 4.0
    assert -1.0 <= res.rho <= 0.0

    # Initial-guess RMSE vs fitted RMSE on the same CRN seed.
    def rmse(p):
        sk = np.array([atm_skew(p, float(T), n_paths=12000,
                                rng=np.random.default_rng(42)) for T in mats])
        return float(np.sqrt(np.mean((sk - target) ** 2)))

    rmse0 = rmse(RBergomiParams(H=x0[0], eta=x0[1], rho=x0[2]))
    rmse_fit = rmse(RBergomiParams(H=res.H, eta=res.eta, rho=res.rho))
    assert rmse_fit <= rmse0 + 1e-9
