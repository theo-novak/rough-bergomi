r"""Simulation-based calibration of ``(H, eta, rho)`` to an ATM skew term structure.

The rough Bergomi model has no closed-form option prices, so the calibration
objective — the distance between the model and target ATM-skew term structures —
is only available through Monte-Carlo simulation. This forces two design choices
that distinguish rough-vol calibration from (say) Heston:

* **Common random numbers (CRN).** We fix the RNG seed so the *same* Brownian
  paths are reused at every parameter evaluation. Without CRN the objective is a
  noisy surface the optimiser cannot descend; with CRN it is smooth in
  ``(H, eta, rho)`` and finite-difference gradients are meaningful.
* **Derivative-free / finite-difference optimisation.** No analytic gradient
  exists, so we minimise with SciPy's bounded least squares using
  finite-difference Jacobians evaluated under CRN.

The forward variance level ``xi0`` is pinned separately from the ATM vol level
(here held fixed) so the three smile-shape parameters are identified by the skew
term structure alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ..rbergomi.model import RBergomiParams, atm_skew


@dataclass
class CalibrationResult:
    H: float
    eta: float
    rho: float
    rmse: float
    n_eval: int
    success: bool


def _model_skews(
    x: np.ndarray,
    maturities: np.ndarray,
    xi0: float,
    n_paths: int,
    n_steps_per_year: int,
    seed: int,
) -> np.ndarray:
    H, eta, rho = float(x[0]), float(x[1]), float(x[2])
    params = RBergomiParams(H=H, eta=eta, rho=rho, xi0=xi0)
    out = np.empty(len(maturities))
    for i, T in enumerate(maturities):
        rng = np.random.default_rng(seed)  # CRN: identical paths every eval
        n_steps = max(20, int(n_steps_per_year * T))
        out[i] = atm_skew(params, float(T), n_steps=n_steps, n_paths=n_paths, rng=rng)
    return out


def calibrate(
    maturities: np.ndarray,
    target_skews: np.ndarray,
    *,
    xi0: float = 0.04,
    x0: tuple[float, float, float] = (0.15, 1.5, -0.7),
    n_paths: int = 30000,
    n_steps_per_year: int = 150,
    seed: int = 42,
    max_nfev: int = 60,
) -> CalibrationResult:
    """Calibrate ``(H, eta, rho)`` to ``target_skews`` by CRN least squares."""
    maturities = np.asarray(maturities, dtype=float)
    target = np.asarray(target_skews, dtype=float)
    lower = np.array([0.02, 0.1, -0.999])
    upper = np.array([0.49, 4.0, 0.0])

    n_eval = {"n": 0}

    def residuals(x: np.ndarray) -> np.ndarray:
        n_eval["n"] += 1
        model = _model_skews(x, maturities, xi0, n_paths, n_steps_per_year, seed)
        return model - target

    res = least_squares(
        residuals, np.array(x0), bounds=(lower, upper),
        diff_step=np.array([0.02, 0.05, 0.05]), max_nfev=max_nfev,
    )
    rmse = float(np.sqrt(np.mean(res.fun ** 2)))
    return CalibrationResult(
        H=float(res.x[0]), eta=float(res.x[1]), rho=float(res.x[2]),
        rmse=rmse, n_eval=n_eval["n"], success=bool(res.success),
    )
