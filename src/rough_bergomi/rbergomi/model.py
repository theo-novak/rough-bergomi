r"""The rough Bergomi (rBergomi) model and its ATM skew term structure.

Bayer, Friz & Gatheral (2016). Under the pricing measure the spot is driven by a
variance process that is a deterministic transform of the rough Volterra process
:math:`Y` (see :mod:`rough_bergomi.fbm.volterra`):

    v_t = xi0 * exp( eta * Y_t - 0.5 * eta^2 * t^{2H} )

    dS_t / S_t = sqrt(v_t) dZ_t,   Z = rho W + sqrt(1 - rho^2) W^perp

where ``W`` is the *same* Brownian motion that builds ``Y`` (so ``rho`` is the
spot-vol correlation) and ``W^perp`` is independent. The Doss-Sussmann / lognormal
martingale correction ``-0.5 eta^2 t^{2H}`` makes ``E[v_t] = xi0`` (a flat forward
variance curve).

Three parameters govern the smile:

* ``H``   — Hurst exponent (roughness); ``H -> 0`` gives the steep short-dated
  skew of equity indices, ``H = 0.5`` recovers a Brownian (Bergomi) model.
* ``eta`` — vol-of-vol; scales the overall smile amplitude.
* ``rho`` — spot-vol correlation; ``rho < 0`` tilts the smile into a downside skew.

The model has no closed-form option prices, so we price by Monte Carlo and read
the **ATM skew** — the slope of Black-Scholes implied volatility in log-moneyness
at the money — whose short-maturity asymptotics scale as ``T^{H - 1/2}``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from ..fbm.volterra import riemann_liouville_process


@dataclass
class RBergomiParams:
    """Rough Bergomi parameters with a flat forward-variance curve ``xi0``."""

    H: float = 0.1
    eta: float = 1.9
    rho: float = -0.9
    xi0: float = 0.04  # forward variance (vol^2); sqrt(xi0) ~ 0.20

    def __post_init__(self) -> None:
        if not 0.0 < self.H < 0.5 + 1e-9:
            raise ValueError("H must lie in (0, 0.5]")
        if not -1.0 <= self.rho <= 1.0:
            raise ValueError("rho must lie in [-1, 1]")
        if self.eta < 0 or self.xi0 <= 0:
            raise ValueError("eta >= 0 and xi0 > 0 required")


def simulate_rbergomi(
    params: RBergomiParams,
    T: float,
    n_steps: int,
    n_paths: int,
    *,
    S0: float = 1.0,
    rng: np.random.Generator | None = None,
    antithetic: bool = True,
):
    r"""Simulate spot and variance paths under rough Bergomi.

    Returns ``(S, v, t)`` with ``S, v`` of shape ``(n_paths, n_steps + 1)`` and
    ``t`` the time grid. With ``antithetic`` the driving normals are mirrored,
    halving the number of independent draws for variance reduction.
    """
    rng = rng or np.random.default_rng()
    dt = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)

    if antithetic:
        half = (n_paths + 1) // 2
        Y_h, dW_h = riemann_liouville_process(
            n_steps, params.H, T=T, n_paths=half, rng=rng, return_dW=True
        )
        dB_h = rng.standard_normal((half, n_steps)) * np.sqrt(dt)
        Y = np.vstack([Y_h, -Y_h])[:n_paths]
        dW = np.vstack([dW_h, -dW_h])[:n_paths]
        dB = np.vstack([dB_h, -dB_h])[:n_paths]
    else:
        Y, dW = riemann_liouville_process(
            n_steps, params.H, T=T, n_paths=n_paths, rng=rng, return_dW=True
        )
        dB = rng.standard_normal((n_paths, n_steps)) * np.sqrt(dt)

    # Variance: martingale-corrected lognormal of the Volterra process.
    var_Y = t ** (2.0 * params.H)  # E[Y_t^2]
    v = params.xi0 * np.exp(params.eta * Y - 0.5 * params.eta ** 2 * var_Y)

    # Spot Brownian dZ = rho dW + sqrt(1-rho^2) dB, using v at the left point.
    rho = params.rho
    dZ = rho * dW + np.sqrt(max(1.0 - rho ** 2, 0.0)) * dB
    v_left = v[:, :-1]
    log_incr = -0.5 * v_left * dt + np.sqrt(np.maximum(v_left, 0.0)) * dZ
    log_S = np.concatenate(
        [np.zeros((n_paths, 1)), np.cumsum(log_incr, axis=1)], axis=1
    )
    S = S0 * np.exp(log_S)
    return S, v, t


# -- Black-Scholes implied vol ----------------------------------------------
def bs_call_price(F: float, K: float, T: float, vol: float) -> float:
    """Undiscounted Black (forward) call price."""
    if vol <= 0 or T <= 0:
        return max(F - K, 0.0)
    d1 = (np.log(F / K) + 0.5 * vol ** 2 * T) / (vol * np.sqrt(T))
    d2 = d1 - vol * np.sqrt(T)
    return F * norm.cdf(d1) - K * norm.cdf(d2)


def implied_vol(price: float, F: float, K: float, T: float) -> float:
    """Black implied volatility by Brent inversion; NaN below intrinsic."""
    intrinsic = max(F - K, 0.0)
    if price <= intrinsic + 1e-12 or price >= F:
        return np.nan
    try:
        return float(brentq(lambda s: bs_call_price(F, K, T, s) - price, 1e-6, 5.0, xtol=1e-10))
    except ValueError:
        return np.nan


def mc_smile(
    params: RBergomiParams,
    T: float,
    log_moneyness: np.ndarray,
    *,
    n_steps: int = 120,
    n_paths: int = 40000,
    rng: np.random.Generator | None = None,
):
    r"""Monte-Carlo implied-vol smile at maturity ``T`` over ``log(K/S0)`` grid.

    Returns implied vols aligned with ``log_moneyness`` (forward ``F = S0`` since
    we simulate the discounted/forward spot with zero rate). Uses control by
    pricing calls for ``K >= F`` and puts (via parity) for ``K < F`` to stay in
    the well-conditioned region of the BS inversion.
    """
    S, _, _ = simulate_rbergomi(params, T, n_steps, n_paths, S0=1.0, rng=rng)
    ST = S[:, -1]
    F = 1.0
    K = np.exp(np.asarray(log_moneyness, dtype=float))
    ivs = np.full(K.shape, np.nan)
    for i, k in enumerate(K):
        if k >= F:
            price = float(np.mean(np.maximum(ST - k, 0.0)))
            ivs[i] = implied_vol(price, F, k, T)
        else:
            put = float(np.mean(np.maximum(k - ST, 0.0)))
            call = put + F - k  # put-call parity (zero rate)
            ivs[i] = implied_vol(call, F, k, T)
    return ivs


def atm_skew(
    params: RBergomiParams,
    T: float,
    *,
    h: float = 0.01,
    n_steps: int = 120,
    n_paths: int = 60000,
    rng: np.random.Generator | None = None,
) -> float:
    r"""ATM skew ``|d sigma_BS / d k|`` at ``k = 0`` via a centred difference."""
    ks = np.array([-h, 0.0, h])
    ivs = mc_smile(params, T, ks, n_steps=n_steps, n_paths=n_paths, rng=rng)
    return float(abs((ivs[2] - ivs[0]) / (2.0 * h)))


def atm_skew_term_structure(
    params: RBergomiParams,
    maturities: np.ndarray,
    *,
    n_steps_per_year: int = 200,
    n_paths: int = 60000,
    seed: int = 42,
):
    r"""ATM skew at each maturity. Short-end skew scales like ``T^{H-1/2}``.

    Returns ``(maturities, skews)``. A common seed across maturities keeps the
    curve smooth (common random numbers).
    """
    maturities = np.asarray(maturities, dtype=float)
    skews = np.empty_like(maturities)
    for i, T in enumerate(maturities):
        rng = np.random.default_rng(seed)  # CRN across maturities
        n_steps = max(20, int(n_steps_per_year * T))
        skews[i] = atm_skew(params, float(T), n_steps=n_steps, n_paths=n_paths, rng=rng)
    return maturities, skews


def power_law_exponent(maturities: np.ndarray, skews: np.ndarray) -> float:
    """Fit ``skew ~ T^a`` by log-log regression; ``a`` should be near ``H - 1/2``."""
    m = np.asarray(maturities, float)
    s = np.asarray(skews, float)
    good = (m > 0) & (s > 0) & np.isfinite(s)
    return float(np.polyfit(np.log(m[good]), np.log(s[good]), 1)[0])


def heston_atm_skew(T: float, rho: float = -0.7, vol_of_vol: float = 0.5,
                    kappa: float = 1.5, v0: float = 0.04) -> float:
    r"""Approximate Heston ATM skew term structure for comparison.

    Heston's short-maturity ATM skew tends to a finite constant as ``T -> 0``
    (it does *not* blow up), and decays like ``1/T`` at the long end — the
    qualitative failure rough volatility was built to fix. We use the standard
    small-/large-T interpolation ``skew(T) ~ a * (1 - e^{-kappa T}) / (kappa T)``.
    """
    a = abs(rho) * vol_of_vol / (4.0 * np.sqrt(v0))
    kt = kappa * T
    return float(a * (1.0 - np.exp(-kt)) / max(kt, 1e-8))
