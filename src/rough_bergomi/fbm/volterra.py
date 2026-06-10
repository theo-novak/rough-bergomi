r"""The Riemann-Liouville (Volterra) process that drives rough Bergomi variance.

The rough Bergomi model is driven by the Volterra (Riemann-Liouville) Gaussian
process

    Y_t = sqrt(2H) * \int_0^t (t - s)^{H - 1/2} dW_s

which is a fractional-kernel convolution of a *single* Brownian motion ``W``.
With the ``sqrt(2H)`` normalisation it has the clean variance scaling
``E[Y_t^2] = t^{2H}`` — exactly the rough analogue of Brownian motion's linear
variance, and the source of the ``T^{H-1/2}`` ATM-skew explosion at short
maturities.

We simulate ``Y`` on a uniform grid by discrete convolution of the singular
kernel against the Brownian increments (a left-point Riemann sum). The kernel is
square-integrable for ``H > 0``, so the variance converges; the discretisation
bias near the singularity shrinks with the step size. The *same* increment array
``dW`` is returned so the spot can be built with the correct spot-vol
correlation ``rho`` against the variance driver.
"""

from __future__ import annotations

import numpy as np


def volterra_kernel(tau: np.ndarray | float, H: float) -> np.ndarray:
    r"""Riemann-Liouville kernel ``sqrt(2H) * tau^{H - 1/2}`` for lag ``tau > 0``."""
    tau = np.asarray(tau, dtype=float)
    alpha = H - 0.5
    with np.errstate(divide="ignore"):
        k = np.sqrt(2.0 * H) * np.power(tau, alpha)
    return k


def riemann_liouville_process(
    n: int,
    H: float,
    *,
    T: float = 1.0,
    n_paths: int = 1,
    rng: np.random.Generator | None = None,
    return_dW: bool = False,
):
    r"""Simulate the Volterra process ``Y`` on ``[0, T]`` with ``n`` steps.

    Returns ``Y`` of shape ``(n_paths, n + 1)`` with ``Y[:, 0] = 0`` and
    ``E[Y[:, i]^2] -> t_i^{2H}``. If ``return_dW`` is set, also returns the
    Brownian increments ``dW`` of shape ``(n_paths, n)`` used to build ``Y`` so a
    correlated spot can be driven by the same noise.
    """
    if not 0.0 < H < 1.0:
        raise ValueError("H must lie in (0, 1)")
    rng = rng or np.random.default_rng()
    dt = T / n
    xi = rng.standard_normal((n_paths, n))          # standardised increments
    dW = xi * np.sqrt(dt)                            # Brownian increments (for spot)

    # Variance-matched kernel weights: the m-th nearest cell contributes exactly
    # its share of the kernel's L2 energy,
    #   g_m^2 = 2H \int_{(m-1)dt}^{m dt} u^{2H-1} du = (m dt)^{2H} - ((m-1) dt)^{2H},
    # so Var[Y_{t_i}] = sum_{m=1}^{i} g_m^2 = (i dt)^{2H} = t_i^{2H} exactly. This
    # removes the ~20% low-variance bias of a naive Riemann sum of the singular
    # kernel while keeping the convolution structure (and the driving xi for rho).
    m = np.arange(1, n + 1)
    g = np.sqrt((m * dt) ** (2.0 * H) - ((m - 1) * dt) ** (2.0 * H))

    Y = np.zeros((n_paths, n + 1))
    for p in range(n_paths):
        conv = np.convolve(xi[p], g)[:n]            # causal convolution against xi
        Y[p, 1:] = conv
    if return_dW:
        return Y, dW
    return Y


def volterra_covariance_diag(n: int, H: float, T: float = 1.0) -> np.ndarray:
    """Theoretical variance ``t_i^{2H}`` of the Volterra process at grid points."""
    t = np.linspace(0.0, T, n + 1)
    return t ** (2.0 * H)
