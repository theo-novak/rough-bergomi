"""Exact fBM via Cholesky factorisation of the covariance matrix (small-n fallback).

For small ``n`` the Cholesky route is simple and unambiguous: build the
``n x n`` covariance matrix of the fBM increments (equivalently the fGN
covariance), Cholesky-factor it, and map a standard normal draw through the
factor.  ``O(n^3)`` but exact and a useful cross-check against Davies-Harte.
"""

from __future__ import annotations

import numpy as np

from .davies_harte import fgn_autocovariance


def cholesky_fbm(
    n: int,
    H: float,
    *,
    T: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample an exact fBM path of length ``n + 1`` on ``[0, T]`` via Cholesky."""
    if not 0.0 < H < 1.0:
        raise ValueError("H must lie in (0, 1)")
    rng = rng or np.random.default_rng()

    gamma = fgn_autocovariance(n, H)
    # Toeplitz covariance of the fGN increments.
    cov = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            cov[i, j] = gamma[abs(i - j)]
    L = np.linalg.cholesky(cov + 1e-14 * np.eye(n))
    z = rng.standard_normal(n)
    incr = (L @ z) * (T / n) ** H
    return np.concatenate([[0.0], np.cumsum(incr)])
