"""Exact fractional Brownian motion via the Davies-Harte circulant embedding.

The Davies-Harte (1987) method samples fractional Gaussian noise (fGN) exactly by
embedding the ``n x n`` Toeplitz autocovariance matrix of the increments into a
``2n``-circulant matrix, whose eigenvalues are recovered by a single real FFT.
A draw of complex Gaussians scaled by the square-root eigenvalues, run back through
the FFT, yields ``n`` exact fGN increments in ``O(n log n)`` time.  Cumulatively
summing the increments produces the fBM path.

Reference: Davies & Harte (1987), "Tests for Hurst effect", Biometrika 74(1).
"""

from __future__ import annotations

import numpy as np


def fgn_autocovariance(n: int, H: float) -> np.ndarray:
    """Autocovariance sequence ``gamma(k), k = 0..n-1`` of unit fractional Gaussian noise.

    For fGN with Hurst ``H`` and unit-time increments,
    ``gamma(k) = 0.5 * (|k-1|^{2H} - 2 |k|^{2H} + |k+1|^{2H})``.
    """
    k = np.arange(n)
    return 0.5 * (
        np.abs(k - 1) ** (2 * H) - 2.0 * np.abs(k) ** (2 * H) + np.abs(k + 1) ** (2 * H)
    )


def davies_harte(
    n: int,
    H: float,
    *,
    T: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample an exact fBM path with ``n`` steps on ``[0, T]`` with Hurst ``H``.

    Returns an array of length ``n + 1`` starting at ``0`` (the fBM at the grid
    points ``0, T/n, ..., T``).  Uses circulant embedding of the fGN
    autocovariance; the embedding eigenvalues are guaranteed non-negative for
    ``0 < H < 1`` (the standard fGN covariance is of positive type).
    """
    if not 0.0 < H < 1.0:
        raise ValueError("H must lie in (0, 1)")
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = rng or np.random.default_rng()

    if n == 1:
        incr = rng.standard_normal(1)
    else:
        incr = _wood_chan_fgn(n, H, rng)

    # Rescale unit-time increments to the dt = T/n grid: var scales as dt^{2H}.
    dt = T / n
    incr = incr * dt**H
    path = np.concatenate([[0.0], np.cumsum(incr)])
    return path


def _wood_chan_fgn(n: int, H: float, rng: np.random.Generator) -> np.ndarray:
    r"""Exact unit-variance fGN of length ``n`` via the Wood-Chan / Davies-Harte FFT.

    Embeds the ``n``-point fGN autocovariance in a circulant of size ``m = 2(n-1)``
    and draws spectrally with the Hermitian symmetry ``W_{m-k} = \overline{W_k}``
    that yields a *real* output with the exact target covariance.  The
    ``1/\sqrt{m}`` normalisation and the special real treatment of the ``k = 0``
    and ``k = m/2`` modes are what make ``Var[fGN] = gamma_0 = 1`` exactly — the
    naive version (independent complex Gaussians, no symmetry) under-weights the
    cross-covariances and biases ``Var[B_H(1)]`` low for ``H \ne 1/2``.
    """
    m = 2 * (n - 1)
    gamma = fgn_autocovariance(n, H)
    # Circulant first row: gamma_0..gamma_{n-1}, gamma_{n-2}..gamma_1 (length m).
    c = np.concatenate([gamma, gamma[-2:0:-1]])
    lam = np.fft.fft(c).real
    if np.any(lam < -1e-8):
        raise ValueError("circulant embedding produced negative eigenvalues")
    lam = np.clip(lam, 0.0, None)

    W = np.empty(m, dtype=complex)
    W[0] = np.sqrt(lam[0]) * rng.standard_normal()
    half = m // 2
    W[half] = np.sqrt(lam[half]) * rng.standard_normal()
    k = np.arange(1, half)
    a = rng.standard_normal(half - 1)
    b = rng.standard_normal(half - 1)
    W[k] = np.sqrt(lam[k] / 2.0) * (a + 1j * b)
    W[m - k] = np.sqrt(lam[k] / 2.0) * (a - 1j * b)  # Hermitian symmetry => real FFT

    fgn = np.fft.fft(W).real / np.sqrt(m)
    return fgn[:n]


def fbm(
    n: int,
    H: float,
    *,
    T: float = 1.0,
    method: str = "davies-harte",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Dispatch to an exact fBM sampler (``davies-harte`` or ``cholesky``)."""
    if method == "davies-harte":
        return davies_harte(n, H, T=T, rng=rng)
    if method == "cholesky":
        from .cholesky import cholesky_fbm

        return cholesky_fbm(n, H, T=T, rng=rng)
    raise ValueError(f"unknown method {method!r}")
