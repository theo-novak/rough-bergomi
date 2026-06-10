"""fBM samplers and Hurst estimation: variance scaling and self-similarity."""

import numpy as np
import pytest

from rough_bergomi.fbm.davies_harte import davies_harte, fgn_autocovariance
from rough_bergomi.fbm.cholesky import cholesky_fbm
from rough_bergomi.fbm.volterra import riemann_liouville_process
from rough_bergomi.fbm.hurst import estimate_hurst


@pytest.mark.parametrize("H", [0.1, 0.3, 0.5])
def test_davies_harte_variance_scaling(H, rng):
    """Var[B_H(t)] must scale as t^{2H} — the key Davies-Harte normalisation."""
    n = 128
    paths = np.array([davies_harte(n, H, T=1.0, rng=rng) for _ in range(5000)])
    for frac, idx in [(0.25, n // 4), (0.5, n // 2), (1.0, n)]:
        var = paths[:, idx].var()
        assert var == pytest.approx(frac ** (2 * H), rel=0.07)


def test_davies_harte_autocovariance(rng):
    """Empirical fGN autocovariance matches the theoretical sequence."""
    H, n = 0.2, 64
    paths = np.array([davies_harte(n, H, T=1.0, rng=rng) for _ in range(8000)])
    incr = np.diff(paths, axis=1) / (1.0 / n) ** H  # unit-time increments
    gamma_emp = np.array([np.mean(incr[:, :-k] * incr[:, k:]) if k else incr.var()
                          for k in range(4)])
    gamma_th = fgn_autocovariance(4, H)
    assert np.allclose(gamma_emp, gamma_th, atol=0.05)


def test_cholesky_matches_davies_harte_law(rng):
    """Cholesky and Davies-Harte share the same variance law (different draws)."""
    H, n = 0.15, 64
    rng2 = np.random.default_rng(1)
    a = np.array([davies_harte(n, H, T=1.0, rng=rng) for _ in range(3000)])
    b = np.array([cholesky_fbm(n, H, T=1.0, rng=rng2) for _ in range(3000)])
    assert a[:, -1].var() == pytest.approx(b[:, -1].var(), rel=0.1)


def test_volterra_variance_is_t_pow_2H(rng):
    """The Riemann-Liouville process has Var[Y_t] = t^{2H}."""
    H = 0.1
    Y = riemann_liouville_process(400, H, T=1.0, n_paths=6000, rng=rng)
    t = np.linspace(0, 1, 401)
    for idx in (100, 200, 400):
        assert Y[:, idx].var() == pytest.approx(t[idx] ** (2 * H), rel=0.08)


def test_volterra_returns_consistent_increments(rng):
    """The returned dW are genuine Brownian increments of variance dt."""
    Y, dW = riemann_liouville_process(200, 0.2, T=1.0, n_paths=2000, rng=rng,
                                      return_dW=True)
    assert dW.shape == (2000, 200)
    assert dW.var() == pytest.approx(1.0 / 200, rel=0.1)


@pytest.mark.parametrize("H_true", [0.1, 0.3])
def test_hurst_estimator_recovers_H(H_true, rng):
    """The absolute-moment estimator recovers H from a long fBM path."""
    path = davies_harte(8000, H_true, T=1.0, rng=rng)
    assert estimate_hurst(path) == pytest.approx(H_true, abs=0.04)
