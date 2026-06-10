r"""Hurst-exponent estimation from a sample path.

The defining self-similarity of fractional Brownian motion is that the ``q``-th
absolute moment of its increments over lag ``\Delta`` scales as

    E[ |X_{t+\Delta} - X_t|^q ] = c_q * \Delta^{qH}.

Estimating ``H`` therefore reduces to a log-log regression of the empirical
``q``-th absolute moment of lagged increments against the lag. Realised
volatility of equity indices, measured this way, comes out with ``H \approx 0.1``
— far rougher than the ``H = 0.5`` of Brownian motion — which is the empirical
fact that motivates rough volatility models (Gatheral, Jaisson & Rosenbaum 2018).
"""

from __future__ import annotations

import numpy as np


def estimate_hurst(
    path: np.ndarray,
    *,
    q: float = 2.0,
    max_lag: int = 32,
) -> float:
    r"""Estimate the Hurst exponent of ``path`` via the ``q``-th absolute moment.

    Regresses ``log m(\Delta)`` on ``log \Delta`` where
    ``m(\Delta) = mean |path[i+\Delta] - path[i]|^q`` and returns ``slope / q``.
    """
    path = np.asarray(path, dtype=float).ravel()
    n = path.size
    max_lag = int(min(max_lag, n - 1))
    if max_lag < 2:
        raise ValueError("path too short for Hurst estimation")

    lags = np.arange(1, max_lag + 1)
    moments = np.array([
        np.mean(np.abs(path[lag:] - path[:-lag]) ** q) for lag in lags
    ])
    good = moments > 0
    log_lag = np.log(lags[good])
    log_m = np.log(moments[good])
    slope = np.polyfit(log_lag, log_m, 1)[0]
    return float(slope / q)
