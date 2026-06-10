"""Fractional Brownian motion sampling and Hurst-exponent estimation.

Exact samplers for fractional Brownian motion (fBM) given a Hurst exponent ``H``:

* :func:`davies_harte` — exact, ``O(n log n)`` circulant-embedding sampler.
* :func:`cholesky_fbm` — exact ``O(n^3)`` fallback for small ``n``.
* :func:`fbm` — convenience dispatcher.

Plus the Riemann-Liouville / Volterra kernel that drives the rough Bergomi
variance (:func:`riemann_liouville_process`) and a Hurst estimator based on the
scaling of absolute moments (:func:`estimate_hurst`).
"""

from .davies_harte import davies_harte, fbm, fgn_autocovariance
from .cholesky import cholesky_fbm
from .volterra import riemann_liouville_process, volterra_kernel
from .hurst import estimate_hurst

__all__ = [
    "davies_harte",
    "fbm",
    "fgn_autocovariance",
    "cholesky_fbm",
    "riemann_liouville_process",
    "volterra_kernel",
    "estimate_hurst",
]
