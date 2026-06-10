r"""Truncated path signatures in pure NumPy (no ``signatory`` dependency).

The signature of a path ``X: [0, T] -> R^d`` is the sequence of iterated
integrals

    S(X) = ( 1, {\int dX^i}, {\int\int dX^i dX^j}, ... )

an element of the tensor algebra that characterises the path up to
tree-like equivalence. For rough paths the signature is the natural feature map:
the **universal approximation** property says any continuous functional of the
path is approximated arbitrarily well by a *linear* function of a high-enough
truncation of the signature (Levin, Lyons & Ni 2013) — which is exactly why a
signature front-end lets a simple linear/shallow hedging head capture the
nonlinear dependence of the optimal hedge on the rough vol path.

We compute the depth-``m`` truncated signature by Chen's identity: each linear
segment's signature is the tensor exponential of its increment, and consecutive
segments combine by the tensor (Chen) product. Everything is dense NumPy, which
is fine for the small ``d`` (2-3) and depth (2-3) used here.
"""

from __future__ import annotations

import numpy as np


def _tensor_exp_increment(delta: np.ndarray, depth: int) -> list[np.ndarray]:
    """Signature of a single straight segment with increment ``delta`` (R^d).

    Returns levels ``[delta, delta^{⊗2}/2!, ..., delta^{⊗m}/m!]``.
    """
    levels = []
    term = np.ones(())  # scalar 1 (level 0, implicit)
    cur = term
    for k in range(1, depth + 1):
        cur = np.tensordot(cur, delta, axes=0) / k  # builds delta^{⊗k}/k! iteratively
        levels.append(cur)
    return levels


def _chen_product(a: list[np.ndarray], b: list[np.ndarray], depth: int) -> list[np.ndarray]:
    """Tensor (Chen) product of two truncated signatures ``a`` and ``b``."""
    out = []
    for n in range(1, depth + 1):
        acc = a[n - 1] + b[n - 1]  # k=0 (a side) and k=n (b side) full-level terms
        for k in range(1, n):
            acc = acc + np.tensordot(a[k - 1], b[n - k - 1], axes=0)
        out.append(acc)
    return out


def path_signature(path: np.ndarray, depth: int = 3) -> list[np.ndarray]:
    """Depth-``m`` truncated signature of a ``(n_steps, d)`` path.

    Returns a list ``[level1, level2, ..., level_m]`` where ``level_k`` has shape
    ``(d,) * k``. Level 1 equals the total increment ``path[-1] - path[0]``.
    """
    path = np.asarray(path, dtype=float)
    if path.ndim == 1:
        path = path[:, None]
    diffs = np.diff(path, axis=0)
    if diffs.shape[0] == 0:
        d = path.shape[1]
        return [np.zeros((d,) * k) for k in range(1, depth + 1)]

    sig = _tensor_exp_increment(diffs[0], depth)
    for i in range(1, diffs.shape[0]):
        seg = _tensor_exp_increment(diffs[i], depth)
        sig = _chen_product(sig, seg, depth)
    return sig


def signature_features(path: np.ndarray, depth: int = 3) -> np.ndarray:
    """Flatten the truncated signature into a 1-D feature vector (levels 1..m)."""
    sig = path_signature(path, depth)
    return np.concatenate([lvl.ravel() for lvl in sig])


def signature_feature_dim(d: int, depth: int) -> int:
    """Length of the flattened depth-``m`` signature of a ``d``-dim path: sum d^k."""
    return int(sum(d ** k for k in range(1, depth + 1)))
