"""Truncated path signatures: known identities and shapes."""

import numpy as np

from rough_bergomi.signature.signature import (
    path_signature,
    signature_features,
    signature_feature_dim,
)


def test_level1_is_total_increment():
    """Signature level 1 equals the path's total increment."""
    path = np.array([[0.0, 0.0], [1.0, 2.0], [0.5, 3.0]])
    sig = path_signature(path, depth=2)
    assert np.allclose(sig[0], path[-1] - path[0])


def test_shuffle_identity_level2_diagonal():
    """For a 1-D path, level-2 signature = (increment)^2 / 2 (shuffle product)."""
    path = np.linspace(0, 1, 50)[:, None] ** 1.0
    sig = path_signature(path, depth=2)
    inc = path[-1, 0] - path[0, 0]
    assert np.allclose(sig[1].ravel()[0], 0.5 * inc ** 2, atol=1e-6)


def test_signature_antisymmetry_area():
    """The antisymmetric part of level 2 is the signed area (Levy area)."""
    # A closed-ish triangle path encloses a nonzero area.
    path = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    sig = path_signature(path, depth=2)
    s = sig[1]
    area = 0.5 * (s[0, 1] - s[1, 0])
    assert abs(area) > 0.1


def test_feature_dim_and_flatten():
    d, depth = 2, 3
    path = np.random.default_rng(0).standard_normal((40, d))
    feats = signature_features(path, depth)
    assert feats.shape[0] == signature_feature_dim(d, depth)
    assert signature_feature_dim(d, depth) == d + d ** 2 + d ** 3
