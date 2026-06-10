"""Shared fixtures for the rough Bergomi test suite (offline, seeded)."""

import numpy as np
import pytest

from rough_bergomi.rbergomi.model import RBergomiParams


@pytest.fixture
def seed() -> int:
    return 42


@pytest.fixture
def rng(seed):
    return np.random.default_rng(seed)


@pytest.fixture
def params() -> RBergomiParams:
    # Equity-index-like rough parameters.
    return RBergomiParams(H=0.1, eta=1.9, rho=-0.9, xi0=0.04)
