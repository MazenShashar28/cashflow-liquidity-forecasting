"""Shared test data. A fixture, so test files never import from each other.

`from tests.x import ...` breaks wherever an installed package is also called
`tests` (seen in Google Colab), because it takes priority over this folder.
"""
import numpy as np
import pandas as pd
import pytest


def _make_daily(n=200, seed=0):
    rng = np.random.default_rng(seed)
    sales = rng.uniform(800, 1200, n)
    return pd.DataFrame({"sales": sales, "list_value": sales * 1.1, "refunds": sales * 0.02,
                         "marketing_signal": rng.uniform(2000, 5000, n)},
                        index=pd.date_range("2024-01-01", periods=n, name="Date"))


@pytest.fixture
def make_daily():
    """Factory for a random daily sales table."""
    return _make_daily
