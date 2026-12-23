"""
Test model
========================================================
"""

import numpy as np
import pytest

from TransitionSolver import benchmarks


POTENTIALS = [
    ("RSS_BP1", 6805167415.204226),
    ("RSS_BP2", 3868446316.603495),
    ("RSS_BP3", 27555032628.86091),
    ("RSS_BP4", 5195635377.453008),
    ("RSS_BP13", 3526135756.3748684),
]


@pytest.mark.parametrize("name, expected", POTENTIALS)
def test_potential(name, expected):
    test_model = getattr(benchmarks, name)
    assert np.isclose(test_model(np.array([10.0, -10.0]), 20.0), expected)
