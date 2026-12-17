# tests/conftest.py
import pytest

from app_ab_testing.simulate import simulate_experiment


@pytest.fixture(scope="session")
def df():
    # built once and shared by every test, because simulating takes a moment
    return simulate_experiment(56_000)
