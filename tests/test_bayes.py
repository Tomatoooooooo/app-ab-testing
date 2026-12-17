import pytest

from app_ab_testing.analyze import compare_proportions
from app_ab_testing.bayes import beta_binomial


def test_no_difference_is_a_coin_flip():
    assert beta_binomial(200, 1_000, 200, 1_000).prob_better == pytest.approx(
        0.5, abs=0.01
    )


def test_flat_prior_matches_one_sided_p_value():
    data = (5_000, 25_000, 5_130, 25_000)
    one_sided = compare_proportions(*data).p_value / 2
    assert beta_binomial(*data).prob_better == pytest.approx(1 - one_sided, abs=0.005)


def test_strong_prior_pulls_the_estimate_toward_no_effect():
    data = (20, 100, 30, 100)
    flat = beta_binomial(*data).diff_mean
    strong = beta_binomial(*data, prior=(200, 800)).diff_mean
    assert 0 < strong < flat
