import pytest
from statsmodels.stats.power import TTestIndPower

from app_ab_testing.design import (
    assign,
    plan_duration,
    sample_size_mean,
    sample_size_proportion,
)


def test_sample_size_for_the_project():
    assert sample_size_proportion(0.20, 0.01) == 25_580


def test_half_the_mde_needs_about_four_times_the_users():
    ratio = sample_size_proportion(0.20, 0.005) / sample_size_proportion(0.20, 0.01)
    assert ratio == pytest.approx(4, rel=0.03)


def test_sample_size_mean_agrees_with_statsmodels():
    theirs = TTestIndPower().solve_power(effect_size=1 / 40, alpha=0.05, power=0.8)
    assert sample_size_mean(sd=40, mde=1) == pytest.approx(theirs, rel=0.001)


def test_duration_rounds_up_to_whole_weeks():
    plan = plan_duration(per_group=25_580, users_per_day=4_000, outcome_days=7)
    assert plan.enroll_days == 14
    assert plan.total_days == 21


def test_assignment_is_stable_and_balanced():
    assert assign("u1", "exp") == assign("u1", "exp")
    groups = [assign(f"u{i}", "exp") for i in range(20_000)]
    assert groups.count("treatment") / len(groups) == pytest.approx(0.5, abs=0.015)
