# tests/test_analyze.py
import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

from app_ab_testing.analyze import (
    bootstrap_ci,
    compare_means,
    compare_proportions,
    cuped_adjust,
    stratified_diff,
)


def test_proportions_match_statsmodels():
    ours = compare_proportions(5_000, 25_000, 5_300, 25_000)
    _, p = proportions_ztest([5_300, 5_000], [25_000, 25_000])
    assert ours.p_value == pytest.approx(p)
    assert ours.diff == pytest.approx(0.012)
    assert ours.relative == pytest.approx(0.06)


def test_cuped_keeps_the_average_and_shrinks_the_noise(df):
    adjusted = cuped_adjust(df["minutes"], df["pre_minutes"])
    assert adjusted.mean() == pytest.approx(df["minutes"].mean())
    r = np.corrcoef(df["minutes"], df["pre_minutes"])[0, 1]
    assert adjusted.var() / df["minutes"].var() == pytest.approx(1 - r**2)


def test_bootstrap_agrees_with_the_t_interval(df):
    c = df.loc[df["group"] == "control", "minutes"][:5_000]
    t = df.loc[df["group"] == "treatment", "minutes"][:5_000]
    low, high = bootstrap_ci(c, t, lambda a, b: b.mean() - a.mean())
    formula = compare_means(c, t)
    assert low == pytest.approx(formula.low, abs=0.15)
    assert high == pytest.approx(formula.high, abs=0.15)


def test_stratifying_shrinks_the_standard_error(df):
    df = df.assign(active=df["pre_minutes"] > 0)
    c, t = (df.loc[df["group"] == g, "converted"] for g in ("control", "treatment"))
    assert stratified_diff(df, "converted", "active").se < compare_means(c, t).se


def test_false_positive_rate_is_about_five_percent():
    """The A/A test: no real effect, so about 5% of runs should be significant."""
    rng = np.random.default_rng(0)
    x = rng.binomial(2_000, 0.2, size=(4_000, 2))
    p = [compare_proportions(a, 2_000, b, 2_000).p_value for a, b in x]
    share = np.mean(np.array(p) < 0.05)
    assert stats.binomtest(int(share * 4_000), 4_000, 0.05).pvalue > 0.001
