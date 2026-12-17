from app_ab_testing.checks import daily_effect, srm_check
from app_ab_testing.simulate import simulate_experiment


def test_healthy_split_passes(df):
    sizes = df["group"].value_counts()
    assert srm_check(sizes["control"], sizes["treatment"]).ok


def test_lost_users_are_caught():
    bad = simulate_experiment(56_000, lift=0, lost_treated=0.05)
    sizes = bad["group"].value_counts()
    assert not srm_check(sizes["control"], sizes["treatment"]).ok


def test_uneven_split_is_fine_if_it_was_planned():
    assert srm_check(90_000, 10_000, treatment_share=0.1).ok


def test_novelty_shows_up_as_a_fading_effect():
    d = daily_effect(simulate_experiment(56_000, lift=0, novelty=0.6))
    assert d.loc["day1", "low"] > 0
    assert d.loc["day1", "diff"] > 3 * abs(d.loc["day7", "diff"])
