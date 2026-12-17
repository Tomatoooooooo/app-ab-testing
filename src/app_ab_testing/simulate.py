"""Make fake experiment data whose true effect we know."""

import numpy as np
import pandas as pd

from app_ab_testing.design import assign


def simulate_experiment(
    n_users: int,
    *,
    lift: float = 0.12,
    novelty: float = 0.0,
    opt_out_increase: float = 0.001,
    lost_treated: float = 0.0,
    enroll_days: int = 14,
    outcome_days: int = 7,
    seed: int = 42,
) -> pd.DataFrame:
    """One row per user.

    lift:         true relative change in the daily chance of watching (0.12 = +12%)
    novelty:      extra lift on day 1 that halves every day after
    lost_treated: share of non-watching treatment users a logging bug drops
    """
    rng = np.random.default_rng(seed)
    user_id = np.array([f"u{i:06d}" for i in range(n_users)])
    group = np.array([assign(u, "push_timing_v1") for u in user_id])
    treated = group == "treatment"

    # How keen each person is: their personal chance of watching on any given day.
    # Most people are near 0, a few watch almost every other day.
    keen = rng.beta(0.22, 4.0, size=n_users)

    # 28 days BEFORE the experiment: no treatment yet, so only keenness matters.
    pre_days = rng.binomial(28, keen)
    pre_minutes = rng.gamma(shape=2 * pre_days, scale=20)

    # The outcome window: one True/False per user per day.
    day = np.arange(outcome_days)
    day_lift = lift + novelty * 0.5**day
    chance = keen[:, None] * (1 + day_lift * treated[:, None])
    watched = rng.random((n_users, outcome_days)) < chance
    minutes = rng.gamma(shape=2 * watched.sum(axis=1), scale=20)

    opted_out = rng.random(n_users) < 0.03 + opt_out_increase * treated

    df = pd.DataFrame(
        {
            "user_id": user_id,
            "group": group,
            "platform": rng.choice(["ios", "android"], size=n_users, p=[0.45, 0.55]),
            "enroll_day": rng.integers(0, enroll_days, size=n_users),
            "pre_minutes": pre_minutes,
            "converted": watched.any(axis=1).astype(int),
            "minutes": minutes,
            "opted_out": opted_out.astype(int),
        }
    )
    for d in day:
        df[f"day{d + 1}"] = watched[:, d].astype(int)

    if lost_treated > 0:
        at_risk = treated & (df["converted"] == 0)
        lost = at_risk & (rng.random(n_users) < lost_treated)
        df = df[~lost].reset_index(drop=True)
    return df
