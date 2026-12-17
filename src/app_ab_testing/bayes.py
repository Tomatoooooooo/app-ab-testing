"""Bayesian analysis of a conversion rate with the beta-binomial model."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BayesResult:
    prob_better: float  # P(treatment rate > control rate | data)
    prob_worthwhile: float  # P(the gain is at least min_gain | data)
    diff_mean: float
    low: float  # 95% credible interval for the difference
    high: float
    loss_if_ship: float  # average rate we give up if treatment is really worse
    loss_if_hold: float  # average rate we give up if treatment is really better


def beta_binomial(
    x_c: int,
    n_c: int,
    x_t: int,
    n_t: int,
    *,
    prior: tuple[float, float] = (1, 1),
    min_gain: float = 0.0,
    draws: int = 400_000,
    seed: int = 0,
) -> BayesResult:
    rng = np.random.default_rng(seed)
    a, b = prior
    control = rng.beta(a + x_c, b + n_c - x_c, size=draws)
    treatment = rng.beta(a + x_t, b + n_t - x_t, size=draws)
    diff = treatment - control
    low, high = np.quantile(diff, [0.025, 0.975])
    return BayesResult(
        prob_better=float((diff > 0).mean()),
        prob_worthwhile=float((diff > min_gain).mean()),
        diff_mean=float(diff.mean()),
        low=float(low),
        high=float(high),
        loss_if_ship=float(np.maximum(-diff, 0).mean()),
        loss_if_hold=float(np.maximum(diff, 0).mean()),
    )
