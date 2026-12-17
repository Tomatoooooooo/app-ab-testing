"""Frequentist analysis: differences, confidence intervals, CUPED, bootstrap."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Result:
    control: float
    treatment: float
    diff: float
    se: float
    low: float
    high: float
    p_value: float

    @property
    def relative(self) -> float:
        return self.diff / self.control


def compare_proportions(
    x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05
) -> Result:
    """Two-proportion z-test. x = users who converted, n = users in the group."""
    p_c, p_t = x_c / n_c, x_t / n_t
    diff = p_t - p_c
    # p-value: assume no difference, so both groups share one pooled rate
    pooled = (x_c + x_t) / (n_c + n_t)
    se_null = np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    p_value = 2 * stats.norm.sf(abs(diff / se_null))
    # interval: no such assumption, each group keeps its own rate
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    z = stats.norm.ppf(1 - alpha / 2)
    return Result(p_c, p_t, diff, se, diff - z * se, diff + z * se, p_value)


def compare_means(control, treatment, alpha: float = 0.05) -> Result:
    """Welch's t-test on one number per user."""
    test = stats.ttest_ind(treatment, control, equal_var=False)
    ci = test.confidence_interval(1 - alpha)
    m_c, m_t = np.mean(control), np.mean(treatment)
    se = np.sqrt(
        np.var(control, ddof=1) / len(control)
        + np.var(treatment, ddof=1) / len(treatment)
    )
    return Result(m_c, m_t, m_t - m_c, se, ci.low, ci.high, test.pvalue)


def cuped_adjust(y: pd.Series, x: pd.Series) -> pd.Series:
    """Remove the part of y that pre-experiment data x already predicted.

    Call it on BOTH groups together, so they share one theta and one mean.
    """
    theta = np.cov(y, x)[0, 1] / np.var(x, ddof=1)
    return y - theta * (x - x.mean())


def bootstrap_ci(
    control,
    treatment,
    stat: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for any statistic of the two groups."""
    rng = np.random.default_rng(seed)
    c, t = np.asarray(control), np.asarray(treatment)
    draws = [
        stat(rng.choice(c, size=len(c)), rng.choice(t, size=len(t)))
        for _ in range(n_boot)
    ]
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def stratified_diff(df: pd.DataFrame, metric: str, stratum: str) -> Result:
    """Compare within each stratum, then average weighted by stratum size."""
    g = df.groupby([stratum, "group"], observed=True)[metric].agg(
        ["mean", "var", "size"]
    )
    c, t = g.xs("control", level="group"), g.xs("treatment", level="group")
    weight = (c["size"] + t["size"]) / len(df)
    mean_c = float((weight * c["mean"]).sum())
    mean_t = float((weight * t["mean"]).sum())
    variance = weight**2 * (c["var"] / c["size"] + t["var"] / t["size"])
    se = float(np.sqrt(variance.sum()))
    diff = mean_t - mean_c
    p_value = 2 * stats.norm.sf(abs(diff / se))
    return Result(mean_c, mean_t, diff, se, diff - 1.96 * se, diff + 1.96 * se, p_value)
