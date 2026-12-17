"""Is the experiment trustworthy? Run these before looking at any result."""

from dataclasses import dataclass

import pandas as pd
from scipy.stats import chisquare

SRM_THRESHOLD = 0.001  # far stricter than 0.05: a real SRM gives a tiny p-value


@dataclass(frozen=True)
class SRMResult:
    n_control: int
    n_treatment: int
    p_value: float

    @property
    def ok(self) -> bool:
        return self.p_value >= SRM_THRESHOLD


def srm_check(
    n_control: int, n_treatment: int, treatment_share: float = 0.5
) -> SRMResult:
    """Chi-square test: do the group sizes match the split we asked for?"""
    total = n_control + n_treatment
    expected = [total * (1 - treatment_share), total * treatment_share]
    p = chisquare([n_control, n_treatment], f_exp=expected).pvalue
    return SRMResult(n_control, n_treatment, float(p))


def daily_effect(df: pd.DataFrame) -> pd.DataFrame:
    """Treatment minus control, for each day since the user entered the test."""
    day_cols = [c for c in df.columns if c.startswith("day")]
    rates = df.groupby("group")[day_cols].mean().T
    errors = df.groupby("group")[day_cols].sem().T
    return pd.DataFrame(
        {
            "diff": rates["treatment"] - rates["control"],
            "se": (errors["treatment"] ** 2 + errors["control"] ** 2) ** 0.5,
        }
    ).assign(
        low=lambda d: d["diff"] - 1.96 * d["se"],
        high=lambda d: d["diff"] + 1.96 * d["se"],
    )
