"""Plan the experiment: how many users, for how many days."""

import hashlib
import math
from dataclasses import dataclass

from scipy.stats import norm


def sample_size_proportion(
    baseline: float, mde: float, alpha: float = 0.05, power: float = 0.80
) -> int:
    """Users needed PER GROUP to detect an absolute change of `mde` in a rate."""
    p1, p2 = baseline, baseline + mde
    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)
    variance = p1 * (1 - p1) + p2 * (1 - p2)
    return math.ceil((z_alpha + z_power) ** 2 * variance / mde**2)


def sample_size_mean(
    sd: float, mde: float, alpha: float = 0.05, power: float = 0.80
) -> int:
    """Users needed PER GROUP to detect a change of `mde` in an average."""
    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)
    return math.ceil(2 * (z_alpha + z_power) ** 2 * sd**2 / mde**2)


@dataclass(frozen=True)
class Plan:
    per_group: int
    total: int
    enroll_days: int
    total_days: int


def plan_duration(per_group: int, users_per_day: int, outcome_days: int) -> Plan:
    """Turn a sample size into a calendar, rounding enrollment up to full weeks."""
    total = 2 * per_group
    raw_days = math.ceil(total / users_per_day)
    enroll_days = math.ceil(raw_days / 7) * 7
    return Plan(per_group, total, enroll_days, enroll_days + outcome_days)


def assign(user_id: str, experiment: str) -> str:
    """Put a user in a group. Same user + same experiment = same group, always."""
    digest = hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    return "treatment" if bucket < 50 else "control"
