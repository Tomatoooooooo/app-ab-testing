"""Run the whole analysis in the order the design doc promised."""

import argparse

import matplotlib

matplotlib.use("Agg")  # draw to files, never open a window

import matplotlib.pyplot as plt
import pandas as pd

from app_ab_testing.analyze import (
    Result,
    bootstrap_ci,
    compare_means,
    compare_proportions,
    cuped_adjust,
    stratified_diff,
)
from app_ab_testing.bayes import beta_binomial
from app_ab_testing.checks import daily_effect, srm_check
from app_ab_testing.design import plan_duration, sample_size_proportion
from app_ab_testing.simulate import simulate_experiment

BASELINE, MDE = 0.20, 0.01
OPT_OUT_MARGIN = 0.005
USERS_PER_DAY, OUTCOME_DAYS = 4_000, 7


def decide(srm_ok: bool, primary: Result, guardrail: Result) -> str:
    """The decision rule from the design doc, written before seeing any data."""
    if not srm_ok:
        return "INVALID: group sizes are off. Find the bug before reading results."
    if guardrail.high >= OPT_OUT_MARGIN:
        return "HOLD: can't rule out an unacceptable rise in opt-outs."
    if primary.low > 0:
        return "SHIP: conversion rose and opt-outs stayed within the margin."
    if primary.high < MDE:
        return "DON'T SHIP: any gain is smaller than the one we care about."
    return "INCONCLUSIVE: the interval holds both zero and a worthwhile gain."


def show(name: str, r: Result, scale: float = 1, unit: str = "") -> None:
    print(
        f"{name:<26}{r.control * scale:8.2f}{r.treatment * scale:8.2f}"
        f"{r.diff * scale:+8.2f}{unit:<4}"
        f"[{r.low * scale:+.2f}, {r.high * scale:+.2f}]  p={r.p_value:.2g}"
    )


def rate(df: pd.DataFrame, metric: str) -> Result:
    g = df.groupby("group")[metric].agg(["sum", "size"])
    c, t = g.loc["control"], g.loc["treatment"]
    return compare_proportions(c["sum"], c["size"], t["sum"], t["size"])


def mean(df: pd.DataFrame, metric: str) -> Result:
    is_t = df["group"] == "treatment"
    return compare_means(df.loc[~is_t, metric], df.loc[is_t, metric])


def analyze(df: pd.DataFrame) -> str:
    sizes = df["group"].value_counts()
    srm = srm_check(sizes["control"], sizes["treatment"])
    print("1. TRUST")
    print(f"   users {srm.n_control:,} / {srm.n_treatment:,}  SRM p={srm.p_value:.3g}")
    before = mean(df, "pre_minutes")
    print(f"   pre-period minutes, should not differ: p={before.p_value:.2g}\n")

    df = df.assign(
        converted_adj=cuped_adjust(df["converted"], df["pre_minutes"]),
        minutes_adj=cuped_adjust(df["minutes"], df["pre_minutes"]),
        activity=pd.cut(
            df["pre_minutes"],
            [-1, 0, 60, 300, float("inf")],
            labels=["none", "low", "mid", "high"],
        ),
    )
    print("2. RESULTS                  control  treat    diff     95% interval")
    primary, guardrail = rate(df, "converted"), rate(df, "opted_out")
    show("PRIMARY converted", primary, 100, "pp")
    show("  with CUPED", mean(df, "converted_adj"), 100, "pp")
    show("  stratified", stratified_diff(df, "converted", "activity"), 100, "pp")
    show("GUARDRAIL opted out", guardrail, 100, "pp")
    show("secondary minutes", mean(df, "minutes"), 1, "min")
    show("  with CUPED", mean(df, "minutes_adj"), 1, "min")

    is_t = df["group"] == "treatment"
    low, high = bootstrap_ci(
        df.loc[~is_t, "minutes"],
        df.loc[is_t, "minutes"],
        lambda c, t: t.mean() / c.mean() - 1,
    )
    print(f"   relative lift in minutes, bootstrap: [{low:+.1%}, {high:+.1%}]\n")

    g = df.groupby("group")["converted"].agg(["sum", "size"])
    b = beta_binomial(
        g.loc["control", "sum"],
        g.loc["control", "size"],
        g.loc["treatment", "sum"],
        g.loc["treatment", "size"],
        min_gain=MDE,
    )
    print("3. BAYESIAN VIEW")
    print(f"   P(treatment better)        {b.prob_better:.2%}")
    print(f"   P(gain at least {MDE:.0%} point)  {b.prob_worthwhile:.1%}")
    print(f"   95% credible interval      [{b.low * 100:+.2f}, {b.high * 100:+.2f}]pp")
    print(f"   expected loss if we ship   {b.loss_if_ship * 100:.5f}pp\n")

    decision = decide(srm.ok, primary, guardrail)
    print(f"4. DECISION\n   {decision}")
    return decision


def plot_daily(df: pd.DataFrame, path: str) -> None:
    d = daily_effect(df) * 100
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.errorbar(range(1, len(d) + 1), d["diff"], yerr=1.96 * d["se"], fmt="o-")
    ax.axhline(0, color="gray", linewidth=1)
    ax.set(
        xlabel="Days since the user entered the test",
        ylabel="Difference (points)",
        title="Effect on daily watching, with 95% intervals",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the push-timing analysis.")
    parser.add_argument("--seed", type=int, default=42, help="simulation seed")
    args = parser.parse_args()
    per_group = sample_size_proportion(BASELINE, MDE)
    plan = plan_duration(per_group, USERS_PER_DAY, OUTCOME_DAYS)
    print(f"0. PLAN\n   {plan}\n")
    df = simulate_experiment(plan.enroll_days * USERS_PER_DAY, seed=args.seed)
    analyze(df)
    plot_daily(df, "daily_effect.png")
