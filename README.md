# app ab testing

Design and analysis of a simulated A/B test: should an app send its
"live" push 30 minutes before a stream instead of at the start?

- [design.md](src/app_ab_testing/design.md): the plan, written before any data

## Run it

    uv sync
    uv run app_ab_testing --seed 7    # prints the report, saves daily_effect.png. seed is optional (defaults to 42).
    uv run pytest

## Example output

This simulation is seeded (42).

```text
0. PLAN
   Plan(per_group=25580, total=51160, enroll_days=14, total_days=21)

1. TRUST
   users 27,961 / 28,039  SRM p=0.742
   pre-period minutes, should not differ: p=0.29

2. RESULTS                  control  treat    diff     95% interval
PRIMARY converted            21.00   22.41   +1.40pp  [+0.72, +2.09]  p=5.6e-05
  with CUPED                 20.90   22.51   +1.61pp  [+1.06, +2.17]  p=1.4e-08
  stratified                 20.94   22.47   +1.54pp  [+1.00, +2.08]  p=2.5e-08
GUARDRAIL opted out           2.95    3.23   +0.28pp  [-0.01, +0.56]  p=0.058
secondary minutes            14.75   16.25   +1.49min [+0.82, +2.16]  p=1.3e-05
  with CUPED                 14.64   16.36   +1.72min [+1.21, +2.24]  p=4.6e-11
   relative lift in minutes, bootstrap: [+5.4%, +15.0%]

3. BAYESIAN VIEW
   P(treatment better)        100.00%
   P(gain at least 1% point)  87.8%
   95% credible interval      [+0.72, +2.09]pp
   expected loss if we ship   0.00000pp

4. DECISION
   HOLD: can't rule out an unacceptable rise in opt-outs.
```

Conversion rises about 1.4 points, but the opt-out interval reaches +0.56,
past the +0.5 margin, so the decision rule says HOLD.

![Daily effect on watching, with 95% intervals](docs/daily_effect.png)

## Methods

Two-proportion z-test, SRM check, CUPED, post-stratification, bootstrap,
non-inferiority guardrail, beta-binomial model. All data is simulated.