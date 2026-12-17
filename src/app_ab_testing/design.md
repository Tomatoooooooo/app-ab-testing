# Synthetic Experiment: push_timing_v1

**Hypothesis:** Because people often see a "live now" push too late to make time,
if we send the push 30 minutes before the stream instead of at the start,
then more people will watch a live stream.

**Variants:** control = push at stream start. treatment = push 30 minutes before.
**Population:** people who follow with notifications on.
**Enters the test:** when their first stream push is scheduled, before it is sent.
**Randomization unit:** user. **Split:** 50/50. **Salt:** push_timing_v1

**Primary metric:** converted = watched at least one live stream in the app
within 7 days of entering the test. One 0 or 1 per user. Non-watchers stay in as 0.
**Guardrail:** opted_out = turned notifications off within the same 7 days.
Margin: at most +0.5 points.
**Secondary (exploratory):** minutes watched in the 7 days.

**Baseline / MDE:** 20% / +1.0 point. Below +1 point the change isn't worth
the extra scheduling work. **Alpha / power:** 0.05 two-sided / 80%.
**Size:** 25,580 per group. With 4,000 new eligible people a day: 13 days,
rounded up to 14 for whole weeks, plus the 7-day window = 21 days in total.

**Checks first:** SRM (p < 0.001 fails), pre-period minutes balanced.
**Analysis:** two-proportion z-test. Also CUPED with minutes watched in the
28 days before entry, stratified by past activity, and a beta-binomial model
with a flat prior. The plain z-test makes the decision.

**Decision rule, in this order:**
1. SRM fails: INVALID. Find the bug.
2. Opt-out interval reaches +0.5 points or more: HOLD.
3. Primary interval is entirely above 0: SHIP.
4. Primary interval's top is below +1 point: DON'T SHIP.
5. Anything else: INCONCLUSIVE.

**Risks:** novelty (check the effect by day), quiet hours (no pushes at night),
other launches in the same weeks.