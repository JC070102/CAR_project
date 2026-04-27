# Brier Score Reference Card

## What it is

Brier score is the cleanest measure of how good your probabilistic predictions are. It penalizes overconfidence and rewards calibrated uncertainty.

**Formula (per prediction):**
```
Brier_i = (predicted_probability − actual_outcome)²
```

Where:
- `predicted_probability` is your model's confidence the predicted-team won, between 0 and 1
- `actual_outcome` is 1 if that team won, 0 if they lost

**Aggregate score:**
```
Brier = mean(Brier_i over all predictions)
```

**Lower is better.** Range: 0 (perfect) to 1 (perfectly wrong).

## Calibration benchmarks

| Brier score | Reading |
|---|---|
| **0.25** | Random guessing — what you'd get always predicting 50/50 |
| **0.20-0.24** | Slightly better than random — your model has weak signal |
| **0.18-0.20** | Decent — meaningful but not great |
| **0.15-0.18** | Good — model is materially better than coin flip |
| **0.12-0.15** | Strong — competitive with sportsbook closing lines |
| **<0.12** | Excellent — better than most public models |

For LoL specifically, anything below 0.20 is a real result. Below 0.15 would be remarkable.

## Worked examples

**You predict 65% chance of T1 winning. T1 wins.**
```
Brier = (0.65 − 1)² = (-0.35)² = 0.1225
```
That's a good call — moderate confidence on the right side.

**You predict 90% chance of T1 winning. T1 loses.**
```
Brier = (0.90 − 0)² = 0.81
```
That's a brutal penalty — high confidence on the wrong side gets punished hard. This is what makes Brier good: it rewards humility on coin flips, punishes overconfidence on upsets.

**You predict 50% (a coin flip). T1 wins.**
```
Brier = (0.50 − 1)² = 0.25
```
Always 0.25 for any 50/50 prediction. Predicting 50/50 forever gives you a Brier of exactly 0.25 — the random-guessing baseline.

**You predict 60% T1 over 10 games. T1 wins 6 of them.**
- 6 wins × (0.60 − 1)² + 4 losses × (0.60 − 0)² = 6(0.16) + 4(0.36) = 0.96 + 1.44 = 2.40
- Average Brier = 0.240
This shows the model is well-calibrated (60% prediction matches 60% win rate) but doesn't have much signal beyond the long-run base rate.

## Tracking template

Keep a simple CSV. One row per prediction:

```
date,team1,team2,bo,predicted_p_team1,actual_winner,brier_i,notes
2026-04-26,Hanwha Life,T1,5,0.73,Hanwha Life,0.0729,Roster confirmed
2026-04-27,Cloud9,Team Liquid,3,0.42,Team Liquid,0.1764,Yeon flagged low GP
2026-04-28,Gen.G,Dplus Kia,5,0.81,Gen.G,0.0361,
```

After each match, compute `brier_i = (predicted_p_team1 − actual_outcome_team1)²` where actual_outcome_team1 is 1 if team1 won, 0 otherwise.

## Useful breakdowns

**Running Brier:** `mean(brier_i)` across all predictions. Track this weekly.

**By Bo length:**
- Bo1 Brier: average of brier_i for all Bo1 predictions
- Bo3 Brier: same
- Bo5 Brier: same

Lower Brier on Bo5 vs Bo1 confirms the "longer series, talent emerges" thesis.

**By region:** Same pattern, slice by team1's region. Tells you where the model works.

**Calibration check:** Group predictions by predicted probability bucket (50-60%, 60-70%, etc.). For each bucket, compute the actual win rate. A well-calibrated model has actual win rate ≈ middle of bucket. Plot this; it should look like a diagonal y=x line.

## Comparison to baselines

To know whether your Brier is good, compare against:

**Naive: predict 50% always.** Brier = 0.25.
If your model isn't beating this, it has zero signal.

**Naive: predict based on W%.** For each match, predict P(team A) = W%(team A) / (W%(team A) + W%(team B)).
This is a stronger baseline. Beating it means CAR adds signal beyond raw record.

**Naive: predict based on which team has more career CAR (un-projected).**
Beating this means Marcels adds value beyond raw observed CAR.

You want to beat all three. The interesting question is how much.

## What NOT to do

- **Don't compute Brier on subsets after the fact.** "Best Brier on Korea-only games" is cherry-picking. Pre-commit to which slices you care about.
- **Don't tune the model after seeing predictions.** That's overfitting to recent results. Tune on historical data, lock the parameters, then track live predictions without modifying.
- **Don't average Briers across time periods.** Track a rolling window or report each separately. A bad month shouldn't be erased by a good year.

## Quick mental shortcut

If you predict X% and the prediction is right, your Brier penalty for that game is `((X − 100)/100)²`. So:
- 80% confidence, right: 0.04 (excellent)
- 70% confidence, right: 0.09 (good)
- 60% confidence, right: 0.16 (modest credit)
- 60% confidence, wrong: 0.36 (substantial penalty)
- 80% confidence, wrong: 0.64 (very bad)
- 95% confidence, wrong: 0.9025 (catastrophic — you were sure and wrong)

**The asymmetry is the point.** Confident-and-right beats neutral-and-right by a small margin. Confident-and-wrong loses to neutral-and-wrong by a big margin. Brier teaches you to be honest about uncertainty.
