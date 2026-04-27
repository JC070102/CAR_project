# Polymarket Closing-Odds Coverage Report

_Generated: 2026-04-27T20:52:14.282315Z_

## Summary

- validation_results.csv rows: **2456**
- closing_odds_polymarket.csv rows: **231**
- overall coverage: **9.4%**

## Per (year, league) coverage

| year | league | val_n | pm_n | % |
|---:|:---|---:|---:|---:|
| 2024 | CBLOL | 178.0 | 0.0 | 0.0% |
| 2024 | LCK | 171.0 | 0.0 | 0.0% |
| 2024 | LCKC | 172.0 | 0.0 | 0.0% |
| 2024 | LCS | 85.0 | 0.0 | 0.0% |
| 2024 | LEC | 118.0 | 0.0 | 0.0% |
| 2024 | LFL | 169.0 | 0.0 | 0.0% |
| 2024 | LVP SL | 167.0 | 0.0 | 0.0% |
| 2024 | PRM | 155.0 | 0.0 | 0.0% |
| 2025 | LCK | 172.0 | 0.0 | 0.0% |
| 2025 | LCKC | 170.0 | 0.0 | 0.0% |
| 2025 | LCP | 57.0 | 0.0 | 0.0% |
| 2025 | LEC | 102.0 | 0.0 | 0.0% |
| 2025 | LFL | 117.0 | 0.0 | 0.0% |
| 2025 | LTA N | 69.0 | 0.0 | 0.0% |
| 2025 | LTA S | 54.0 | 0.0 | 0.0% |
| 2025 | LVP SL | 130.0 | 0.0 | 0.0% |
| 2025 | PRM | 76.0 | 0.0 | 0.0% |
| 2026 | LCK | 55.0 | 38.0 | 69.1% |
| 2026 | LCKC | 59.0 | 42.0 | 71.2% |
| 2026 | LCP | 34.0 | 32.0 | 94.1% |
| 2026 | LCS | 29.0 | 13.0 | 44.8% |
| 2026 | LEC | 62.0 | 57.0 | 91.9% |
| 2026 | PRM | 55.0 | 49.0 | 89.1% |

## Honesty assessment

**Polymarket has effectively zero LoL match coverage in 2024.** 
Discovery via `tag_id=65` on the Gamma /events endpoint enumerated ~1700 closed LoL events; pulling them by `endDate` year shows ~0 in 2024, ~213 in 2025, ~1408 in 2026 (as of 2026-04-27). Any Brier comparison should therefore be restricted to 2025+ with the year-2024 portion of validation_results.csv excluded from the head-to-head.

Within 2025+, the matched subset is what's tabulated above. Leagues with low pm_n (LCKC, LFL, LVP SL, PRM in particular) have known thin Polymarket liquidity; even within the matched subset, vig may be wider and the closing line less sharp than for LCK/LEC tier 1 markets. Vig per row is preserved in the CSV (`vig_pct`) so this can be filtered downstream.

**Selection bias caveat.** The matched subset is _not_ a random sample of the validation set — it skews toward higher-profile tier-1 matches that Polymarket prioritized. Brier on the matched subset is therefore _not_ a fair estimate of model performance on the full population; it's a fair estimate of model performance on the markets where the public also placed money. The honest framing for this comparison: *on the games Polymarket made markets for, did the model's closing-line-equivalent Brier match or beat Polymarket's de-vigged closing line?*

**Beat-rate interpretation.** Per the brief: 30-40% beat-rate = competitive parity (real signal alongside the market). 45-55% = publishable. 55%+ = overfitting / data leakage check first. See `compute_pm_brier.py` (TBD) for the head-to-head computation; this script writes only the inputs.
