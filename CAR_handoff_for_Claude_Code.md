# CAR Project — Handoff for Series-Level Prediction Work

## Context

This is a continuation of a sabermetric-style player evaluation project for professional League of Legends. The core stat is **CAR (Contribution Above Replacement)** — analogous to baseball's WAR. The user is **Jack Carter (JC)**, a recent MBA grad with intensive LoL domain knowledge. He has published an essay introducing CAR at jtesports.com and is now extending the work into predictive territory.

You are joining at **Phase 2: series-level prediction tooling**. The retrospective CAR model and forward-looking Marcels projection system are already built and validated.

## What Already Exists

All in `C:\Users\jaspe\Documents\CAR_project` from prior sessions, available on user's local machine:

### Core data
- `master_players_new.csv` — 1,219 player-season rows, new CAR formula computed from per-game data
- `master_teams_new.csv` — 208 team-season rows
- `master_players_new_projected.csv` — adds Marcels-projected CAR per row
- `master_teams_new_projected.csv` — adds `Projected_Team_WAR` (sum of starter projections)
- `per_game/2023_per_game_filtered.csv` through `2026_per_game_filtered.csv` — Oracle's Elixir per-game data filtered to LCK/LCK CL/LEC/LCS/CBLOL/LCP/LTA N/LTA S (78,888 rows total)

### Code
- `data_adapter.py` — aggregates per-game data to player-split rows in OE Split CSV format
- `new_car.py` — computes CAR using v2 formula on aggregated data
- `build_new_master.py` — batch processor for all league-year combos
- `marcels.py` — Marcels projection module (locked config: weights `(5,2,1)`, `R=60`, tier discount on)
- `validation.py` — player-level validation harness (MAE/RMSE/R² vs naive baselines)
- `lol_war.py` — original (v1) CAR formula. Still present for reference; v2 supersedes.

## Locked Decisions (Don't Re-Litigate)

These were extensively discussed and are settled:

1. **Marcels config:** weights `(5, 2, 1)`, `R=60`, tier discount enabled. Validated as best of 7 alternatives by MAE/RMSE/R² on n=549 players with prior history.
2. **CAR formula v2** removes EGR/MLR/CTR%/D%P15 (OE proprietary indices). Replaces with derived team-context normalizers from per-game timeline data.
3. **Aggregation methodology:** sum/sum throughout (not OE's mixed mean-of-rates / sum/sum). Means CAR numbers will be ~1-3% off from OE-displayed values for DPM/CSPM/WPM/CWPM/WCPM. This is intentional and documented.
4. **League tiers:** LCK=1, LCK CL/LEC/LCS=2, CBLOL/LCP=3. Cross-tier history gets `0.5^|tier_diff|` discount. Symmetric (no tier-direction asymmetry).
5. **Cross-region transfers:** hard reset (no carry-forward history), flagged as `cross_region_first=True`.
6. **Rookies/no-history players:** smooth gradient via `include_current=True` mode in Marcels (current observed CAR pulled in at weight 5, anchored toward role median).

## Validation Status

Player-level Marcels validation is done:
- New CAR + Marcels (5/2/1 R60 tiered): MAE 11.13, RMSE 14.22, R² 0.18 (n=602 with prior history)
- Beats naive last-year baseline (MAE 13.05) and naive role-median baseline (MAE 11.87)
- Per-region: Korea most predictable (MAE 11.34), Pacific hardest (13.30)
- Per-role: Support cleanest (MAE 10.83), Top hardest (13.73)

**Series-level (Brier-score) validation is pending — that's your job.**

## What Needs to Be Built

### Project B — Hybrid Team Strength Score

Combines Projected Team CAR with team-level macro signal.

**Spec (locked):**
```
Macro_Score(team) = 
    0.20 × z(gold_diff_15_to_20)
  + 0.20 × z(xp_diff_15_to_20)
  + 0.30 × z(gold_diff_20_to_25)
  + 0.30 × z(xp_diff_20_to_25)

  where each z is computed within league-year.

Team_Strength(team) = 0.666 × z(Projected_Team_WAR) + 0.334 × Macro_Score
```

These weights are starting points. Validation may suggest adjusting after we see Brier results.

**Bo-series weight flexing:** SKIP for v1. JC explicitly said this might be noise dressed up as nuance. Use one fixed split (66.6/33.3) initially. After validation, if there's a measurable Brier improvement from flexing, add it.

### `compute_car_at_cutoff()` — date-bounded CAR computation

Given a target prediction date, slice per-game data to games before that date, then run new_car.py + Marcels to produce projections "as-of" that date. This is the foundation for honest retrospective testing.

```python
def compute_car_at_cutoff(per_game_df, cutoff_date, leagues=None):
    """
    Returns (master_players_asof, master_teams_asof) using only games dated < cutoff.
    """
```

### `predict_series.py` — the CLI tool

User-facing tool. Takes two team names + Bo length + optional date, returns win probability.

```
python predict_series.py --team1 "Hanwha Life Esports" --team2 "T1" --bo 5
# Output:
#   Team 1: HLE — Projected Team CAR: 112.7, Macro: +1.84z
#                  Roster: Zeus, Kanavi, Zeka, Viper, Delight
#                  Confidence flags: none
#   Team 2: T1 — Projected Team CAR: 65.3, Macro: -0.21z
#                 Roster: Doran, Oner, Faker, Gumayusi, Keria
#                 Confidence flags: none
#   Bo5 strength delta: +1.62
#   P(HLE wins): 73%
```

**Required confidence flags to surface:**
- Any starter with `cross_region_first=True`
- Any starter with `proj_splits_used=0` (rookie, full role-median fallback)
- Any starter with current GP < 12 (low sample size)
- Roster confirmation requested (output the 5 names; user confirms before saving)

### Logistic conversion

Strength delta → win probability:
```
P(team1) = 1 / (1 + exp(-β · ΔStrength))
```

`β` should be empirically calibrated by fitting against historical games. Initial guess: `β ≈ 0.5`. For first-pass validation, fit β on 2024 + 2025 historical series, hold out 2026 for validation.

### Brier score tracking

User will manually log predictions and outcomes. You should provide:
- A simple CSV format: `date, team1, team2, bo_length, predicted_p_team1, actual_winner`
- A `compute_brier.py` script that reads the log and outputs running Brier score, per-Bo-length breakdown, calibration curve

## Important Operational Notes

### Roster confirmation discipline (JC's flagged concern)

Before each prediction is saved, user MUST confirm the 5 starters per team match what'll actually play. Player swaps mid-week happen. The tool should:
1. Print the rostered starters for both teams
2. Pause for explicit user confirmation
3. Only save the prediction once confirmed

### Rookies and missing-data cases

JC accepts these as edge cases (~few games per year per league). Behavior:
- A team starting a brand-new rookie with no history → projection uses role median for that slot
- The tool should output a confidence flag noting this
- JC may choose to skip predicting that game manually

### Per-game data freshness

The per-game CSVs are downloaded weekly by JC from oracleselixir.com. Path:
`/mnt/user-data/outputs/per_game/{year}_per_game_filtered.csv`

For weekly live updates, JC will:
1. Replace the year file with updated download
2. Re-run `build_new_master.py` to refresh master_*_new.csv files
3. Predictions then run against the refreshed master

## JC's Style Preferences

- Wants conceptual walkthroughs before code, but doesn't need narration during implementation
- Pushes back when math seems off (good — has caught real issues)
- Prefers honest "we don't know enough" over speculative complexity
- Values transparency — methodology choices should be explicable to a sabermetrician
- Does NOT want predictions published until empirical validation supports them

## Testing Against Odds (Future)

Polymarket has ~0.02 vig and good closing-line liquidity for major matches.
JC plans to compare predictions vs Polymarket closing odds AFTER the model is internally validated.
This is *not* the primary validation — Brier vs actual outcomes is. Odds comparison is bonus.

## What NOT to Do

- Don't recompute CAR from scratch using a different methodology — the v2 formula is locked
- Don't tune Marcels weights/R further without empirical justification (validation results)
- Don't add Bo-flexed weights speculatively — wait for validation to justify
- Don't auto-publish predictions — JC owns the publication decision
- Don't "fix" the OE aggregation deviation — the sum/sum choice is intentional

## Useful Reference: New CAR Formula Summary

(Full version in `/mnt/user-data/outputs/CAR_formula_sheet.md`, but updated for v2:)

### Role weights (sum to 1.0 each)

**ADC (5 components):** DMG_GOLD_ratio 0.225, CSPM 0.15, DPM_adj 0.225 (tz_TEAM_DIFF_2025), neg_DTH 0.20, EGPM_adj 0.10 (tz_GD15), GD10_adj 0.10 (tz_LNE)

**Middle (8 components):** DMG_GOLD_ratio 0.20, XPD10 0.10 FLAT, DPM_adj 0.10 (tz_TEAM_DIFF_2025), KP_residual 0.15, GD10_adj 0.15 (tz_LNE), KS_pct 0.10, neg_DTH 0.10, EGPM_adj 0.10 (tz_GPR)

**Top (5 components):** EGPM_adj 0.25 (tz_TEAM_DIFF_1525), TLDPS 0.25, XPD10 0.20 FLAT, KP_residual 0.15, neg_DTH_adj 0.15 (tz_DRG)

**Jungle (8 components):** KP_residual 0.20, WCPM_type3 0.10, GD10_adj 0.10 (tz_JNG), EGPM_adj 0.20 (tz_JNG), JSAD 0.15, CSD10_adj 0.15 (tz_GD15), CWPM_type3 0.05, neg_DTH_adj 0.05 (tz_DRG)

**Support (5 components):** WCPM_type3 0.20, KP_residual 0.20, WPM_type3 0.20, neg_DTH 0.15, GD15_adj 0.25 (tz_TEAM_DIFF_1015)

### New macro normalizers
- `tz_TEAM_DIFF_1015` = 0.5·z(team gold diff 10→15) + 0.5·z(team xp diff 10→15)
- `tz_TEAM_DIFF_1525` = 0.5·z(team gold diff 15→25) + 0.5·z(team xp diff 15→25)
- `tz_TEAM_DIFF_2025` = 0.5·z(team gold diff 20→25) + 0.5·z(team xp diff 20→25)

All z-scoring within league-year context.

### Globals
- DAMPENING = 0.20
- MIN_GP_REPLACEMENT = 10
- REPLACEMENT_QUANTILE = 0.25
- WAR_SCALE = 10

## First Steps for Next Session

1. Read `master_players_new_projected.csv` and `master_teams_new_projected.csv` to understand the data shape
2. Read `marcels.py` and `new_car.py` to understand the existing pipeline
3. Build `compute_car_at_cutoff()` first — series-level work depends on it
4. Build the macro signal aggregation and combine with Projected_Team_WAR for Team_Strength
5. Build a validation harness: pick all "interior" games in 2025 (not first-series-of-split, just any game), compute as-of prediction, score with Brier
6. Build predict_series.py CLI for live use
7. Hand off CSV log format and brier_tracker.py for JC to use ongoing

Good luck. JC is a thoughtful collaborator 
