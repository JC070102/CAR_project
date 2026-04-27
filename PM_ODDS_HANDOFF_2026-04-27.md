# Polymarket Historical Odds — Cowork Handoff (2026-04-27)

Two new additive scripts and their outputs. **No existing files were modified.**

## What's new

| File | Purpose |
|---|---|
| `pm_historical_odds.py` | Fixed-discovery PM closing-line fetcher. Builds `closing_odds_polymarket.csv` + coverage report. |
| `compute_pm_brier.py` | Head-to-head Brier comparison: model vs PM de-vigged closing line. |
| `pm_cache/` (auto-created) | Cache of raw events / parsed events / matched events / closing prices for resumability. |
| `closing_odds_polymarket.csv` (output) | Spec-format CSV: `date, league, team1, team2, source, team1_close_odds, team2_close_odds, vig_pct, devigged_p_team1, actual_winner` + Brier-comparison columns. |
| `coverage_report_polymarket.md` (output) | Per-(year, league) coverage table + honesty assessment. |
| `pm_brier_summary.md` (output) | Overall + per-league + per-year head-to-head Brier with beat-rate. |
| `pm_brier_per_row.csv` (output) | Per-series model_brier / pm_brier / delta / who-wins. |

## What was diagnosed

`polymarket_fetcher.find_lol_markets()` was correctly flagged as broken in
`HANDOFF_2026-04-26.md`. Confirmed on live API today:

1. **`tag_slug=lol` is silently ignored** by Gamma `/markets`. Returns Joe
   Biden COVID, Airbnb IPO, Supreme Court markets — no LoL filter applied.
2. **`event_title` is not a field** on `/markets` responses. The title sits
   at `events[].title`, which is why downstream parsing returned None.
3. **Working filter:** `tag_id=65` (the actual LoL tag ID, found by inspecting
   `events/{id}.tags`). Verified by enumerating ~1700 closed events; ~1621
   are match-format, ~84 are tournament-level.

`pm_historical_odds.py` uses the working `tag_id=65` path. It does **not**
patch `polymarket_fetcher.py` — the existing module is untouched and the
existing alias dict + `match_team` are imported and reused as a baseline.

## How to run (recommended one-liner)

```powershell
pycar pm_historical_odds.py --all
pycar compute_pm_brier.py
```

Estimated runtime: ~30–90 min total (roughly 1700 closing-price fetches at
0.4s each = ~12 min, plus pagination + parse + matching). The script is
**resumable** — caches each phase's output in `pm_cache/`. Rerun with `--all`
will skip completed phases unless `--force` is passed.

Phase-by-phase if you want to inspect intermediate outputs:

```powershell
pycar pm_historical_odds.py --discover     # ~30 sec; raw events dump
pycar pm_historical_odds.py --match        # ~5 sec; cross-ref against validation_results.csv
pycar pm_historical_odds.py --prices       # the long phase: closing-line fetches
pycar pm_historical_odds.py --report       # writes the CSV + markdown coverage report
pycar pm_historical_odds.py --sanity       # cross-check vs the rows you've already filled in paper_log.csv
```

## Known limitations — read before celebrating

1. **No 2024 Polymarket data.** ~1700 LoL events found, year breakdown:
   2024=0, 2025=213, 2026=1408. Any Brier comparison is implicitly
   restricted to 2025+. Half of `validation_results.csv` (the 2024 rows,
   n≈1212) cannot be compared against PM closing lines.

2. **Selection bias on the matched subset.** Polymarket only lists a market
   when there's expected liquidity, which skews toward LCK/LEC/LCS tier-1
   matches. The matched subset is not a random sample of your 2456 series;
   it's the subset where the public also placed money. Brier on this subset
   is a fair comparison *on the population PM made markets for*, not on the
   full validation set. The honesty section of `coverage_report_polymarket.md`
   spells this out.

3. **Team name matching.** I bootstrapped the alias dict (in
   `pm_historical_odds.EXTRA_ALIASES`) with what I expect based on your
   master team list (112 unique teams), but PM has variants I haven't seen.
   After the first run, look at `pm_cache/unmatched_teams.csv` and add new
   aliases. Re-run `--match --report` to pick up the corrections.

4. **PM "match-winner" market only.** I extract the moneyline market
   (`groupItemTitle == "Match Winner"`); handicap / totals / map markets are
   ignored. That matches your current model scope (binary series win prob).

5. **Vig.** Polymarket CLOB markets typically run sub-1% vig but the older
   AMM-style legacy markets can be wider. Each row's `vig_pct` is preserved
   so you can filter downstream (e.g. only rows with vig < 2%).

6. **Closing-line definition.** Snapshot taken 30 minutes before the
   market's `endDate` (configurable via `CLOSE_LOOKBACK_MIN`). For markets
   that resolved hours after match start, this is still pre-result. For
   short-fuse markets it could capture in-play odds — flag if you see weird
   volatility.

## Beat-rate interpretation (per the original brief)

- **30–40%**  competitive parity — model has real signal alongside the market
- **45–55%**  publishable — rare for any standalone model
- **55%+**   either exceptional or overfit/leakage — investigate first

The script applies four leakage / sanity checks before reporting:
- Duplicate `(date, team1, team2, bo)` rows
- Model probability exactly equal to actual outcome (suspect logging)
- Snapshot timestamps after market endDate (would be post-resolution)
- Degenerate 0/100c closing lines (already-resolved markets)

## What I did NOT do

- **No paid odds APIs were trialed.** The brief said "only flag these to JC
  if free sources prove inadequate." Polymarket's coverage of 2025+ is
  sufficient for the head-to-head; surveying `OddsJam` / `OddsMatrix` /
  `The Odds API` is unnecessary unless you want to extend coverage to 2024
  or beyond LoL — let me know.
- **No OddsPortal / Wayback scraping.** Polymarket's CLOB price-history
  endpoint is sharper and more accessible than scraped book aggregator data.
  Same logic: skip unless you want 2024 history.
- **No edits to existing files.** All my work is additive. To revert:
  delete the four new files + `pm_cache/`.

## What you should look at first when the script finishes

1. `coverage_report_polymarket.md` — top-of-file shows total matched n. If
   it's surprisingly low (e.g., < 600), check `pm_cache/unmatched_teams.csv`
   for fixable name-alias issues.
2. `pm_brier_summary.md` — overall beat-rate + per-league. If overall is in
   the 30-40% band or the 45-55% band, the comparison is publishable in the
   normal sense. If it's > 55%, look at the leakage warnings and the
   per-league rows for any single league that's an outlier.
3. `pm_brier_per_row.csv` — sort by `brier_delta` to see which series the
   model crushed PM on (and vice versa). Often informative for diagnosing
   structural issues (e.g., does the model lose heavy in any specific league
   or against any specific PM team-name spelling that may have been
   mismatched?).

— Cowork
