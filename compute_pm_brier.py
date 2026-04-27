"""
compute_pm_brier.py — Head-to-head Brier comparison: model vs Polymarket
closing line, on the matched subset only.

Inputs:
  closing_odds_polymarket.csv  (produced by pm_historical_odds.py --report)

Outputs:
  pm_brier_summary.md          (overall + per-(year, league) breakdown)
  pm_brier_per_row.csv         (per-series model_brier, pm_brier, delta, who-wins)

Design notes
------------
- Brier convention is squared error of the win probability for team1 against
  the binary outcome. validation_results.csv already stores both
  predicted_p_team1 and binary_brier; we re-derive PM's de-vigged team1
  probability from the closing prices (sum-normalize) and compute its Brier.
- Beat-rate = fraction of matched series where model_brier < pm_brier.
- Per the project brief, the result interpretation is non-trivial. The
  honesty layer at the bottom of pm_brier_summary.md spells this out.

Leakage / sanity checks
-----------------------
1. Duplicate (date, team1, team2, bo) rows in inputs → flag and aggregate the
   duplicates.
2. Any row where the model used post-match information (predicted_p_team1
   exactly equals the binary outcome) → flag.
3. Any row whose snapshot_ts is AFTER endDate (would mean we sampled the
   resolved price, which is degenerate) → drop and report.
4. Any row where pm closing line is exactly 0/100 (already-resolved) → drop
   and report.

Usage:
  pycar compute_pm_brier.py
  pycar compute_pm_brier.py --year 2026     # filter to a single year
  pycar compute_pm_brier.py --league LCK    # filter to a single league
  pycar compute_pm_brier.py --min-vol 1000  # require minimum PM volume (TBD)
"""
import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
INP_CSV = os.path.join(_HERE, 'closing_odds_polymarket.csv')
OUT_MD = os.path.join(_HERE, 'pm_brier_summary.md')
OUT_PER_ROW = os.path.join(_HERE, 'pm_brier_per_row.csv')


def _check_leakage(df):
    """Apply leakage-detection sanity rules. Returns (clean_df, warnings_list)."""
    warnings = []

    # 1. Duplicate (date, team1, team2, bo)
    dupe_keys = ['date', 'team1', 'team2', 'bo']
    if df.duplicated(dupe_keys).any():
        n = int(df.duplicated(dupe_keys).sum())
        warnings.append(f"{n} duplicate (date, team1, team2, bo) rows found")
        df = df.drop_duplicates(dupe_keys, keep='first').reset_index(drop=True)

    # 2. Model probability exactly matches actual outcome (degenerate)
    actual = (df['actual_winner'] == df['team1']).astype(float)
    leak_mask = (
        ((df['model_p_team1'] == 1.0) & (actual == 1.0)) |
        ((df['model_p_team1'] == 0.0) & (actual == 0.0))
    )
    if leak_mask.any():
        n = int(leak_mask.sum())
        warnings.append(f"{n} rows have model_p_team1 = actual outcome exactly (suspicious — check logging)")
        # not auto-dropped; just flagged

    # 3. snapshot_ts after pm_endDate (sampled resolved price)
    # Note: pd.to_datetime with 'Z' suffix returns tz-aware. Direct .astype('int64')
    # on tz-aware Series can produce wrong magnitude in recent pandas. Use the
    # explicit .timestamp() method per row instead.
    if 'snapshot_ts' in df.columns and 'pm_endDate' in df.columns:
        try:
            end_dt = pd.to_datetime(df['pm_endDate'], utc=True)
            end_unix = end_dt.apply(lambda x: int(x.timestamp()))
            late = df['snapshot_ts'] > end_unix
            if late.any():
                n = int(late.sum())
                warnings.append(f"{n} snapshots taken AFTER pm_endDate — dropping (would be post-resolution)")
                df = df[~late].reset_index(drop=True)
        except Exception as e:
            warnings.append(f"snapshot/endDate comparison failed: {e}")

    # 4. PM closing line exactly 0 or 1 (already resolved)
    deg = (df['team1_close_odds'] <= 0.0) | (df['team1_close_odds'] >= 1.0) | \
          (df['team2_close_odds'] <= 0.0) | (df['team2_close_odds'] >= 1.0)
    if deg.any():
        n = int(deg.sum())
        warnings.append(f"{n} rows had degenerate closing line (0/100c) — dropping")
        df = df[~deg].reset_index(drop=True)

    return df, warnings


def compute_brier(df):
    """Compute model_brier (already present), pm_brier (from devigged_p_team1),
    and the delta. Returns the augmented df."""
    actual = (df['actual_winner'] == df['team1']).astype(float)
    df = df.copy()
    df['actual_t1'] = actual
    # pm_brier already in CSV but recompute defensively
    df['pm_brier'] = (df['devigged_p_team1'] - actual) ** 2
    # model_brier already in CSV, defensively recompute
    df['model_brier'] = (df['model_p_team1'] - actual) ** 2
    df['brier_delta'] = df['model_brier'] - df['pm_brier']  # negative = model better
    df['model_beats_pm'] = df['brier_delta'] < 0
    return df


def summarize(df):
    """Produce overall, per-year, per-league rollups."""
    n = len(df)
    if n == 0:
        return None
    overall = {
        'n':                  n,
        'model_brier_mean':   float(df['model_brier'].mean()),
        'pm_brier_mean':      float(df['pm_brier'].mean()),
        'delta_mean':         float(df['brier_delta'].mean()),
        'beat_rate':          float(df['model_beats_pm'].mean()),
        'model_acc':          float(((df['model_p_team1'] >= 0.5) == (df['actual_t1'] == 1)).mean()),
        'pm_acc':             float(((df['devigged_p_team1'] >= 0.5) == (df['actual_t1'] == 1)).mean()),
        'avg_vig_pct':        float(df['vig_pct'].mean()),
    }
    by_league = (df.groupby('league')
                   .agg(n=('model_brier', 'size'),
                        model_brier=('model_brier', 'mean'),
                        pm_brier=('pm_brier', 'mean'),
                        beat_rate=('model_beats_pm', 'mean'),
                        avg_vig=('vig_pct', 'mean'))
                   .round(4)
                   .sort_values('n', ascending=False))
    df['year'] = df['date'].astype(str).str.slice(0, 4).astype(int)
    by_year = (df.groupby('year')
                 .agg(n=('model_brier', 'size'),
                      model_brier=('model_brier', 'mean'),
                      pm_brier=('pm_brier', 'mean'),
                      beat_rate=('model_beats_pm', 'mean'))
                 .round(4))
    by_yl = (df.groupby(['year', 'league'])
               .agg(n=('model_brier', 'size'),
                    model_brier=('model_brier', 'mean'),
                    pm_brier=('pm_brier', 'mean'),
                    beat_rate=('model_beats_pm', 'mean'))
               .round(4))
    return overall, by_league, by_year, by_yl


def write_report(overall, by_league, by_year, by_yl, warnings):
    md = []
    md.append("# Model vs Polymarket — Head-to-Head Brier\n")
    md.append(f"_Generated: {datetime.utcnow().isoformat()}Z_\n")
    md.append("## Overall (matched subset only)\n")
    md.append(f"- n = **{overall['n']}**")
    md.append(f"- model Brier = **{overall['model_brier_mean']:.4f}**")
    md.append(f"- PM Brier (de-vigged) = **{overall['pm_brier_mean']:.4f}**")
    md.append(f"- delta (model - PM) = **{overall['delta_mean']:+.4f}**  "
              f"_(negative = model better)_")
    md.append(f"- beat-rate (model_brier < pm_brier) = **{100*overall['beat_rate']:.1f}%**")
    md.append(f"- pick accuracy: model **{100*overall['model_acc']:.1f}%**, PM **{100*overall['pm_acc']:.1f}%**")
    md.append(f"- average vig: **{overall['avg_vig_pct']:.2f}%**\n")

    md.append("## Per league\n")
    md.append(by_league.to_markdown())
    md.append("\n## Per year\n")
    md.append(by_year.to_markdown())
    md.append("\n## Per (year, league)\n")
    md.append(by_yl.to_markdown())

    md.append("\n## Sanity / leakage warnings\n")
    if warnings:
        for w in warnings:
            md.append(f"- {w}")
    else:
        md.append("- none flagged")

    md.append("\n## How to read this\n")
    md.append("**Beat-rate interpretation (per the project brief):**")
    md.append("- 30-40% : competitive parity. The model has real signal alongside the market.")
    md.append("- 45-55% : publishable result. Rare for any standalone model.")
    md.append("- 55%+ : either truly exceptional OR overfitting/data leakage. Investigate.")
    md.append("\n**Selection bias caveat.** This is the matched subset only — every series here is one Polymarket made a market for. That correlates with tier-1 leagues (LCK, LEC, LCS) and high-profile matches. Performance on this subset is *not* representative of model performance on the full validation set; it reflects performance on the games the public also bet on.\n")
    md.append("**De-vig assumption.** PM's de-vigged probability uses sum-normalization "
              "(p1 / (p1+p2)). For binary CLOB markets with vig under ~3%, this is a fine "
              "approximation; for legacy AMM markets with wider spreads, it can introduce "
              "small bias. The `vig_pct` column lets you filter to only tight markets.")
    md.append("\n**Closing-line definition.** Snapshot taken `CLOSE_LOOKBACK_MIN` minutes "
              "before the market's `endDate` (default 30). Adjusts to the closest available "
              "snapshot if 30-min-prior data is missing.\n")

    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    print(f"[brier] wrote {OUT_MD}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', type=int, default=None)
    ap.add_argument('--league', default=None)
    args = ap.parse_args()

    if not os.path.exists(INP_CSV):
        sys.exit(f"missing input: {INP_CSV}\nrun pm_historical_odds.py --all first")

    df = pd.read_csv(INP_CSV)
    if args.year:
        df = df[df['date'].astype(str).str.startswith(str(args.year))]
    if args.league:
        df = df[df['league'] == args.league]
    if df.empty:
        sys.exit("no rows after filter")

    df, warnings = _check_leakage(df)
    if warnings:
        print("[brier] sanity warnings:")
        for w in warnings: print("  -", w)

    df = compute_brier(df)
    df.to_csv(OUT_PER_ROW, index=False)
    print(f"[brier] wrote {OUT_PER_ROW} ({len(df)} rows)")

    summary = summarize(df)
    if summary is None:
        sys.exit("no rows to summarize")
    overall, by_league, by_year, by_yl = summary
    write_report(overall, by_league, by_year, by_yl, warnings)


if __name__ == '__main__':
    main()
