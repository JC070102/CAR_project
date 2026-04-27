"""
validation_harness.py — Batch backtest the prediction model on historical series.

For every series in the per-game data, runs an as-of prediction (using
compute_car_at_cutoff with the series date as cutoff) and scores it against
the actual outcome.

Output: validation_results.csv (one row per scored series).
Resumable: re-running skips series already in the output file.
Caching: CAR pipeline runs once per unique cutoff date, not once per series.

Usage:
    python validation_harness.py                       # all years, all leagues
    python validation_harness.py --year 2025           # single year
    python validation_harness.py --year 2025 --max 20  # limit for testing
    python validation_harness.py --leagues LCK LEC     # restrict leagues
    python validation_harness.py --skip-week-1         # exclude first week of each split
"""
import argparse
import math
import os
import sys
import time
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from team_strength import (
    compute_team_strength, compute_car_at_cutoff, BETA, get_beta, _zscore
)

PER_GAME_FILES = [
    os.path.join(_HERE, 'per_game', f)
    for f in ['2023_per_game_filtered.csv',
              '2024_per_game_filtered.csv',
              '2025_per_game_filtered.csv',
              '2026_per_game_filtered.csv']
]
RESULTS_FILE = os.path.join(_HERE, 'validation_results.csv')
RESULTS_COLS = [
    'series_date','league','year','split','playoffs',
    'team1','team2','bo_length','games_won_team1','games_won_team2',
    'actual_winner','predicted_p_team1',
    # Combined strength + components (components allow post-hoc weight tuning
    # without re-running the harness for every CAR/macro weight ratio)
    'team1_strength','team2_strength',
    'team1_z_proj_war','team1_macro_score',
    'team2_z_proj_war','team2_macro_score',
    'beta','binary_brier','soft_brier','flags',
]


# ── series identification ─────────────────────────────────────────────────────

def identify_series(pg, years=None, leagues=None):
    """
    Group per-game data into series. Definition: all games on the same calendar
    day between the same two teams.

    Returns DataFrame with one row per series.
    """
    team_rows = pg[pg['position'] == 'team'].copy()
    if years:
        team_rows = team_rows[team_rows['year'].isin(years)]
    if leagues:
        team_rows = team_rows[team_rows['league'].isin(leagues)]

    team_rows['_date'] = pd.to_datetime(team_rows['date'], errors='coerce')
    team_rows['_dateonly'] = team_rows['_date'].dt.date

    # Each gameid = one game. Build per-game record with the two teams' results.
    games = team_rows.groupby('gameid').agg(
        date_only =('_dateonly', 'first'),
        league    =('league',   'first'),
        year      =('year',     'first'),
        split     =('split',    'first'),
        playoffs  =('playoffs', 'first'),
        teams     =('teamname', lambda s: tuple(sorted(s.tolist()))),
    ).reset_index()
    games = games[games['teams'].apply(len) == 2]

    # Pull per-team results
    results_lookup = (team_rows.set_index(['gameid','teamname'])['result']
                      .to_dict())

    series = []
    for (d, teams), grp in games.groupby(['date_only', 'teams']):
        if len(teams) != 2:
            continue
        t1, t2 = teams
        w1 = w2 = 0
        for gid in grp['gameid']:
            r1 = results_lookup.get((gid, t1), 0)
            r2 = results_lookup.get((gid, t2), 0)
            w1 += int(r1); w2 += int(r2)
        n = len(grp)
        bo = 1 if n == 1 else (3 if n <= 3 else 5)
        winner = t1 if w1 > w2 else t2 if w2 > w1 else None
        if winner is None:
            continue  # malformed — shouldn't happen
        series.append({
            'series_date': d,
            'league':      grp.iloc[0]['league'],
            'year':        int(grp.iloc[0]['year']),
            'split':       grp.iloc[0]['split'],
            'playoffs':    bool(grp.iloc[0]['playoffs']),
            'team1':       t1,
            'team2':       t2,
            'games_won_team1': w1,
            'games_won_team2': w2,
            'bo_length':   bo,
            'actual_winner': winner,
        })

    sdf = pd.DataFrame(series).sort_values(['series_date','league','team1']).reset_index(drop=True)
    return sdf


def filter_interior(series_df, days_into_split=5):
    """Drop the first `days_into_split` days of games per (league, year, split, playoffs)."""
    out = []
    for (lg, yr, sp, po), grp in series_df.groupby(['league','year','split','playoffs']):
        first = grp['series_date'].min()
        cutoff = pd.to_datetime(first) + timedelta(days=days_into_split)
        keep = grp[pd.to_datetime(grp['series_date']) >= cutoff]
        out.append(keep)
    return pd.concat(out, ignore_index=True) if out else series_df


# ── prediction (uses cached at-cutoff CAR result) ─────────────────────────────

def run_prediction(series_row, master_p, master_t, ts, beta=None):
    """
    Apply a precomputed (master_p, master_t, ts) to a single series row.
    Returns dict with prediction outputs, or None if either team is missing
    from the at-cutoff master.

    beta=None uses get_beta() per-league lookup. Pass an explicit float
    to override (e.g. for a uniform-beta backtest comparison).
    """
    t1_name = series_row['team1']
    t2_name = series_row['team2']

    t1_rows = ts[(ts['Team'] == t1_name) & (ts['Year'] == series_row['year'])]
    t2_rows = ts[(ts['Team'] == t2_name) & (ts['Year'] == series_row['year'])]
    if len(t1_rows) == 0 or len(t2_rows) == 0:
        return None

    t1 = t1_rows.iloc[0]
    t2 = t2_rows.iloc[0]

    if beta is None:
        beta = get_beta(t1.get('League'), t2.get('League'))

    delta = float(t1['Team_Strength']) - float(t2['Team_Strength'])
    p1 = 1.0 / (1.0 + math.exp(-beta * delta))

    # Outcome
    binary = 1.0 if series_row['actual_winner'] == t1_name else 0.0
    total = series_row['games_won_team1'] + series_row['games_won_team2']
    soft = series_row['games_won_team1'] / total if total > 0 else np.nan

    # Flags: count starters with low GP / no history / cross-region in either team
    flags = []
    for team_name, year in [(t1_name, int(t1['Year'])), (t2_name, int(t2['Year']))]:
        sub = master_p[(master_p['Team'] == team_name) & (master_p['Year'] == year)]
        if len(sub) == 0:
            continue
        if (sub['proj_splits_used'] == 0).any():
            flags.append(f"{team_name}:rookie")
        if (sub['cross_region_first']).any():
            flags.append(f"{team_name}:xregion")
        if (sub['GP'] < 12).sum() >= 2:
            flags.append(f"{team_name}:low-sample")

    return {
        'predicted_p_team1':  round(p1, 4),
        'team1_strength':     round(float(t1['Team_Strength']), 4),
        'team2_strength':     round(float(t2['Team_Strength']), 4),
        'team1_z_proj_war':   round(float(t1.get('z_Proj_WAR', np.nan)), 4)
                              if not pd.isna(t1.get('z_Proj_WAR', np.nan)) else np.nan,
        'team1_macro_score':  round(float(t1.get('Macro_Score', np.nan)), 4)
                              if not pd.isna(t1.get('Macro_Score', np.nan)) else np.nan,
        'team2_z_proj_war':   round(float(t2.get('z_Proj_WAR', np.nan)), 4)
                              if not pd.isna(t2.get('z_Proj_WAR', np.nan)) else np.nan,
        'team2_macro_score':  round(float(t2.get('Macro_Score', np.nan)), 4)
                              if not pd.isna(t2.get('Macro_Score', np.nan)) else np.nan,
        'beta':               round(beta, 4),
        'binary_brier':       round((p1 - binary) ** 2, 6),
        'soft_brier':         round((p1 - soft) ** 2, 6) if not pd.isna(soft) else np.nan,
        'flags':              '; '.join(flags) if flags else '',
    }


# ── main loop ─────────────────────────────────────────────────────────────────

def load_existing_results():
    if not os.path.exists(RESULTS_FILE):
        return set()
    df = pd.read_csv(RESULTS_FILE)
    if len(df) == 0:
        return set()
    keys = set()
    for _, r in df.iterrows():
        keys.add((str(r['series_date']), r['league'], r['team1'], r['team2']))
    return keys


def append_result(row_dict):
    file_exists = os.path.exists(RESULTS_FILE)
    df = pd.DataFrame([row_dict])[RESULTS_COLS]
    df.to_csv(RESULTS_FILE, mode='a', index=False, header=not file_exists)


def run_validation(years=None, leagues=None, max_series=None,
                   skip_week_1=True, beta=None, min_per_team_gp=5):
    """beta=None uses per-league lookup via get_beta()."""
    print(f"Loading per-game data...", end=' ', flush=True)
    pg = pd.concat([pd.read_csv(f, low_memory=False) for f in PER_GAME_FILES],
                   ignore_index=True)
    print(f"{len(pg):,} rows")

    print("Identifying series...", end=' ', flush=True)
    series = identify_series(pg, years=years, leagues=leagues)
    print(f"{len(series)} series found")

    if skip_week_1:
        series = filter_interior(series)
        print(f"After dropping first week of each split: {len(series)} series")

    if max_series:
        series = series.head(max_series)
        print(f"Limited to {max_series} for this run")

    done = load_existing_results()
    if done:
        print(f"Resuming: {len(done)} series already in {RESULTS_FILE}")
        before = len(series)
        series = series[~series.apply(
            lambda r: (str(r['series_date']), r['league'], r['team1'], r['team2']) in done,
            axis=1
        )]
        print(f"  {len(series)} series remaining")

    if len(series) == 0:
        print("Nothing to do.")
        return

    # Cache: master tuples keyed by cutoff date
    cache = {}
    completed = 0
    skipped = 0
    t_start = time.time()

    for idx, srow in series.iterrows():
        cutoff = str(srow['series_date'])
        if cutoff not in cache:
            try:
                t0 = time.time()
                # Suppress marcels.py print noise on each iteration
                import io, contextlib
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    mp, mt = compute_car_at_cutoff(pg, cutoff, min_team_gp=2)
                    pg_for_macro = pg.copy()
                    pg_for_macro['_d'] = pd.to_datetime(pg_for_macro['date'], errors='coerce')
                    pg_for_macro = pg_for_macro[pg_for_macro['_d'] < pd.to_datetime(cutoff)]
                    ts = compute_team_strength(mt, pg_for_macro)
                cache[cutoff] = (mp, mt, ts)
                dt = time.time() - t0
                print(f"  [{cutoff}] CAR pipeline: {dt:.1f}s")
            except Exception as e:
                print(f"  [{cutoff}] FAILED: {e}")
                skipped += 1
                continue

        mp, mt, ts = cache[cutoff]
        result = run_prediction(srow, mp, mt, ts, beta=beta)
        if result is None:
            skipped += 1
            continue

        out = {**srow.to_dict(), **result}
        out['series_date'] = str(out['series_date'])
        append_result(out)
        completed += 1

        if completed % 10 == 0:
            elapsed = time.time() - t_start
            print(f"  Progress: {completed} scored, {skipped} skipped, "
                  f"{elapsed/60:.1f} min elapsed")

    print(f"\nDone. Scored {completed} series, skipped {skipped}.")
    print(f"Results in {RESULTS_FILE}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--year',         type=int, action='append',
                        help='Year(s) to include (repeat flag for multiple)')
    parser.add_argument('--leagues',      nargs='+',
                        help='Per-game league codes (e.g. LCK LEC LCS)')
    parser.add_argument('--max',          type=int,
                        help='Limit total series for testing')
    parser.add_argument('--no-skip-week-1', action='store_true',
                        help='Include first week of each split')
    parser.add_argument('--beta',         type=float, default=None,
                        help='Override logistic beta (default: per-league lookup)')
    args = parser.parse_args()

    run_validation(
        years=args.year,
        leagues=args.leagues,
        max_series=args.max,
        skip_week_1=not args.no_skip_week_1,
        beta=args.beta,
    )


if __name__ == '__main__':
    main()
