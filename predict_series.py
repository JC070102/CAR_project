"""
predict_series.py — CLI series win-probability predictor.

Usage:
    python predict_series.py --team1 "Hanwha Life Esports" --team2 "T1" --bo 5
    python predict_series.py --team1 "T1" --team2 "Gen.G" --bo 3 --date 2025-03-01
    python predict_series.py --team1 "T1" --team2 "Cloud9" --bo 5 --beta 0.4
    python predict_series.py --team1 "T1" --team2 "Gen.G" --bo 5 --no-save
    python predict_series.py --list-teams              # show all available teams

Output:
    Team rosters with Projected CAR, confidence flags, Bo-N win probability.
    Pauses for roster confirmation before writing to predictions_log.csv.
"""
import argparse
import csv
import datetime
import math
import os
import sys

import pandas as pd
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from team_strength import compute_team_strength, compute_car_at_cutoff, BETA, get_beta

# ── file paths ────────────────────────────────────────────────────────────────
BASE = _HERE
PER_GAME_FILES = [
    os.path.join(BASE, 'per_game', f)
    for f in ['2023_per_game_filtered.csv',
              '2024_per_game_filtered.csv',
              '2025_per_game_filtered.csv',
              '2026_per_game_filtered.csv']
]
PLAYERS_FILE = os.path.join(BASE, 'master_players_new_projected.csv')
TEAMS_FILE   = os.path.join(BASE, 'master_teams_new_projected.csv')
LOG_FILE     = os.path.join(BASE, 'predictions_log.csv')
LOG_COLS     = ['date', 'team1', 'team2', 'bo_length',
                'predicted_p_team1', 'actual_winner', 'series_score']

ROLE_ORDER = ['Top', 'Jungle', 'Middle', 'ADC', 'Support']


# ── data loading ──────────────────────────────────────────────────────────────

def load_per_game():
    frames = [pd.read_csv(f, low_memory=False)
              for f in PER_GAME_FILES if os.path.exists(f)]
    if not frames:
        raise FileNotFoundError(f"No per-game files found in {BASE}/per_game/")
    return pd.concat(frames, ignore_index=True)


# ── team / player lookup ──────────────────────────────────────────────────────

def find_team(ts_df, name):
    """
    Return the most recent row for a team. Tries exact → case-insensitive →
    partial substring match. Returns a Series or None.
    """
    for pred in [
        lambda df: df['Team'] == name,
        lambda df: df['Team'].str.lower() == name.lower(),
        lambda df: df['Team'].str.lower().str.contains(name.lower(), na=False),
    ]:
        hits = ts_df[pred(ts_df)]
        if len(hits) == 1:
            return hits.iloc[0]
        if len(hits) > 1:
            # Prefer exact case match if multiple fuzzy hits
            exact = hits[hits['Team'] == name]
            row = exact if len(exact) == 1 else hits
            return row.sort_values('Year', ascending=False).iloc[0]
    return None


_POS_RAW_TO_LONG = {'top': 'Top', 'jng': 'Jungle', 'mid': 'Middle',
                    'bot': 'ADC', 'sup': 'Support'}


def get_starters(players_df, per_game_df, team, year, recent_n=5):
    """
    Identify starters for a team-year using the most recent `recent_n` games.

    Looks at the per-game data for the team's most recent N unique game days,
    and for each role picks the player who appeared most often during those
    games. Then looks up that player in the projected master to get proj_WAR
    and Marcels metadata.

    Falls back to all-of-year per-game data if the recent window is empty.
    Sets `missing_from_master = True` if the identified starter doesn't appear
    in the projected master (e.g. <gp_floor games this split).
    """
    games = per_game_df[
        (per_game_df['teamname'] == team) &
        (per_game_df['year'] == year) &
        (per_game_df['position'].isin(_POS_RAW_TO_LONG.keys()))
    ].copy()

    if len(games) > 0:
        games['_date'] = pd.to_datetime(games['date'], errors='coerce')
        # Most recent N unique gameids by date
        unique_recent = (games.sort_values('_date', ascending=False)
                              .drop_duplicates('gameid')
                              .head(recent_n))
        recent_gids = set(unique_recent['gameid'])
        recent = games[games['gameid'].isin(recent_gids)]
    else:
        recent = games

    starters = []
    for pos_raw, pos_long in _POS_RAW_TO_LONG.items():
        pos_recent = recent[recent['position'] == pos_raw]
        if len(pos_recent) == 0:
            pos_recent = games[games['position'] == pos_raw]

        if len(pos_recent) == 0:
            starters.append({
                'player': '???', 'pos': pos_long, 'gp': 0,
                'proj_war': np.nan,
                'proj_splits_used': 0,
                'cross_region_first': False,
                'missing_from_master': True,
            })
            continue

        starter_name = pos_recent['playername'].value_counts().index[0]

        m_row = players_df[
            (players_df['Player'] == starter_name) &
            (players_df['Team']   == team) &
            (players_df['Year']   == year)
        ]

        if len(m_row) > 0:
            p = m_row.iloc[0]
            starters.append({
                'player':             p['Player'],
                'pos':                pos_long,
                'gp':                 int(p['GP']),
                'proj_war':           float(p['proj_WAR'])
                                      if 'proj_WAR' in p.index and not pd.isna(p['proj_WAR'])
                                      else np.nan,
                'proj_splits_used':   int(p['proj_splits_used'])
                                      if 'proj_splits_used' in p.index else 0,
                'cross_region_first': bool(p['cross_region_first'])
                                      if 'cross_region_first' in p.index else False,
                'missing_from_master': False,
            })
        else:
            # Player appears in per-game data but not in projected master
            # (typically <GP_FLOOR games this split — rebuild master with gp_floor=1
            # to include them with proper Marcels projections).
            actual_gp = int(games[games['playername'] == starter_name]
                            .drop_duplicates('gameid').shape[0])
            starters.append({
                'player':             starter_name,
                'pos':                pos_long,
                'gp':                 actual_gp,
                'proj_war':           np.nan,
                'proj_splits_used':   0,
                'cross_region_first': False,
                'missing_from_master': True,
            })

    return starters


def confidence_flags(s):
    """Return list of flag strings for a starter dict."""
    flags = []
    if s.get('missing_from_master', False):
        flags.append('not in master (rebuild with gp_floor=1)')
    if s['cross_region_first']:
        flags.append('cross-region transfer')
    if s['proj_splits_used'] == 0 and not s.get('missing_from_master', False):
        flags.append('no prior history (role-median fallback)')
    if s['gp'] < 12 and s['gp'] > 0:
        flags.append(f"low sample ({s['gp']} GP)")
    return flags


# ── probability ───────────────────────────────────────────────────────────────

def win_prob(delta, beta=BETA):
    return 1.0 / (1.0 + math.exp(-beta * delta))


# ── display ───────────────────────────────────────────────────────────────────

def _fmt_proj(val):
    return f"{val:+.1f}" if not (isinstance(val, float) and math.isnan(val)) else "  n/a"


def print_team_block(label, team_row, starters):
    league = team_row['League']
    year   = int(team_row['Year'])
    print(f"\n{label}: {team_row['Team']}  [{league} {year}]")
    print(f"  Projected Team CAR : {team_row['Projected_Team_WAR']:.1f}")
    print(f"  Macro Score        : {team_row['Macro_Score']:+.2f}z")
    print(f"  Team Strength      : {team_row['Team_Strength']:+.3f}")
    print(f"  Roster:")
    for s in starters:
        flags = confidence_flags(s)
        flag_str = f"   [!] {', '.join(flags)}" if flags else ""
        print(f"    {s['pos']:8s}  {s['player']:22s}  proj_CAR {_fmt_proj(s['proj_war'])}{flag_str}")


# ── log ───────────────────────────────────────────────────────────────────────

def save_prediction(team1_name, team2_name, bo, p_team1, pred_date=None):
    if pred_date is None:
        pred_date = datetime.date.today().isoformat()
    exists = os.path.exists(LOG_FILE)
    with open(LOG_FILE, 'a', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_COLS)
        if not exists:
            writer.writeheader()
        writer.writerow({
            'date':              pred_date,
            'team1':             team1_name,
            'team2':             team2_name,
            'bo_length':         bo,
            'predicted_p_team1': round(p_team1, 4),
            'actual_winner':     '',
            'series_score':      '',
        })
    print(f"  Saved to {LOG_FILE}")
    print(f"  After the series: fill in 'actual_winner' and 'series_score'.")
    print(f"  series_score format: team1_wins-team2_wins  (e.g. '2-3' if team1 lost 2-3)")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Predict LoL series win probability using hybrid Team Strength.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--team1',      default=None)
    parser.add_argument('--team2',      default=None)
    parser.add_argument('--bo',         type=int, choices=[1, 3, 5], default=None)
    parser.add_argument('--date',       default=None,
                        help='As-of date (YYYY-MM-DD) for historical prediction')
    parser.add_argument('--beta',       type=float, default=None,
                        help=f'Override logistic scale (default: per-league lookup '
                             f'falling back to global={BETA})')
    parser.add_argument('--no-save',    action='store_true',
                        help='Skip writing to predictions_log.csv')
    parser.add_argument('--list-teams', action='store_true',
                        help='Print all teams in the current master and exit')
    # Polymarket-native betting analysis (optional)
    parser.add_argument('--price-t1',   type=int, default=None,
                        help='Polymarket price for team1 in cents (1-99)')
    parser.add_argument('--price-t2',   type=int, default=None,
                        help='Polymarket price for team2 in cents (1-99)')
    parser.add_argument('--bankroll',   type=float, default=None,
                        help='Bankroll for stake sizing (default: read from paper_config.json, '
                             'else $10,000)')
    parser.add_argument('--max-vig',    type=int, default=4,
                        help='Skip bet analysis if total cents > 100+max_vig (default 4)')
    parser.add_argument('--brier',      type=float, default=0.20,
                        help='Overall model Brier for Kelly base sizing (default 0.20)')
    args = parser.parse_args()

    # Resolve bankroll from paper_config.json if not explicitly passed
    if args.bankroll is None:
        cfg_path = os.path.join(BASE, 'paper_config.json')
        if os.path.exists(cfg_path):
            try:
                import json
                with open(cfg_path) as fh:
                    cfg = json.load(fh)
                args.bankroll = float(cfg.get('starting_bankroll', 10000.0))
            except Exception:
                args.bankroll = 10000.0
        else:
            args.bankroll = 10000.0

    print("Loading per-game data...", end=' ', flush=True)
    pg = load_per_game()
    print(f"{len(pg):,} rows loaded")

    if args.date:
        print(f"Computing as-of {args.date} (this may take ~30s)...")
        master_p, master_t = compute_car_at_cutoff(pg, args.date)
        pg_slice = pg.copy()
        pg_slice['_date'] = pd.to_datetime(pg_slice['date'], errors='coerce')
        pg_for_macro = pg_slice[
            pg_slice['_date'] < pd.to_datetime(args.date)
        ].drop(columns='_date')
        ts = compute_team_strength(master_t, pg_for_macro)
    else:
        master_p = pd.read_csv(PLAYERS_FILE, low_memory=False)
        master_t = pd.read_csv(TEAMS_FILE,   low_memory=False)
        ts = compute_team_strength(master_t, pg)

    if args.list_teams:
        recent = (ts.sort_values('Year', ascending=False)
                    .drop_duplicates('Team')
                    .sort_values(['League', 'Team']))
        print(f"\nAvailable teams ({len(recent)}):")
        for _, row in recent.iterrows():
            print(f"  [{row['League']:8s} {int(row['Year'])}]  {row['Team']}")
        return

    if not args.team1 or not args.team2 or args.bo is None:
        parser.error('--team1, --team2, and --bo are required (or use --list-teams)')

    t1 = find_team(ts, args.team1)
    t2 = find_team(ts, args.team2)

    if t1 is None:
        print(f"\nERROR: '{args.team1}' not found. Use --list-teams to see available names.")
        sys.exit(1)
    if t2 is None:
        print(f"\nERROR: '{args.team2}' not found. Use --list-teams to see available names.")
        sys.exit(1)

    # For roster identification: pre-cutoff per-game data if --date, else all
    if args.date:
        pg_for_roster = pg[pd.to_datetime(pg['date'], errors='coerce')
                           < pd.to_datetime(args.date)]
    else:
        pg_for_roster = pg

    s1 = get_starters(master_p, pg_for_roster, t1['Team'], int(t1['Year']))
    s2 = get_starters(master_p, pg_for_roster, t2['Team'], int(t2['Year']))

    # ── output ────────────────────────────────────────────────────────────────
    print(f"\n{'='*64}")
    print(f"  Bo{args.bo} Prediction")
    print(f"{'='*64}")
    print_team_block('Team 1', t1, s1)
    print_team_block('Team 2', t2, s2)

    delta = float(t1['Team_Strength']) - float(t2['Team_Strength'])
    beta_used = args.beta if args.beta is not None else get_beta(t1['League'], t2['League'])
    p1    = win_prob(delta, beta=beta_used)
    p2    = 1.0 - p1

    print(f"\nBo{args.bo} strength delta  : {delta:+.3f}")
    print(f"Beta used            : {beta_used:.3f}  "
          f"({'per-league' if args.beta is None else 'override'})")
    print(f"P({t1['Team']} wins) : {p1:.1%}")
    print(f"P({t2['Team']} wins) : {p2:.1%}")
    print(f"Favored              : {t1['Team'] if p1 >= 0.5 else t2['Team']}")

    all_flags = []
    for s in s1 + s2:
        f = confidence_flags(s)
        if f:
            all_flags.append(f"  {s['player']} ({s['pos']}): {', '.join(f)}")
    if all_flags:
        print("\nConfidence flags:")
        for line in all_flags:
            print(line)

    # ── betting analysis (if Polymarket prices given) ────────────────────────
    if args.price_t1 is not None and args.price_t2 is not None:
        from betting_engine import evaluate_bet

        # Validate cents
        if not (1 <= args.price_t1 <= 99) or not (1 <= args.price_t2 <= 99):
            print(f"\nERROR: prices must be 1-99 cents")
        else:
            total_cents = args.price_t1 + args.price_t2
            vig = total_cents - 100
            max_total = 100 + args.max_vig

            print(f"\n{'='*64}")
            print(f"  Betting analysis")
            print(f"  Polymarket: {args.price_t1}c / {args.price_t2}c   "
                  f"(vig {vig:+d}c, max {args.max_vig}c)")
            print(f"  Bankroll: ${args.bankroll:,.0f}")
            print(f"{'='*64}")

            if total_cents > max_total:
                print(f"\n  Vig too high ({vig}c > {args.max_vig}c). No bet recommended.")
            else:
                # Decimal odds = 100 / cents
                odds_t1 = 100.0 / args.price_t1
                odds_t2 = 100.0 / args.price_t2
                num_flags = sum(len(confidence_flags(s)) for s in s1 + s2)

                for label, p, odds, other in [(t1['Team'], p1, odds_t1, odds_t2),
                                               (t2['Team'], p2, odds_t2, odds_t1)]:
                    rec = evaluate_bet(
                        model_p=p, decimal_odds=odds, odds_other_side=other,
                        bankroll=args.bankroll,
                        league=t1['League'], bo=args.bo,
                        num_flags=num_flags, overall_brier=args.brier,
                    )
                    market_cents = round(100.0 / odds)
                    no_vig_cents = rec['p_market_no_vig'] * 100
                    if rec['should_bet']:
                        print(f"\n  >> BET on {label} at {market_cents}c "
                              f"(no-vig: {no_vig_cents:.1f}c)")
                        print(f"     Model: {p:.1%}  "
                              f"Edge: {rec['edge_pct']:.1%}  "
                              f"Stake: ${rec['stake']:.2f} "
                              f"({rec['stake_fraction']:.1%} of bankroll)")
                        if rec['cap_triggered']:
                            print(f"     [bankroll cap triggered — uncapped Kelly was higher]")
                        print(f"     Sizing: {rec['rationale']}")
                    else:
                        print(f"\n  -- No bet on {label} at {market_cents}c "
                              f"(edge {rec['edge_pct']:.1%} below floor)")

    if args.no_save:
        return

    # ── roster confirmation ───────────────────────────────────────────────────
    print(f"\n{'─'*64}")
    print("Verify the rosters above match the players who will actually start.")
    print("(Mid-week subs and last-minute changes won't be reflected.)")
    ans = input("Save this prediction? [y/N] ").strip().lower()
    if ans == 'y':
        save_prediction(t1['Team'], t2['Team'], args.bo, p1,
                        pred_date=args.date)
    else:
        print("Not saved.")


if __name__ == '__main__':
    main()
