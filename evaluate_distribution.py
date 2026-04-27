"""
evaluate_distribution.py — Post-hoc distribution-shape Brier scoring.

For each historical series, takes the model's P(team1 wins series), inverts
to a per-game probability, builds the full outcome distribution (3-0, 3-1,
3-2, 2-3, 1-3, 0-3 for Bo5), and scores against the actual outcome.

Three metrics computed per series:
  binary_brier   — same as existing (predicted_p vs binary outcome)
  soft_brier     — same as existing (predicted_p vs game-win-ratio)
  multinomial_brier — sum across outcomes of (predicted_p_outcome - actual_outcome_indicator)^2
                      Penalizes wrong distribution SHAPE, not just average win prob.
                      A good prediction of "they're 70% but it'll be a 3-2 grinder" beats
                      a prediction of "they're 70% and it'll be 3-0".

Distribution-shape metrics are most useful for handicap and over/under-maps
markets where outcome shape (not just winner) drives payout.

Usage:
    python evaluate_distribution.py
    python evaluate_distribution.py --apply-per-league-beta
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from series_distribution import series_to_game_p, outcome_distribution
from team_strength import BETA_PER_LEAGUE, BETA, get_beta

RESULTS_FILE = os.path.join(_HERE, 'validation_results.csv')

_RAW_TO_DISPLAY = {
    'LCKC':  'LCK CL',
    'LTA N': 'LCS',
    'LTA S': 'CBLOL',
}


def _display_league(raw_lg):
    return _RAW_TO_DISPLAY.get(raw_lg, raw_lg)


def _multinomial_brier(p_team1, bo, actual_team1_wins, actual_team2_wins):
    """
    Brier across the full outcome distribution.
    P_pred(o) is from the i.i.d. game model.
    P_actual(o) is 1 for the realized outcome, 0 for all others.
    Brier = sum over o of (P_pred(o) - P_actual(o))^2.
    """
    p_game = series_to_game_p(p_team1, bo)
    dist = outcome_distribution(p_game, bo)
    score = 0.0
    for o in dist:
        is_actual = (o['team1_wins'] == actual_team1_wins
                     and o['team2_wins'] == actual_team2_wins)
        score += (o['p'] - (1.0 if is_actual else 0.0)) ** 2
    return score


def _expected_outcome_distribution(p_team1, bo):
    """Return a dict {('a-b'): probability} for diagnostics."""
    p_game = series_to_game_p(p_team1, bo)
    dist = outcome_distribution(p_game, bo)
    return {f"{o['team1_wins']}-{o['team2_wins']}": o['p'] for o in dist}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default=RESULTS_FILE)
    parser.add_argument('--apply-per-league-beta', action='store_true',
                        help='Recompute predicted_p_team1 using per-league beta '
                             'before scoring (otherwise use whatever was recorded)')
    args = parser.parse_args()

    df = pd.read_csv(args.results)
    print(f"Loaded {len(df)} series from {os.path.basename(args.results)}")

    if args.apply_per_league_beta:
        df['display_league'] = df['league'].map(_display_league)
        df['delta'] = df['team1_strength'] - df['team2_strength']
        df['beta_used'] = df['display_league'].map(BETA_PER_LEAGUE).fillna(BETA)
        df['p_team1'] = 1.0 / (1.0 + np.exp(-df['beta_used'] * df['delta']))
        print(f"Recomputed predictions with per-league beta (mean beta = {df['beta_used'].mean():.3f})")
    else:
        df['p_team1'] = df['predicted_p_team1']
        print(f"Using recorded predictions")

    # Score multinomial Brier per series
    print(f"\nComputing distribution-shape Brier...")
    multi = []
    for _, r in df.iterrows():
        try:
            m = _multinomial_brier(
                float(r['p_team1']),
                int(r['bo_length']),
                int(r['games_won_team1']),
                int(r['games_won_team2']),
            )
            multi.append(m)
        except Exception as e:
            multi.append(np.nan)
    df['multinomial_brier'] = multi

    # Recompute binary + soft Brier under whatever predictions we're using
    df['outcome'] = (df['actual_winner'] == df['team1']).astype(int)
    df['binary_b'] = (df['p_team1'] - df['outcome']) ** 2
    df['soft_outcome'] = df['games_won_team1'] / (df['games_won_team1'] + df['games_won_team2'])
    df['soft_b'] = (df['p_team1'] - df['soft_outcome']) ** 2

    # === Headline ===
    print(f"\n=== Three Brier metrics across all {len(df)} series ===")
    print(f"  Binary Brier        : {df['binary_b'].mean():.4f}   "
          f"(naive baseline = 0.25)")
    print(f"  Soft Brier          : {df['soft_b'].mean():.4f}   "
          f"(naive ~0.16 mixed Bo)")
    print(f"  Distribution Brier  : {df['multinomial_brier'].mean():.4f}   "
          f"(measures shape, not just avg)")

    # === By Bo length ===
    print(f"\n=== By Bo length ===")
    for bo, grp in df.groupby('bo_length'):
        # Naive distribution Brier baseline at p_game=0.5
        naive_dist = []
        for _, r in grp.iterrows():
            naive_dist.append(_multinomial_brier(0.5, int(r['bo_length']),
                                                  int(r['games_won_team1']),
                                                  int(r['games_won_team2'])))
        print(f"  Bo{bo} (n={len(grp):4d})  "
              f"binary {grp['binary_b'].mean():.4f}  "
              f"soft {grp['soft_b'].mean():.4f}  "
              f"dist {grp['multinomial_brier'].mean():.4f}  "
              f"(naive dist {np.mean(naive_dist):.4f})")

    # === By league ===
    df['display_league'] = df['league'].map(_display_league) if 'display_league' not in df.columns else df['display_league']
    print(f"\n=== By display league ===")
    for lg, grp in df.groupby('display_league'):
        if len(grp) < 20:
            continue
        print(f"  {lg:8s} (n={len(grp):4d})  "
              f"binary {grp['binary_b'].mean():.4f}  "
              f"soft {grp['soft_b'].mean():.4f}  "
              f"dist {grp['multinomial_brier'].mean():.4f}")

    # === Top under-confident shape predictions (where dist Brier is much worse than binary) ===
    print(f"\n=== Distribution-shape diagnostic: where shape signal would help ===")
    df['shape_gap'] = df['multinomial_brier'] - df['binary_b']
    print(f"  Mean shape gap: {df['shape_gap'].mean():.4f}  "
          f"(positive = distribution penalty exceeds binary penalty)")
    print(f"  Series where dist Brier > 2x binary Brier: "
          f"{((df['multinomial_brier'] > 2 * df['binary_b']) & (df['binary_b'] > 0.01)).sum()}")


if __name__ == '__main__':
    main()
