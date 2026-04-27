"""
log_result.py — Record the result of a completed series.

Finds the most recent unresolved prediction in predictions_log.csv and
fills in the winner and series score. If multiple predictions are pending,
shows them and asks which one to update.

Usage:
    python log_result.py --winner "Shopify Rebellion" --score "2-3"
    python log_result.py --winner "T1" --score "3-1"
"""
import argparse
import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(_HERE, 'predictions_log.csv')


def load_log():
    if not os.path.exists(LOG_FILE):
        print("No predictions log found. Make a prediction first with predict_series.py.")
        sys.exit(1)
    df = pd.read_csv(LOG_FILE, dtype=str).fillna('')
    if 'series_score' not in df.columns:
        df['series_score'] = ''
    return df


def save_log(df):
    df.to_csv(LOG_FILE, index=False)


def find_pending(df):
    return df[df['actual_winner'].str.strip() == ''].copy()


def main():
    parser = argparse.ArgumentParser(description='Log the result of a completed series.')
    parser.add_argument('--winner', required=True,
                        help='Winning team name (must match team1 or team2 exactly)')
    parser.add_argument('--score',  required=True,
                        help='Series score from team1 perspective: team1_wins-team2_wins  '
                             '(e.g. "2-3" if team1 lost; "3-1" if team1 won)')
    args = parser.parse_args()

    df = load_log()
    pending = find_pending(df)

    if len(pending) == 0:
        print("No pending predictions to update.")
        sys.exit(0)

    # Validate score format
    try:
        parts = args.score.split('-')
        assert len(parts) == 2
        int(parts[0]); int(parts[1])
    except Exception:
        print(f"ERROR: --score must be in format 'W1-W2', e.g. '2-3' or '3-1'. Got: '{args.score}'")
        sys.exit(1)

    # Pick which pending row to update
    if len(pending) == 1:
        idx = pending.index[0]
        row = pending.iloc[0]
        print(f"Found 1 pending prediction:")
        print(f"  {row['date']}  Bo{row['bo_length']}  {row['team1']} vs {row['team2']}")
    else:
        print(f"Found {len(pending)} pending predictions:")
        for i, (idx_val, row) in enumerate(pending.iterrows()):
            print(f"  [{i+1}]  {row['date']}  Bo{row['bo_length']}  "
                  f"{row['team1']} vs {row['team2']}")
        choice = input(f"Which one to update? [1-{len(pending)}]: ").strip()
        try:
            chosen = int(choice) - 1
            assert 0 <= chosen < len(pending)
        except Exception:
            print("Invalid choice. Nothing updated.")
            sys.exit(1)
        idx = pending.index[chosen]
        row = pending.iloc[chosen]

    # Validate that winner matches one of the two teams
    t1 = str(row['team1']).strip()
    t2 = str(row['team2']).strip()
    winner = args.winner.strip()

    if winner.lower() == t1.lower():
        winner = t1   # normalise to exact stored name
    elif winner.lower() == t2.lower():
        winner = t2
    else:
        print(f"ERROR: '{winner}' doesn't match either team in this prediction.")
        print(f"  team1: '{t1}'")
        print(f"  team2: '{t2}'")
        print("Copy the name exactly as shown above.")
        sys.exit(1)

    # Validate score is consistent with declared winner
    w1, w2 = int(parts[0]), int(parts[1])
    if winner == t1 and w1 <= w2:
        print(f"WARNING: score '{args.score}' has team1 ({t1}) winning fewer games, "
              f"but winner is also team1. Double-check your score direction.")
        print("  Score format is always team1_wins-team2_wins.")
        confirm = input("Proceed anyway? [y/N]: ").strip().lower()
        if confirm != 'y':
            sys.exit(0)
    if winner == t2 and w2 <= w1:
        print(f"WARNING: score '{args.score}' has team2 ({t2}) winning fewer games, "
              f"but winner is team2. Double-check your score direction.")
        print("  Score format is always team1_wins-team2_wins.")
        confirm = input("Proceed anyway? [y/N]: ").strip().lower()
        if confirm != 'y':
            sys.exit(0)

    # Write result
    df.at[idx, 'actual_winner'] = winner
    df.at[idx, 'series_score']  = args.score
    save_log(df)

    print(f"\nLogged: {t1} vs {t2}  ->  {winner} wins  ({args.score})")
    print(f"Run compute_brier.py to see updated scores.")


if __name__ == '__main__':
    main()
