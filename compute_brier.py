"""
compute_brier.py — Score completed predictions from predictions_log.csv.

Usage:
    python compute_brier.py
    python compute_brier.py --log predictions_log.csv
    python compute_brier.py --pending

Log format (CSV):
    date, team1, team2, bo_length, predicted_p_team1, actual_winner, series_score

After each series completes, fill in:
  actual_winner — winning team name, exactly matching 'team1' or 'team2'
  series_score  — team1_wins-team2_wins  (e.g. '2-3' if team1 lost 2-3 in a Bo5)

Metrics
-------
Binary Brier  (primary):
    B = (predicted_p_team1 − outcome)²   where outcome = 1 if team1 won, else 0
    Naive baseline (always predict 50/50): B = 0.25.
    This is the standard metric — comparable to any published prediction model.

Soft Brier  (secondary, requires series_score):
    B_soft = (predicted_p_team1 − soft_outcome)²
    soft_outcome = games_won_team1 / total_games_played
    e.g. 3-2 DK win with KT=team1: soft_outcome = 2/5 = 0.40

    A model that predicted P(KT)=0.45 and KT won 2/5 games scores near 0.
    This rewards predictions where the strength estimate matched how competitive
    the series actually was, not just whether the correct team won.
    Naive soft Brier baseline for Bo5: mean of (0.5 − k/n)² across all possible
    outcomes, ≈ 0.06 — so don't compare soft Brier to 0.25.
"""
import argparse
import os
import sys

import pandas as pd
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(_HERE, 'predictions_log.csv')
LOG_COLS = ['date', 'team1', 'team2', 'bo_length',
            'predicted_p_team1', 'actual_winner', 'series_score']


# ── parsing helpers ───────────────────────────────────────────────────────────

def _binary_outcome(row):
    """1 if team1 won, 0 if team2 won, NaN if unrecognised."""
    aw = str(row.get('actual_winner', '')).strip()
    if not aw:
        return np.nan
    if aw == str(row['team1']).strip():
        return 1.0
    if aw == str(row['team2']).strip():
        return 0.0
    return np.nan  # actual_winner doesn't match either team name


def _parse_series_score(row):
    """
    Parse 'series_score' column (format: 'team1_wins-team2_wins', e.g. '2-3').
    Returns (games_won_team1, total_games) or (NaN, NaN) if unparseable.
    """
    raw = str(row.get('series_score', '')).strip()
    if not raw or raw in ('nan', ''):
        return np.nan, np.nan
    try:
        parts = raw.split('-')
        if len(parts) != 2:
            return np.nan, np.nan
        w1, w2 = int(parts[0]), int(parts[1])
        return float(w1), float(w1 + w2)
    except (ValueError, AttributeError):
        return np.nan, np.nan


def _soft_outcome(row):
    """games_won_team1 / total_games, or NaN if series_score is absent."""
    w1, total = _parse_series_score(row)
    if pd.isna(total) or total == 0:
        return np.nan
    return w1 / total


def _soft_brier_naive(bo):
    """
    Expected soft Brier for a 50/50 prediction on a Bo-N series.
    Enumerates all valid outcomes (winner takes ceil(N/2) games).
    """
    wins_needed = (bo + 1) // 2
    outcomes = []  # soft_outcome values for team1
    # team1 wins: ceil(bo/2) to ceil(bo/2), losing 0..floor(bo/2) games
    for losses in range(wins_needed):
        outcomes.append(wins_needed / (wins_needed + losses))
    # team2 wins: symmetric
    for losses in range(wins_needed):
        outcomes.append(losses / (wins_needed + losses))
    # Naive always predicts 0.5
    return float(np.mean([(0.5 - o) ** 2 for o in outcomes]))


# ── main reporting ────────────────────────────────────────────────────────────

def compute_brier(log_path=LOG_FILE, verbose=True):
    """Load the log, score completed rows, print summary. Returns scored DataFrame."""
    if not os.path.exists(log_path):
        print(f"No predictions log found at {log_path}")
        print("Run predict_series.py to start logging predictions.")
        return None

    df = pd.read_csv(log_path)

    # Tolerate logs written before series_score column existed
    if 'series_score' not in df.columns:
        df['series_score'] = ''

    df['binary_outcome'] = df.apply(_binary_outcome, axis=1)
    df['soft_outcome']   = df.apply(_soft_outcome,   axis=1)

    df['binary_brier'] = df.apply(
        lambda r: (float(r['predicted_p_team1']) - r['binary_outcome']) ** 2
        if not pd.isna(r['binary_outcome']) else np.nan,
        axis=1,
    )
    df['soft_brier'] = df.apply(
        lambda r: (float(r['predicted_p_team1']) - r['soft_outcome']) ** 2
        if not pd.isna(r['soft_outcome']) else np.nan,
        axis=1,
    )

    total   = len(df)
    scored  = df['binary_outcome'].notna().sum()
    pending = total - scored
    has_scores = df['soft_outcome'].notna().sum()

    if verbose:
        print(f"\n=== Prediction Log  ({total} total, {scored} scored, {pending} pending) ===")

    if scored == 0:
        if verbose:
            print("No completed predictions yet — fill in actual_winner after each series.")
        return df

    s = df[df['binary_outcome'].notna()].copy()

    # ── binary Brier ──────────────────────────────────────────────────────────
    b_mean  = s['binary_brier'].mean()
    base_rate = float(s['binary_outcome'].mean())
    uncertainty = base_rate * (1 - base_rate)
    bss_naive    = 1.0 - b_mean / 0.25
    bss_uncert   = 1.0 - b_mean / uncertainty if uncertainty > 0 else float('nan')

    if verbose:
        print(f"\n--- Binary Brier (primary) ---")
        print(f"  Score  : {b_mean:.4f}  (naive 50/50 baseline = 0.25, uncertainty floor = {uncertainty:.4f})")
        print(f"  BSS vs naive 0.25     : {bss_naive:+.4f}")
        print(f"  BSS vs uncertainty    : {bss_uncert:+.4f}  (positive = better than always picking base-rate side)")
        if abs(b_mean - uncertainty) < 0.005:
            print(f"  NOTE: Brier ~= uncertainty — model at theoretical floor; no calibration headroom.")

        if s['bo_length'].nunique() > 1:
            print("\n  By Bo length:")
            for bo, grp in s.groupby('bo_length'):
                print(f"    Bo{bo}:  {grp['binary_brier'].mean():.4f}  (n={len(grp)})")

        if len(s) >= 5:
            n = min(10, len(s))
            print(f"\n  Last {n}: {s.tail(n)['binary_brier'].mean():.4f}")

    # ── soft Brier ────────────────────────────────────────────────────────────
    ss = s[s['soft_brier'].notna()].copy()

    if verbose and len(ss) > 0:
        sb_mean = ss['soft_brier'].mean()

        # Naive soft Brier baseline — average across the Bo lengths in our sample
        naive_soft = ss.apply(
            lambda r: _soft_brier_naive(int(r['bo_length'])), axis=1
        ).mean()
        sb_skill = 1.0 - sb_mean / naive_soft if naive_soft > 0 else np.nan

        print(f"\n--- Soft Brier (secondary, n={len(ss)}) ---")
        print(f"  Score  : {sb_mean:.4f}  (naive baseline ~{naive_soft:.4f})")
        if not pd.isna(sb_skill):
            print(f"  Skill  : {sb_skill:+.3f}")
        print(f"  Measures: how well your strength estimate matched series competitiveness,")
        print(f"  not just win/loss. A 55% pick that goes 3-2 scores near 0.")

        if len(ss) >= 3:
            print("\n  Recent predictions (soft Brier per row):")
            display = ss[['date','team1','team2','bo_length',
                          'predicted_p_team1','series_score',
                          'soft_outcome','soft_brier']].tail(10)
            for _, r in display.iterrows():
                print(f"    {r['date']}  {r['team1']:20s} vs {r['team2']:20s}"
                      f"  Bo{int(r['bo_length'])}  "
                      f"pred={float(r['predicted_p_team1']):.0%}  "
                      f"score={r['series_score']}  "
                      f"soft={float(r['soft_outcome']):.2f}  "
                      f"B={float(r['soft_brier']):.4f}")

    # ── calibration (binary) ──────────────────────────────────────────────────
    if verbose:
        print(f"\n--- Calibration (binary, n={len(s)}) ---")
        bins   = [0.0, 0.40, 0.50, 0.60, 0.70, 0.80, 1.01]
        labels = ['≤40%', '41-50%', '51-60%', '61-70%', '71-80%', '>80%']
        s['_bin'] = pd.cut(s['predicted_p_team1'],
                           bins=bins, labels=labels, include_lowest=True)
        cal = s.groupby('_bin', observed=True).agg(
            n           =('binary_brier', 'count'),
            mean_pred   =('predicted_p_team1', 'mean'),
            actual_rate =('binary_outcome', 'mean'),
            brier       =('binary_brier', 'mean'),
        )
        print(f"  {'Bin':8s}  {'n':>4s}  {'Pred%':>7s}  {'Actual%':>8s}  {'Brier':>7s}")
        for idx, row in cal.iterrows():
            if row['n'] == 0:
                continue
            print(f"  {str(idx):8s}  {int(row['n']):>4d}  "
                  f"{row['mean_pred']:>7.1%}  {row['actual_rate']:>8.1%}  "
                  f"{row['brier']:>7.4f}")

    return df


# ── pending list ──────────────────────────────────────────────────────────────

def show_pending(log_path=LOG_FILE):
    """Print predictions still awaiting a result."""
    if not os.path.exists(log_path):
        print("Log is empty.")
        return
    df = pd.read_csv(log_path)
    if 'series_score' not in df.columns:
        df['series_score'] = ''

    pending = df[df['actual_winner'].isna() | (df['actual_winner'].astype(str).str.strip() == '')]
    if len(pending) == 0:
        print("No pending predictions.")
        return

    print(f"\n{len(pending)} prediction(s) awaiting result:")
    for _, r in pending.iterrows():
        print(f"  {r['date']}  Bo{r['bo_length']}  "
              f"{r['team1']} vs {r['team2']}  "
              f"(predicted {float(r['predicted_p_team1']):.0%} for {r['team1']})")
    print("\nFill in 'actual_winner' and 'series_score' columns in predictions_log.csv.")
    print("series_score format: team1_wins-team2_wins  (e.g. '2-3' if team1 lost Bo5 3-2)")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Compute Brier scores from predictions log.')
    parser.add_argument('--log',     default=LOG_FILE)
    parser.add_argument('--pending', action='store_true',
                        help='Show predictions still awaiting a result')
    args = parser.parse_args()

    if args.pending:
        show_pending(args.log)
    else:
        compute_brier(args.log)


if __name__ == '__main__':
    main()
