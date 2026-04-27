"""
grid_search_weights.py — Grid-search CAR / Macro weight and beta jointly,
on the component-rich validation_results.csv.

The harness records team1_z_proj_war and team1_macro_score (and same for team2)
separately. That means we can recompute strength_delta for ANY weighting
without re-running the harness:

    strength_delta = w_car * (z_proj_war_t1 - z_proj_war_t2)
                   + w_macro * (macro_score_t1 - macro_score_t2)

For each weight ratio in the grid, refit the optimal beta (per-league or global)
and report the resulting Brier. Find the (w_car, beta) combination that
minimizes Brier — that's the empirically best calibration of the model.

NOTE: macro half-life cannot be grid-searched from validation_results because
the recorded macro_score was computed at a single fixed half-life. Tuning
half-life requires re-running the harness with different MACRO_HALF_LIFE values.
That's a separate experiment.

Usage:
    python grid_search_weights.py                      # global w_car + global beta
    python grid_search_weights.py --per-league         # global w_car, per-league beta
    python grid_search_weights.py --per-league-weights # per-league w_car AND beta
    python grid_search_weights.py --step 0.025         # finer grid
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

_HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(_HERE, 'validation_results.csv')

_RAW_TO_DISPLAY = {'LCKC': 'LCK CL', 'LTA N': 'LCS', 'LTA S': 'CBLOL'}
def _display_league(raw): return _RAW_TO_DISPLAY.get(raw, raw)


# ── core math ─────────────────────────────────────────────────────────────────

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _brier(beta, deltas, outcomes):
    p = _sigmoid(beta * deltas)
    return float(np.mean((p - outcomes) ** 2))


def _fit_beta(deltas, outcomes, bounds=(0.05, 5.0)):
    """Find beta minimizing Brier. Returns (beta_hat, brier)."""
    deltas = np.asarray(deltas, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    if len(deltas) < 5:
        return (np.nan, np.nan)
    res = minimize_scalar(lambda b: _brier(b, deltas, outcomes),
                          bounds=bounds, method='bounded',
                          options={'xatol': 1e-5})
    return (float(res.x), float(res.fun))


def _compute_delta(df, w_car):
    """Return strength_delta series for given CAR weight (macro = 1 - w_car)."""
    w_macro = 1.0 - w_car
    z_diff = df['team1_z_proj_war'] - df['team2_z_proj_war']
    m_diff = df['team1_macro_score'] - df['team2_macro_score']
    return (w_car * z_diff + w_macro * m_diff).values


# ── grid search ───────────────────────────────────────────────────────────────

def grid_global(df, step=0.05):
    """Find best (w_car, beta) globally. Returns DataFrame of (w_car, beta, brier)."""
    weights = np.round(np.arange(0.0, 1.0001, step), 4)
    rows = []
    outcomes = df['outcome'].values
    for w in weights:
        deltas = _compute_delta(df, w)
        beta, brier = _fit_beta(deltas, outcomes)
        rows.append({'w_car': w, 'w_macro': round(1.0 - w, 4),
                     'beta': beta, 'brier': brier})
    return pd.DataFrame(rows)


def grid_per_league_beta(df, step=0.05):
    """
    Global w_car, per-league beta.
    For each weight, fit beta separately per league, then compute
    overall Brier using each row's league-specific beta.
    """
    weights = np.round(np.arange(0.0, 1.0001, step), 4)
    outcomes = df['outcome'].values
    leagues = df['display_league'].unique()
    rows = []
    for w in weights:
        deltas = _compute_delta(df, w)
        per_league_beta = {}
        for lg in leagues:
            mask = (df['display_league'] == lg).values
            b, _ = _fit_beta(deltas[mask], outcomes[mask])
            per_league_beta[lg] = b if not np.isnan(b) else np.nan
        # Compute Brier with per-league beta
        per_row_p = []
        for i, row in df.reset_index(drop=True).iterrows():
            b = per_league_beta.get(row['display_league'], np.nan)
            if np.isnan(b):
                per_row_p.append(0.5)
            else:
                per_row_p.append(_sigmoid(b * deltas[i]))
        per_row_p = np.array(per_row_p)
        brier = float(np.mean((per_row_p - outcomes) ** 2))
        rows.append({'w_car': w, 'w_macro': round(1.0 - w, 4),
                     'brier': brier, 'per_league_beta': per_league_beta})
    return pd.DataFrame(rows)


def grid_per_league_weights(df, step=0.05):
    """Per-league w_car AND per-league beta (most flexible, may overfit small leagues)."""
    weights = np.round(np.arange(0.0, 1.0001, step), 4)
    outcomes = df['outcome'].values
    leagues = df['display_league'].unique()
    out = {}
    for lg in leagues:
        mask = df['display_league'] == lg
        sub = df[mask]
        if len(sub) < 30:
            out[lg] = {'w_car': None, 'beta': None, 'brier': None,
                       'note': f'n={len(sub)} too small'}
            continue
        sub_outcomes = sub['outcome'].values
        best = None
        for w in weights:
            deltas = _compute_delta(sub, w)
            b, br = _fit_beta(deltas, sub_outcomes)
            if best is None or br < best['brier']:
                best = {'w_car': w, 'beta': b, 'brier': br, 'n': len(sub)}
        out[lg] = best
    return out


# ── reporting ─────────────────────────────────────────────────────────────────

def report_global(grid_df, current_w_car=0.666, current_beta=None):
    print(f"=== Global w_car + global beta ===")
    best_idx = grid_df['brier'].idxmin()
    best = grid_df.iloc[best_idx]
    print(f"  Best: w_car={best['w_car']:.3f}  beta={best['beta']:.3f}  "
          f"Brier={best['brier']:.4f}")

    cur = grid_df[np.isclose(grid_df['w_car'], current_w_car, atol=0.025)]
    if len(cur):
        c = cur.iloc[0]
        print(f"  Current (w_car={current_w_car}): beta={c['beta']:.3f}  "
              f"Brier={c['brier']:.4f}  (delta {best['brier']-c['brier']:+.4f})")

    print(f"\n  Brier curve (every other row):")
    for _, r in grid_df.iloc[::2].iterrows():
        marker = " <- best" if r.name == best_idx else ""
        print(f"    w_car={r['w_car']:.2f}  beta={r['beta']:.3f}  "
              f"Brier={r['brier']:.4f}{marker}")
    return best


def report_per_league_beta(grid_df, current_w_car=0.666):
    print(f"\n=== Global w_car + per-league beta ===")
    best_idx = grid_df['brier'].idxmin()
    best = grid_df.iloc[best_idx]
    print(f"  Best: w_car={best['w_car']:.3f}  Brier={best['brier']:.4f}")
    print(f"  Per-league beta at best w_car:")
    for lg, b in sorted(best['per_league_beta'].items()):
        print(f"    {lg:10s}: beta={b:.3f}" if not np.isnan(b)
              else f"    {lg:10s}: insufficient data")

    cur = grid_df[np.isclose(grid_df['w_car'], current_w_car, atol=0.025)]
    if len(cur):
        print(f"\n  At current w_car={current_w_car}: Brier={cur.iloc[0]['brier']:.4f}  "
              f"(delta {best['brier']-cur.iloc[0]['brier']:+.4f})")

    print(f"\n  Brier curve (every other row):")
    for _, r in grid_df.iloc[::2].iterrows():
        marker = " <- best" if r.name == best_idx else ""
        print(f"    w_car={r['w_car']:.2f}  Brier={r['brier']:.4f}{marker}")
    return best


def report_per_league_weights(per_league_results):
    print(f"\n=== Per-league w_car AND per-league beta ===")
    for lg in sorted(per_league_results.keys()):
        r = per_league_results[lg]
        if r.get('w_car') is None:
            print(f"  {lg:10s}: {r['note']}")
        else:
            print(f"  {lg:10s}: w_car={r['w_car']:.2f}  beta={r['beta']:.3f}  "
                  f"Brier={r['brier']:.4f}  (n={r['n']})")
    print(f"\n  Recommended config (paste into team_strength.py if you want per-league weights):")
    print(f"  WEIGHTS_PER_LEAGUE = {{")
    for lg, r in sorted(per_league_results.items()):
        if r.get('w_car') is not None:
            print(f"      {lg!r:10s}: ({r['w_car']}, {round(1-r['w_car'], 3)}),")
    print(f"  }}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default=RESULTS_FILE)
    parser.add_argument('--step', type=float, default=0.05)
    parser.add_argument('--per-league',         action='store_true',
                        help='Report per-league beta at each w_car (recommended)')
    parser.add_argument('--per-league-weights', action='store_true',
                        help='Find per-league w_car AND per-league beta (may overfit)')
    args = parser.parse_args()

    df = pd.read_csv(args.results)

    # Verify components are present (new schema)
    required = ['team1_z_proj_war', 'team1_macro_score',
                'team2_z_proj_war', 'team2_macro_score']
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"ERROR: validation_results.csv is missing component columns {missing}.")
        print(f"This script requires the new schema. Re-run validation_harness.py.")
        sys.exit(1)

    # Drop rows with missing components (failed predictions, malformed rows)
    before = len(df)
    df = df.dropna(subset=required + ['actual_winner', 'team1', 'predicted_p_team1']).copy()
    if len(df) < before:
        print(f"(Dropped {before - len(df)} rows with missing components)")

    df['outcome'] = (df['actual_winner'] == df['team1']).astype(int)
    df['display_league'] = df['league'].map(_display_league)

    print(f"Loaded {len(df)} validation rows")
    print(f"Leagues: {sorted(df['display_league'].unique())}")
    print(f"Grid step: {args.step}\n")

    # 1. Global
    g = grid_global(df, step=args.step)
    best_global = report_global(g)

    # 2. Per-league beta (recommended default)
    if args.per_league or args.per_league_weights:
        gpl = grid_per_league_beta(df, step=args.step)
        report_per_league_beta(gpl)

    # 3. Per-league weights (most flexible)
    if args.per_league_weights:
        plw = grid_per_league_weights(df, step=args.step)
        report_per_league_weights(plw)


if __name__ == '__main__':
    main()
