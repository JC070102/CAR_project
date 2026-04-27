"""
calibrate_beta.py — Fit the optimal logistic scale parameter beta from
validation_results.csv.

The model converts a strength delta to a win probability via
    P(team1 wins) = 1 / (1 + exp(-beta * delta))

beta=0.5 is a guess. This script finds the beta that minimizes mean Brier
score on a backtest dataset — that's the value the data actually supports.

Outputs:
  - Optimal beta (point estimate + bootstrap 95% CI)
  - Brier improvement vs the current default
  - Calibration table at the new beta
  - Per-league and per-Bo beta fits (for diagnostics)
  - Holdout sanity check (fit on 80%, evaluate on 20%)
  - The exact line to paste into team_strength.py

Usage:
  python calibrate_beta.py
  python calibrate_beta.py --results validation_results.csv
  python calibrate_beta.py --metric loglik          # maximize log-likelihood instead of minimizing Brier
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

_HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(_HERE, 'validation_results.csv')

# Maps validation_results.csv raw league codes → display league names used in
# master_*_new_projected.csv. Mirrors build_new_master.LEAGUE_RENAME so we can
# group raw-LCS + raw-LTA-N as one display league ('LCS') for β fitting.
_RAW_TO_DISPLAY = {
    'LCKC':  'LCK CL',
    'LTA N': 'LCS',
    'LTA S': 'CBLOL',
}


def _display_league(raw_lg):
    return _RAW_TO_DISPLAY.get(raw_lg, raw_lg)


# ── core fitting ──────────────────────────────────────────────────────────────

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _brier_at_beta(beta, deltas, outcomes):
    """Mean Brier score across rows at a given beta. outcomes ∈ [0, 1]."""
    p = _sigmoid(beta * deltas)
    return float(np.mean((p - outcomes) ** 2))


def _neg_loglik_at_beta(beta, deltas, outcomes, eps=1e-9):
    """Negative Bernoulli log-likelihood. outcomes must be 0/1 binary."""
    p = np.clip(_sigmoid(beta * deltas), eps, 1 - eps)
    return -float(np.sum(outcomes * np.log(p) + (1 - outcomes) * np.log(1 - p)))


def fit_beta(deltas, outcomes, metric='brier', bounds=(0.05, 5.0)):
    """
    Find optimal beta. Returns (beta_hat, objective_value).

    metric:
      'brier'      — minimize binary Brier (operational; matches betting use)
      'soft_brier' — minimize soft Brier (diagnostic; outcomes are game-win ratios)
      'loglik'     — maximize Bernoulli log-likelihood (binary; standard logistic fit)
    """
    deltas   = np.asarray(deltas,   dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)

    if metric in ('brier', 'soft_brier'):
        objective = lambda b: _brier_at_beta(b, deltas, outcomes)
    elif metric == 'loglik':
        objective = lambda b: _neg_loglik_at_beta(b, deltas, outcomes)
    else:
        raise ValueError(f"Unknown metric: {metric}")

    res = minimize_scalar(objective, bounds=bounds, method='bounded',
                          options={'xatol': 1e-5})
    return float(res.x), float(res.fun)


def bootstrap_beta_ci(deltas, outcomes, metric='brier', n_boot=500, seed=42):
    """Bootstrap 95% CI on beta_hat."""
    rng = np.random.default_rng(seed)
    n = len(deltas)
    deltas   = np.asarray(deltas)
    outcomes = np.asarray(outcomes)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        b, _ = fit_beta(deltas[idx], outcomes[idx], metric=metric)
        boot.append(b)
    boot = np.array(boot)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


# ── reporting ─────────────────────────────────────────────────────────────────

def print_calibration_table(deltas, outcomes, beta, label='at fitted beta'):
    """Print a calibration table at a given beta."""
    p = _sigmoid(beta * deltas)
    df = pd.DataFrame({'p': p, 'y': outcomes})
    bins = [0.0, 0.40, 0.50, 0.60, 0.70, 0.80, 1.01]
    labels = ['<=40%', '41-50%', '51-60%', '61-70%', '71-80%', '>80%']
    df['_bin'] = pd.cut(df['p'], bins=bins, labels=labels, include_lowest=True)
    cal = df.groupby('_bin', observed=True).agg(
        n         =('p', 'count'),
        mean_pred =('p', 'mean'),
        actual    =('y', 'mean'),
    )
    print(f"\nCalibration table ({label}, beta={beta:.3f}):")
    print(f"  {'bin':8s} {'n':>4s} {'pred%':>7s} {'actual%':>8s}")
    for idx, row in cal.iterrows():
        if row['n'] == 0:
            continue
        print(f"  {str(idx):8s} {int(row['n']):>4d} "
              f"{row['mean_pred']:>7.1%} {row['actual']:>8.1%}")


def report(deltas, outcomes, metric='brier', current_beta=0.5,
           include_bootstrap=True, label=''):
    """Run a single fit + report."""
    n = len(deltas)
    if n == 0:
        print(f"  (no data for {label})")
        return None

    beta_hat, obj = fit_beta(deltas, outcomes, metric=metric)
    brier_at_default = _brier_at_beta(current_beta, deltas, outcomes)
    brier_at_fit     = _brier_at_beta(beta_hat,     deltas, outcomes)

    if include_bootstrap and n >= 30:
        lo, hi = bootstrap_beta_ci(deltas, outcomes, metric=metric)
        ci_str = f"  [95% CI {lo:.3f} – {hi:.3f}]"
    else:
        ci_str = ""

    print(f"  {label or 'overall':22s} n={n:4d}  beta={beta_hat:.3f}{ci_str}")
    print(f"    Brier @ beta=0.5 : {brier_at_default:.4f}")
    print(f"    Brier @ beta={beta_hat:.3f} : {brier_at_fit:.4f}  "
          f"(improvement: {brier_at_default - brier_at_fit:+.4f})")
    return beta_hat


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default=RESULTS_FILE,
                        help='Path to validation_results.csv')
    parser.add_argument('--metric',  default='brier',
                        choices=['brier', 'soft_brier', 'loglik'],
                        help='brier (binary, operational) | soft_brier (diagnostic) | loglik')
    parser.add_argument('--current-beta', type=float, default=0.5,
                        help='Current beta (for improvement comparison)')
    parser.add_argument('--no-bootstrap', action='store_true',
                        help='Skip bootstrap CI computation')
    parser.add_argument('--holdout-frac', type=float, default=0.20,
                        help='Fraction held out for sanity-check (default 0.20)')
    args = parser.parse_args()

    if not os.path.exists(args.results):
        print(f"ERROR: {args.results} not found.")
        print("Run validation_harness.py first.")
        sys.exit(1)

    df = pd.read_csv(args.results)
    print(f"Loaded {len(df)} validation rows from {os.path.basename(args.results)}")

    # Compute (delta, outcome) per row
    df['delta']   = df['team1_strength'] - df['team2_strength']
    df['outcome'] = (df['actual_winner'] == df['team1']).astype(int)

    deltas   = df['delta'].values
    outcomes = df['outcome'].values

    print(f"\n=== Optimal beta (fit on all data, metric={args.metric}) ===")
    beta_overall = report(deltas, outcomes, metric=args.metric,
                          current_beta=args.current_beta,
                          include_bootstrap=not args.no_bootstrap,
                          label='ALL')

    # Per-league fit (raw codes — useful for diagnostics)
    if 'league' in df.columns and df['league'].nunique() > 1:
        print(f"\n=== By raw league code (diagnostic) ===")
        for lg, grp in df.groupby('league'):
            report(grp['delta'].values, grp['outcome'].values,
                   metric=args.metric, current_beta=args.current_beta,
                   include_bootstrap=not args.no_bootstrap, label=lg)

        # Per-display-league fit (operational — what predict_series.py looks up)
        df['display_league'] = df['league'].map(_display_league)
        print(f"\n=== By display league (operational - paste these into team_strength.py) ===")
        per_league_betas = {}
        for dlg, grp in df.groupby('display_league'):
            b = report(grp['delta'].values, grp['outcome'].values,
                       metric=args.metric, current_beta=args.current_beta,
                       include_bootstrap=not args.no_bootstrap, label=dlg)
            if b is not None:
                per_league_betas[dlg] = round(b, 3)

        # Evaluate global Brier using per-league beta (post-hoc — no harness re-run needed)
        print(f"\n=== Per-league beta applied: overall Brier comparison ===")
        all_brier_global = _brier_at_beta(beta_overall, deltas, outcomes)
        # Compute per-row Brier with per-league beta
        per_row_brier = []
        for _, r in df.iterrows():
            b_lg = per_league_betas.get(r['display_league'], beta_overall)
            p = _sigmoid(b_lg * r['delta'])
            per_row_brier.append((p - r['outcome']) ** 2)
        all_brier_perlg = float(np.mean(per_row_brier))
        print(f"  Brier @ global beta={beta_overall:.3f}      : {all_brier_global:.4f}")
        print(f"  Brier @ per-league beta (above)      : {all_brier_perlg:.4f}  "
              f"(improvement over global: {all_brier_global - all_brier_perlg:+.4f})")
        print(f"  Brier @ flat beta=0.5 (uncalibrated) : "
              f"{_brier_at_beta(args.current_beta, deltas, outcomes):.4f}")

        print(f"\n=== Recommended team_strength.py config ===")
        print(f"  BETA = {beta_overall:.3f}   # global fallback")
        print(f"  BETA_PER_LEAGUE = {{")
        for k, v in sorted(per_league_betas.items()):
            print(f"      {k!r:10s}: {v},")
        print(f"  }}")

    # Per-Bo fit
    if 'bo_length' in df.columns and df['bo_length'].nunique() > 1:
        print(f"\n=== By Bo length ===")
        for bo, grp in df.groupby('bo_length'):
            report(grp['delta'].values, grp['outcome'].values,
                   metric=args.metric, current_beta=args.current_beta,
                   include_bootstrap=not args.no_bootstrap, label=f'Bo{bo}')

    # Holdout sanity check — WALK-FORWARD (train on earlier dates, test on later)
    # Walk-forward avoids the time-leakage that random splits implicitly allow.
    # No future data leaks into the training set.
    if args.holdout_frac > 0 and len(df) >= 50 and 'series_date' in df.columns:
        print(f"\n=== Walk-forward holdout ({int((1-args.holdout_frac)*100)}/{int(args.holdout_frac*100)} split by date) ===")
        df_sorted = df.sort_values('series_date').reset_index(drop=True)
        deltas_s   = df_sorted['delta'].values
        outcomes_s = df_sorted['outcome'].values
        cut = int(len(df_sorted) * (1 - args.holdout_frac))
        train_idx = np.arange(cut)
        test_idx  = np.arange(cut, len(df_sorted))

        train_dates = df_sorted['series_date'].iloc[train_idx]
        test_dates  = df_sorted['series_date'].iloc[test_idx]
        print(f"  Train: {len(train_idx)} rows, dates {train_dates.min()} -> {train_dates.max()}")
        print(f"  Test:  {len(test_idx)} rows, dates {test_dates.min()} -> {test_dates.max()}")

        # Sanity assertion: max train date < min test date (true walk-forward)
        if train_dates.max() >= test_dates.min():
            print(f"  WARNING: train/test dates overlap (boundary date appears in both)")

        b_train, _ = fit_beta(deltas_s[train_idx], outcomes_s[train_idx], metric=args.metric)
        brier_test  = _brier_at_beta(b_train, deltas_s[test_idx], outcomes_s[test_idx])
        brier_naive = _brier_at_beta(args.current_beta, deltas_s[test_idx], outcomes_s[test_idx])
        print(f"  Trained beta on training set: beta={b_train:.3f}")
        print(f"  Holdout Brier @ trained beta : {brier_test:.4f}")
        print(f"  Holdout Brier @ beta={args.current_beta:.2f}      : {brier_naive:.4f}")
        print(f"    Improvement on holdout: {brier_naive - brier_test:+.4f}")
    elif args.holdout_frac > 0 and 'series_date' not in df.columns:
        print(f"\n  (Skipping holdout: validation_results.csv missing 'series_date' column for walk-forward)")

    # Calibration table at fitted global beta
    print_calibration_table(deltas, outcomes, beta_overall, label='ALL data')

    # Brier Skill Score reporting (formal BSS framing)
    print(f"\n=== Brier Skill Score (BSS) summary ===")
    base_rate = float(np.mean(outcomes))
    uncertainty = base_rate * (1 - base_rate)
    print(f"  Base rate (team1 win rate):  {base_rate:.3f}")
    print(f"  Uncertainty (theoretical floor of any model): {uncertainty:.4f}")

    brier_global    = _brier_at_beta(beta_overall, deltas, outcomes)
    brier_uncalib   = _brier_at_beta(0.5, deltas, outcomes)
    bss_vs_naive   = 1.0 - brier_global / 0.25
    bss_vs_uncert  = 1.0 - brier_global / uncertainty if uncertainty > 0 else float('nan')
    bss_vs_uncalib = 1.0 - brier_global / brier_uncalib if brier_uncalib > 0 else float('nan')
    print(f"  BSS vs naive 0.25 (always 50/50): {bss_vs_naive:+.4f}")
    print(f"  BSS vs uncertainty term:          {bss_vs_uncert:+.4f}   (positive = better than always picking the base-rate side)")
    print(f"  BSS vs uncalibrated (beta=0.5):   {bss_vs_uncalib:+.4f}")
    if abs(brier_global - uncertainty) < 0.005:
        print(f"  NOTE: Brier ~= uncertainty term. Model is at theoretical floor; no further calibration headroom.")


if __name__ == '__main__':
    main()
