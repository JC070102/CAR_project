"""
evaluate_murphy.py — Murphy decomposition with tail-bin validation.

Brier = Reliability − Resolution + Uncertainty

Reliability  : avg squared distance between predicted prob and observed freq per bin
               (LOWER is better — measures calibration error)
Resolution   : avg squared distance between bin-mean outcome and overall base rate
               (HIGHER is better — measures discrimination ability — subtracted)
Uncertainty  : variance of outcomes themselves = base_rate * (1 - base_rate)
               (FIXED by the data, not the model)

Adds tail-bin validation: explicitly checks the 90%+ favorite bin and 10%-
underdog bin for sample-size and calibration error. If a tail bin has fewer
than 50 observations, calibration claims at extremes are flagged as untrustworthy.

Usage:
    pycar evaluate_murphy.py
    pycar evaluate_murphy.py --results validation_results.csv
    pycar evaluate_murphy.py --bins 10            # number of equal-frequency bins
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS = os.path.join(_HERE, 'validation_results.csv')

RAW_TO_DISPLAY = {'LCKC': 'LCK CL', 'LTA N': 'LCS', 'LTA S': 'CBLOL', 'LVP SL': 'LES'}

# Tail-bin thresholds for sample-size warnings
TAIL_BIN_LOWER = 0.10
TAIL_BIN_UPPER = 0.90
MIN_TAIL_BIN_N = 50


def murphy_decomposition(p, y, n_bins=10):
    """Compute Murphy decomposition. Returns dict with reliability/resolution/uncertainty/brier."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(p)
    if n == 0:
        return None

    base_rate = float(np.mean(y))
    uncertainty = base_rate * (1 - base_rate)

    # Quantile-based binning so each bin has ~equal n
    bin_edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    bin_edges[0] = -1e-9
    bin_edges[-1] = 1 + 1e-9
    bin_idx = np.digitize(p, bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    reliability = 0.0
    resolution  = 0.0
    bin_details = []
    for k in range(n_bins):
        mask = bin_idx == k
        n_k = int(mask.sum())
        if n_k == 0:
            continue
        p_hat_k = float(np.mean(p[mask]))
        o_bar_k = float(np.mean(y[mask]))
        weight = n_k / n
        reliability += weight * (p_hat_k - o_bar_k) ** 2
        resolution  += weight * (o_bar_k - base_rate) ** 2
        bin_details.append({
            'bin':    k + 1,
            'n':      n_k,
            'p_hat':  p_hat_k,
            'o_bar':  o_bar_k,
            'rel_contribution': weight * (p_hat_k - o_bar_k) ** 2,
        })

    brier_total = float(np.mean((p - y) ** 2))
    brier_check = reliability - resolution + uncertainty

    return {
        'n':           n,
        'base_rate':   base_rate,
        'reliability': reliability,
        'resolution':  resolution,
        'uncertainty': uncertainty,
        'brier_total': brier_total,
        'brier_check': brier_check,
        'bins':        bin_details,
    }


def tail_bin_check(p, y, lower=TAIL_BIN_LOWER, upper=TAIL_BIN_UPPER, min_n=MIN_TAIL_BIN_N):
    """Specifically validate 10%- and 90%+ bins. Returns dict with flags."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)

    low_mask = p <= lower
    high_mask = p >= upper

    out = {
        'low_bin':  {
            'threshold': lower,
            'n':         int(low_mask.sum()),
            'mean_pred': float(p[low_mask].mean()) if low_mask.any() else np.nan,
            'actual':    float(y[low_mask].mean()) if low_mask.any() else np.nan,
            'reliability_local': float(((p[low_mask].mean() - y[low_mask].mean()) ** 2)) if low_mask.any() else np.nan,
            'trustworthy': bool(low_mask.sum() >= min_n),
        },
        'high_bin': {
            'threshold': upper,
            'n':         int(high_mask.sum()),
            'mean_pred': float(p[high_mask].mean()) if high_mask.any() else np.nan,
            'actual':    float(y[high_mask].mean()) if high_mask.any() else np.nan,
            'reliability_local': float(((p[high_mask].mean() - y[high_mask].mean()) ** 2)) if high_mask.any() else np.nan,
            'trustworthy': bool(high_mask.sum() >= min_n),
        },
    }
    return out


def report(d, tail, label):
    print(f"\n=== {label}  (n={d['n']}, base_rate={d['base_rate']:.3f}) ===")
    print(f"  Reliability:  {d['reliability']:.4f}   (lower is better - calibration error)")
    print(f"  Resolution:   {d['resolution']:.4f}   (higher is better - discrimination)")
    print(f"  Uncertainty:  {d['uncertainty']:.4f}   (fixed by data)")
    print(f"  Brier total:  {d['brier_total']:.4f}   (reconstruction check: {d['brier_check']:.4f})")

    skill = 1 - d['brier_total'] / d['uncertainty'] if d['uncertainty'] > 0 else float('nan')
    bss_naive = 1 - d['brier_total'] / 0.25
    print(f"  BSS vs uncertainty: {skill:+.4f}")
    print(f"  BSS vs naive 0.25:  {bss_naive:+.4f}")

    if d['reliability'] < 0.005:
        print(f"  Calibration: essentially perfect (reliability < 0.005)")
    elif d['reliability'] < 0.015:
        print(f"  Calibration: good (reliability < 0.015 industry threshold)")
    else:
        print(f"  Calibration: needs improvement (reliability {d['reliability']:.4f}; consider isotonic/Platt)")

    # Tail bin check
    print(f"\n  Tail bin validation:")
    low = tail['low_bin']
    high = tail['high_bin']
    low_flag  = "" if low['trustworthy']  else f"  [!] n<{MIN_TAIL_BIN_N}, untrustworthy"
    high_flag = "" if high['trustworthy'] else f"  [!] n<{MIN_TAIL_BIN_N}, untrustworthy"
    if low['n'] > 0:
        print(f"    Underdog (p <= {low['threshold']:.2f}): n={low['n']}  pred {low['mean_pred']:.3f}  "
              f"actual {low['actual']:.3f}  local_rel {low['reliability_local']:.4f}{low_flag}")
    else:
        print(f"    Underdog (p <= {low['threshold']:.2f}): no observations")
    if high['n'] > 0:
        print(f"    Favorite (p >= {high['threshold']:.2f}): n={high['n']}  pred {high['mean_pred']:.3f}  "
              f"actual {high['actual']:.3f}  local_rel {high['reliability_local']:.4f}{high_flag}")
    else:
        print(f"    Favorite (p >= {high['threshold']:.2f}): no observations")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default=DEFAULT_RESULTS)
    parser.add_argument('--bins',    type=int, default=10)
    parser.add_argument('--per-league', action='store_true', default=True,
                        help='Report per-league decomposition (default: True)')
    args = parser.parse_args()

    if not os.path.exists(args.results):
        print(f"ERROR: {args.results} not found.")
        sys.exit(1)

    df = pd.read_csv(args.results)
    df = df.dropna(subset=['predicted_p_team1', 'actual_winner', 'team1', 'league'])
    df['display_league'] = df['league'].map(lambda x: RAW_TO_DISPLAY.get(x, x))
    df['outcome'] = (df['actual_winner'] == df['team1']).astype(int)

    print(f"Loaded {len(df)} predictions from {os.path.basename(args.results)}")

    # Overall
    d_overall = murphy_decomposition(df['predicted_p_team1'].values, df['outcome'].values, n_bins=args.bins)
    tail_overall = tail_bin_check(df['predicted_p_team1'].values, df['outcome'].values)
    report(d_overall, tail_overall, "OVERALL")

    if args.per_league:
        print("\n" + "=" * 70)
        print("PER LEAGUE")
        print("=" * 70)
        for lg in sorted(df['display_league'].unique()):
            sub = df[df['display_league'] == lg]
            if len(sub) < 30:
                continue
            n_bins_lg = min(args.bins, max(3, len(sub) // 20))
            d_lg = murphy_decomposition(sub['predicted_p_team1'].values, sub['outcome'].values,
                                         n_bins=n_bins_lg)
            tail_lg = tail_bin_check(sub['predicted_p_team1'].values, sub['outcome'].values)
            report(d_lg, tail_lg, lg)


if __name__ == '__main__':
    main()
