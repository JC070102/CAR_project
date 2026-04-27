"""
filter_per_game.py — Filter raw Oracle's Elixir per-game CSVs to the league set
the model supports.

Reproducible replacement for the ad-hoc filter that produced the original
*_per_game_filtered.csv files. Run this whenever you refresh OE data.

Usage:
    python filter_per_game.py                       # default paths
    python filter_per_game.py --in-dir DIR --out-dir DIR
    python filter_per_game.py --years 2024 2025 2026

Default input:  C:\\Users\\jaspe\\AppData\\Local\\Temp\\oe_extract\\
                {year}_LoL_esports_match_data_from_OraclesElixir(1?).csv
Default output: C:\\Users\\jaspe\\Documents\\CAR_project\\per_game\\
                {year}_per_game_filtered.csv

LEAGUES kept: LCK, LCKC (LCK CL), LCP, LEC, LCS / LTA N, CBLOL / LTA S,
              LFL, PRM (Prime League), LVP SL (LES — Spanish league).

LPL is NOT included because OE LPL data has 0% coverage on the timeline
fields (golddiffat10/15/20/25, xpdiffat*) the CAR formula needs.
"""
import argparse
import glob
import os

import pandas as pd

DEFAULT_IN_DIR  = r'C:\Users\jaspe\AppData\Local\Temp\oe_extract'
DEFAULT_OUT_DIR = r'C:\Users\jaspe\Documents\CAR_project\per_game'

# Leagues to include in the filtered per-game data.
INCLUDE_LEAGUES = {
    # Original major leagues (already in the model)
    'LCK', 'LCKC', 'LCP',
    'LEC', 'LCS',
    'LTA N', 'LTA S',         # 2025+ rebrands of LCS/CBLOL respectively
    'CBLOL',
    # NEW: European regional tier-3 (added April 2026)
    'LFL',                     # France — strongest EU regional
    'PRM',                     # Germany (Prime League)
    'LVP SL',                  # Spain (LES — Liga de Videojuegos Profesional)
}


def find_oe_csv(in_dir, year):
    """Find the OE source CSV for a year (handles (1) suffix variants)."""
    patterns = [
        os.path.join(in_dir, f'{year}_LoL_esports_match_data_from_OraclesElixir.csv'),
        os.path.join(in_dir, f'{year}_LoL_esports_match_data_from_OraclesElixir(1).csv'),
    ]
    for p in patterns:
        if os.path.exists(p):
            return p
    # Fallback: glob
    matches = glob.glob(os.path.join(in_dir, f'{year}_*OraclesElixir*.csv'))
    return matches[0] if matches else None


def filter_one_year(in_path, out_path):
    print(f"  Reading {os.path.basename(in_path)}...", end=' ', flush=True)
    df = pd.read_csv(in_path, low_memory=False)
    print(f"{len(df):,} raw rows", end=' -> ')

    filtered = df[df['league'].isin(INCLUDE_LEAGUES)].copy()
    print(f"{len(filtered):,} kept ({100*len(filtered)/len(df):.1f}%)")

    # League-by-league row count
    by_lg = filtered.groupby('league').size().sort_values(ascending=False)
    for lg, n in by_lg.items():
        print(f"      {lg:8s}: {n:>6d}")

    filtered.to_csv(out_path, index=False)
    print(f"    Wrote {out_path}")
    return len(filtered)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in-dir',  default=DEFAULT_IN_DIR)
    parser.add_argument('--out-dir', default=DEFAULT_OUT_DIR)
    parser.add_argument('--years',   nargs='+', type=int,
                        default=[2023, 2024, 2025, 2026])
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"INCLUDE_LEAGUES: {sorted(INCLUDE_LEAGUES)}")
    print(f"Source dir: {args.in_dir}")
    print(f"Output dir: {args.out_dir}\n")

    total = 0
    for year in args.years:
        src = find_oe_csv(args.in_dir, year)
        if not src:
            print(f"  Year {year}: source not found, skipping")
            continue
        dst = os.path.join(args.out_dir, f'{year}_per_game_filtered.csv')
        total += filter_one_year(src, dst)
        print()
    print(f"Total rows kept across all years: {total:,}")


if __name__ == '__main__':
    main()
