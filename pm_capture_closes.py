"""
pm_capture_closes.py — Batch-fetch closing prices for paper bets that need them.

Scans paper_log.csv for bets where close_t1_cents is empty AND the market
has resolved (i.e., we're past the match). For each, queries Polymarket
for the closing-line price snapshot and updates the row.

Cron-friendly: runs through all pending bets, skips silently if Polymarket
doesn't have data yet. Idempotent (re-running won't double-update).

Usage:
    python pm_capture_closes.py
    python pm_capture_closes.py --dry-run     # show what would be updated, don't write
    python pm_capture_closes.py --bet-id 5    # only update one specific bet
"""
import argparse
import os
import sys
import time

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from polymarket_fetcher import find_lol_markets, get_closing_price, match_team

LOG_FILE = os.path.join(_HERE, 'paper_log.csv')


def find_market_for_bet(row, market_cache=None):
    """
    Find the Polymarket market matching this paper bet.

    Looks up markets in a window around the bet's match_date, fuzzy-matches
    team names, and returns the matching market dict (or None).
    """
    from datetime import date, datetime, timedelta

    # Determine search window
    md = row.get('match_date') or row.get('prediction_date')
    if not md:
        return None
    try:
        center = datetime.fromisoformat(str(md).split('T')[0]).date()
    except Exception:
        return None
    start = (center - timedelta(days=3)).isoformat()
    end   = (center + timedelta(days=14)).isoformat()

    # Use cache to avoid re-fetching
    cache_key = (start, end)
    if market_cache is not None and cache_key in market_cache:
        markets = market_cache[cache_key]
    else:
        markets = find_lol_markets(start_date=start, end_date=end)
        if market_cache is not None:
            market_cache[cache_key] = markets

    if not markets:
        return None

    pm_team_pool = list({m['team1'] for m in markets} | {m['team2'] for m in markets})
    t1 = match_team(str(row['team1']), pm_team_pool)
    t2 = match_team(str(row['team2']), pm_team_pool)

    if not t1 or not t2:
        return None

    target_bo = int(row.get('bo') or 0) or None
    for m in markets:
        same_pair = (
            (m['team1'] == t1 and m['team2'] == t2) or
            (m['team1'] == t2 and m['team2'] == t1)
        )
        if not same_pair:
            continue
        if target_bo and m['bo'] != target_bo:
            continue
        return m

    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--bet-id', type=int, default=None,
                        help='Only update one specific bet')
    args = parser.parse_args()

    if not os.path.exists(LOG_FILE):
        print(f"No paper log found at {LOG_FILE}")
        sys.exit(0)

    df = pd.read_csv(LOG_FILE, dtype=str).fillna('')

    # Identify bets that need close prices
    needs_close = df['close_t1_cents'].astype(str).str.strip() == ''
    if args.bet_id is not None:
        needs_close &= (pd.to_numeric(df['bet_id'], errors='coerce') == args.bet_id)
    pending = df[needs_close].copy()

    if len(pending) == 0:
        print("No bets pending close-price capture.")
        return

    print(f"Found {len(pending)} bet(s) needing close prices.")

    market_cache = {}
    updated = 0
    not_found = 0

    for idx, row in pending.iterrows():
        bid = row['bet_id']
        m = find_market_for_bet(row, market_cache)
        if not m:
            print(f"  [bet #{bid}] no Polymarket market found "
                  f"({row['team1']} vs {row['team2']}) — skipping")
            not_found += 1
            continue

        close = get_closing_price(m['condition_id'])
        if not close:
            print(f"  [bet #{bid}] market found but closing price unavailable yet")
            not_found += 1
            continue

        # Determine which side is our team1
        flip = (m['team1'] != close['team1']) ^ (str(row['team1']).lower() in close['team1'].lower())
        # Simpler: just compare normalized names
        flip = match_team(str(row['team1']), [close['team1'], close['team2']]) == close['team2']

        c1 = round(close['close_price_t1'] * 100) if not flip else round(close['close_price_t2'] * 100)
        c2 = round(close['close_price_t2'] * 100) if not flip else round(close['close_price_t1'] * 100)

        print(f"  [bet #{bid}] {row['team1']} vs {row['team2']}: "
              f"close {c1}c / {c2}c (snapshot ts {close['snapshot_timestamp']})")

        if not args.dry_run:
            from datetime import datetime as _dt
            df.loc[idx, 'close_t1_cents'] = str(c1)
            df.loc[idx, 'close_t2_cents'] = str(c2)
            df.loc[idx, 'close_iso']      = _dt.utcfromtimestamp(close['snapshot_timestamp']).isoformat()
            updated += 1

        time.sleep(0.5)  # gentle rate limiting

    if not args.dry_run and updated > 0:
        df.to_csv(LOG_FILE, index=False)
        print(f"\nUpdated {updated} row(s) in {LOG_FILE}")
    elif args.dry_run:
        print(f"\n[DRY RUN] Would have updated {len(pending) - not_found} row(s).")
    if not_found:
        print(f"{not_found} bet(s) not yet matchable (market not closed or not found).")


if __name__ == '__main__':
    main()
