"""
pm_capture_results.py — Batch-fetch outcomes for paper bets that need them.

Scans paper_log.csv for bets where actual_winner is empty AND the market
has resolved. For each, queries Polymarket for the resolved outcome and
fills in the result, recomputing CLV / payout / profit.

Cron-friendly. Idempotent. Only updates rows where outcome is currently empty.

Usage:
    python pm_capture_results.py
    python pm_capture_results.py --dry-run
    python pm_capture_results.py --bet-id 5
"""
import argparse
import os
import sys
import time

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from polymarket_fetcher import find_lol_markets, get_current_price, match_team
from pm_capture_closes import find_market_for_bet  # reuse the same matcher

LOG_FILE = os.path.join(_HERE, 'paper_log.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--bet-id', type=int, default=None)
    args = parser.parse_args()

    if not os.path.exists(LOG_FILE):
        print(f"No paper log found at {LOG_FILE}")
        sys.exit(0)

    df = pd.read_csv(LOG_FILE, dtype=str).fillna('')

    needs_result = df['actual_winner'].astype(str).str.strip() == ''
    if args.bet_id is not None:
        needs_result &= (pd.to_numeric(df['bet_id'], errors='coerce') == args.bet_id)
    pending = df[needs_result].copy()

    if len(pending) == 0:
        print("No bets pending result capture.")
        return

    print(f"Found {len(pending)} bet(s) needing results.")

    market_cache = {}
    updated = 0
    not_found = 0

    for idx, row in pending.iterrows():
        bid = row['bet_id']
        m = find_market_for_bet(row, market_cache)
        if not m:
            print(f"  [bet #{bid}] no market found — skipping")
            not_found += 1
            continue

        # Use current outcome_prices to detect resolution.
        # Resolved markets have prices very close to (1, 0) or (0, 1).
        prices = m.get('outcome_prices') or [None, None]
        if not prices[0] or not prices[1]:
            print(f"  [bet #{bid}] market {m['condition_id'][:18]}... has no prices yet")
            not_found += 1
            continue

        p1, p2 = float(prices[0]), float(prices[1])
        # Resolution heuristic: one side >= 0.99 AND other side <= 0.01
        if max(p1, p2) < 0.99 or min(p1, p2) > 0.01:
            print(f"  [bet #{bid}] market {m['condition_id'][:18]}... not yet resolved "
                  f"(prices {p1:.3f}/{p2:.3f})")
            not_found += 1
            continue

        # Determine winner. Polymarket market team1 (m['team1']) is its outcome[0]
        market_team1_won = (p1 > p2)
        # Map back to the user's team1
        from polymarket_fetcher import _normalize
        is_market_t1_user_t1 = _normalize(m['team1']) == _normalize(row['team1']) or \
                               match_team(str(row['team1']), [m['team1']], threshold=0.7) == m['team1']
        if is_market_t1_user_t1:
            user_team1_won = market_team1_won
        else:
            user_team1_won = not market_team1_won

        winner = row['team1'] if user_team1_won else row['team2']
        bet_won = (row['side_bet'] == 'team1' and user_team1_won) or \
                  (row['side_bet'] == 'team2' and not user_team1_won)

        try:
            stake = float(row['stake'])
            odds  = float(row['decimal_odds_taken'])
        except Exception:
            print(f"  [bet #{bid}] stake/odds malformed, skipping")
            not_found += 1
            continue

        payout = round(stake * odds, 2) if bet_won else 0.0
        profit = round(payout - stake, 2)

        # CLV (cents) = close_price_of_bet_side - bet_price_of_bet_side
        clv_cents = ''
        clv_pct   = ''
        try:
            if row['close_t1_cents'] and row['close_t2_cents']:
                bet_cents = int(row['bet_t1_cents']) if row['side_bet'] == 'team1' \
                            else int(row['bet_t2_cents'])
                close_cents = int(row['close_t1_cents']) if row['side_bet'] == 'team1' \
                              else int(row['close_t2_cents'])
                clv_cents = close_cents - bet_cents
                clv_pct = round(clv_cents / bet_cents, 4) if bet_cents > 0 else 0.0
        except Exception:
            pass

        print(f"  [bet #{bid}] {row['team1']} vs {row['team2']}: "
              f"winner={winner}, bet {'WON' if bet_won else 'LOST'}, "
              f"profit ${profit:+.2f}, CLV {clv_cents}c")

        if not args.dry_run:
            df.loc[idx, 'actual_winner'] = winner
            df.loc[idx, 'payout']        = str(payout)
            df.loc[idx, 'profit']        = str(profit)
            df.loc[idx, 'clv_cents']     = str(clv_cents)
            df.loc[idx, 'clv_pct']       = str(clv_pct)
            updated += 1

        time.sleep(0.5)

    if not args.dry_run and updated > 0:
        df.to_csv(LOG_FILE, index=False)
        print(f"\nUpdated {updated} row(s) in {LOG_FILE}")
    elif args.dry_run:
        print(f"\n[DRY RUN] Would have updated {len(pending) - not_found} row(s).")
    if not_found:
        print(f"{not_found} bet(s) not yet matchable.")


if __name__ == '__main__':
    main()
