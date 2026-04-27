"""
pm_quote.py — Look up current Polymarket prices for a LoL match.

Usage:
    python pm_quote.py --team1 "T1" --team2 "Gen.G"
    python pm_quote.py --team1 "T1" --team2 "Gen.G" --bo 5

Output: shows current prices in cents from team1's perspective, plus
no-vig probabilities and the conditionId for follow-up queries.

Searches Polymarket's recent LoL markets for a matching team-pair, prefers
exact match on Bo length when provided.
"""
import argparse
import os
import sys
from datetime import date, timedelta

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from polymarket_fetcher import find_lol_markets, get_current_price, match_team


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--team1', required=True)
    parser.add_argument('--team2', required=True)
    parser.add_argument('--bo',    type=int, choices=[1, 3, 5], default=None,
                        help='Filter to a specific Bo length')
    parser.add_argument('--lookback-days', type=int, default=14,
                        help='Search Polymarket markets within last N days (default 14)')
    args = parser.parse_args()

    end   = date.today() + timedelta(days=14)   # include upcoming
    start = date.today() - timedelta(days=args.lookback_days)

    print(f"Searching Polymarket LoL markets {start} -> {end}...")
    markets = find_lol_markets(start_date=start.isoformat(), end_date=end.isoformat())
    print(f"  Found {len(markets)} LoL match-markets in window")

    # Filter to candidate matches involving the two teams
    pm_team_list = list({m['team1'] for m in markets} | {m['team2'] for m in markets})
    t1_match = match_team(args.team1, pm_team_list)
    t2_match = match_team(args.team2, pm_team_list)

    if not t1_match:
        print(f"  WARN: '{args.team1}' didn't match any Polymarket team name in window")
    if not t2_match:
        print(f"  WARN: '{args.team2}' didn't match any Polymarket team name in window")

    candidates = []
    for m in markets:
        teams_match = (
            (m['team1'] == t1_match and m['team2'] == t2_match) or
            (m['team1'] == t2_match and m['team2'] == t1_match)
        )
        if not teams_match:
            continue
        if args.bo and m['bo'] != args.bo:
            continue
        candidates.append(m)

    if not candidates:
        print(f"\nNo Polymarket market found for {args.team1} vs {args.team2}"
              f"{f' Bo{args.bo}' if args.bo else ''}.")
        sys.exit(1)

    if len(candidates) > 1:
        print(f"\nFound {len(candidates)} matching markets:")
        for i, m in enumerate(candidates):
            print(f"  [{i+1}] {m['event_title']}  end={m['end_date']}  "
                  f"vol=${float(m['volume'] or 0):,.0f}")
        print()
        print(f"Showing all (use the conditionId you want for further queries):")
    else:
        print()

    for m in candidates:
        # Decide which side is "team1" from the user's perspective
        flip = (m['team1'] == t2_match)  # market team1 is actually our team2
        prices = m['outcome_prices'] or [None, None]
        if flip:
            user_t1_price = prices[1] if prices[1] is not None else None
            user_t2_price = prices[0] if prices[0] is not None else None
        else:
            user_t1_price = prices[0] if prices[0] is not None else None
            user_t2_price = prices[1] if prices[1] is not None else None

        if user_t1_price is None or user_t2_price is None:
            print(f"  Market {m['event_title']}: prices unavailable")
            continue

        c1 = round(user_t1_price * 100)
        c2 = round(user_t2_price * 100)
        total = user_t1_price + user_t2_price
        nv1 = (user_t1_price / total) if total > 0 else 0.5
        nv2 = (user_t2_price / total) if total > 0 else 0.5
        vig = (c1 + c2) - 100

        print(f"  {m['event_title']}")
        print(f"    end_date:   {m['end_date']}")
        print(f"    volume:     ${float(m['volume'] or 0):,.2f}")
        print(f"    {args.team1!r}: {c1}c (no-vig: {nv1:.1%})")
        print(f"    {args.team2!r}: {c2}c (no-vig: {nv2:.1%})")
        print(f"    Vig: {vig:+d}c")
        print(f"    conditionId: {m['condition_id']}")
        print()


if __name__ == '__main__':
    main()
