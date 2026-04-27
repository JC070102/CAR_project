"""
paper_trading.py — Track paper bets, closing-line value, and running P&L.

Workflow per bet:
    1. log    — record the bet at your decision time (typically ~2hr pre-match)
    2. close  — record the closing prices once the market locks
    3. result — record the outcome; CLV and P&L computed automatically

Then `report` summarizes everything: bankroll P&L, CLV stats, win rate,
breakdown by league/Bo, calibration of model vs market.

CLV convention (cents, from your perspective):
    CLV = close_price_of_side_bet − bet_time_price_of_side_bet
    Positive = market moved toward your side after you bet (you got better-than-close)
    Negative = market moved away from your side (you overpaid vs close)

Usage:
    python paper_trading.py log    --team1 "T1" --team2 "Gen.G" --bo 5 \\
        --league LCK --model-p 0.67 --bet-t1 35 --bet-t2 67 \\
        --side team2 --stake 250
    python paper_trading.py close  --bet-id 1 --close-t1 32 --close-t2 70
    python paper_trading.py result --bet-id 1 --winner "Gen.G" --score "0-3"
    python paper_trading.py report
    python paper_trading.py pending
"""
import argparse
import csv
import os
import sys
import datetime

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE    = os.path.join(_HERE, 'paper_log.csv')
CONFIG_FILE = os.path.join(_HERE, 'paper_config.json')

# Default config if paper_config.json doesn't exist
DEFAULT_CONFIG = {
    'starting_bankroll': 10000.0,   # dollars
    'unit_value':        100.0,     # dollars per unit (default: 1u = 1% of starting bankroll)
    'started_at':        '',
}

LOG_COLS = [
    'bet_id', 'prediction_date', 'match_date',
    'team1', 'team2', 'league', 'bo',
    'model_p_team1',
    'bet_time_iso', 'bet_t1_cents', 'bet_t2_cents',
    'side_bet',                # 'team1' or 'team2' — which side we backed
    'stake',                   # dollars
    'stake_units',             # units (stake / unit_value)
    'decimal_odds_taken',
    'close_iso', 'close_t1_cents', 'close_t2_cents',
    'actual_winner', 'series_score',
    'payout',                  # gross return on winning bet (dollars)
    'profit',                  # payout - stake (dollars)
    'profit_units',            # profit / unit_value
    'clv_cents',               # close_price - bet_price for the side we bet
    'clv_pct',                 # clv_cents / bet_price (relative)
]


# ── config (bankroll + unit value) ────────────────────────────────────────────

def load_config():
    import json
    if not os.path.exists(CONFIG_FILE):
        return dict(DEFAULT_CONFIG)
    try:
        with open(CONFIG_FILE) as fh:
            cfg = json.load(fh)
        # Fill in any missing keys
        for k, v in DEFAULT_CONFIG.items():
            cfg.setdefault(k, v)
        return cfg
    except Exception:
        return dict(DEFAULT_CONFIG)


def save_config(cfg):
    import json
    with open(CONFIG_FILE, 'w') as fh:
        json.dump(cfg, fh, indent=2)


# ── helpers ───────────────────────────────────────────────────────────────────

def load_log():
    if not os.path.exists(LOG_FILE):
        return pd.DataFrame(columns=LOG_COLS)
    df = pd.read_csv(LOG_FILE, dtype=str).fillna('')
    for c in LOG_COLS:
        if c not in df.columns:
            df[c] = ''
    return df[LOG_COLS]


def save_log(df):
    df.to_csv(LOG_FILE, index=False)


def next_bet_id(df):
    if len(df) == 0:
        return 1
    ids = pd.to_numeric(df['bet_id'], errors='coerce').dropna()
    return int(ids.max()) + 1 if len(ids) else 1


def now_iso():
    return datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S')


def implied_p(cents):
    return float(cents) / 100.0


def no_vig(c1, c2):
    """Return (no_vig_p_team1, no_vig_p_team2)."""
    s = c1 + c2
    return (c1 / s, c2 / s) if s > 0 else (0.5, 0.5)


# ── subcommands ───────────────────────────────────────────────────────────────

def cmd_init(args):
    """Set or update the paper trading config (bankroll + unit value)."""
    bankroll = float(args.bankroll)
    unit_value = float(args.unit_value) if args.unit_value is not None else round(bankroll * 0.01, 2)

    cfg = {
        'starting_bankroll': bankroll,
        'unit_value':        unit_value,
        'started_at':        datetime.date.today().isoformat(),
    }
    save_config(cfg)
    print(f"Paper trading config initialized:")
    print(f"  Starting bankroll: ${bankroll:,.2f}")
    print(f"  Unit value:        ${unit_value:.2f}/u  "
          f"(1u = {unit_value/bankroll:.1%} of bankroll)")
    print(f"  Saved to {CONFIG_FILE}")


def cmd_log(args):
    if args.side_bet not in ('team1', 'team2'):
        print("ERROR: --side must be 'team1' or 'team2'")
        sys.exit(1)

    cfg = load_config()
    unit_value = float(cfg['unit_value'])

    # Resolve stake from --stake (dollars) or --units
    if args.units is not None and args.stake is not None:
        print("ERROR: pass --stake OR --units, not both")
        sys.exit(1)
    if args.units is None and args.stake is None:
        print("ERROR: must pass --stake (dollars) or --units")
        sys.exit(1)
    if args.units is not None:
        stake_dollars = round(args.units * unit_value, 2)
        stake_units   = round(args.units, 4)
    else:
        stake_dollars = round(args.stake, 2)
        stake_units   = round(args.stake / unit_value, 4)

    bet_cents = args.bet_t1 if args.side_bet == 'team1' else args.bet_t2
    decimal_odds = round(100.0 / bet_cents, 4) if bet_cents > 0 else 0.0

    df = load_log()
    bid = next_bet_id(df)

    new_row = {
        'bet_id':              bid,
        'prediction_date':     args.prediction_date or datetime.date.today().isoformat(),
        'match_date':          args.match_date or '',
        'team1':               args.team1,
        'team2':               args.team2,
        'league':              args.league or '',
        'bo':                  args.bo,
        'model_p_team1':       round(args.model_p, 4),
        'bet_time_iso':        now_iso(),
        'bet_t1_cents':        args.bet_t1,
        'bet_t2_cents':        args.bet_t2,
        'side_bet':            args.side_bet,
        'stake':               stake_dollars,
        'stake_units':         stake_units,
        'decimal_odds_taken':  decimal_odds,
        'close_iso':           '', 'close_t1_cents': '', 'close_t2_cents': '',
        'actual_winner':       '', 'series_score': '',
        'payout':              '', 'profit': '', 'profit_units': '',
        'clv_cents':           '', 'clv_pct': '',
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    save_log(df)

    # Quick sanity print
    side_team = args.team1 if args.side_bet == 'team1' else args.team2
    side_cents = bet_cents
    no_vig_t1, no_vig_t2 = no_vig(args.bet_t1, args.bet_t2)
    edge_pct = (args.model_p - no_vig_t1) / no_vig_t1 if args.side_bet == 'team1' \
               else ((1 - args.model_p) - no_vig_t2) / no_vig_t2

    print(f"\nLogged bet #{bid}: {stake_units:.2f}u (${stake_dollars:.2f}) on {side_team} at {side_cents}c")
    print(f"  Model: P({args.team1})={args.model_p:.1%}  "
          f"Market no-vig: P({args.team1})={no_vig_t1:.1%}")
    print(f"  Edge on bet side: {edge_pct:+.1%}  "
          f"(decimal odds {decimal_odds:.3f})")
    print(f"  Vig: {args.bet_t1 + args.bet_t2 - 100}c")
    print(f"  Unit value: ${unit_value:.2f}/u")
    print(f"  Saved to {LOG_FILE}")


def cmd_close(args):
    df = load_log()
    mask = pd.to_numeric(df['bet_id'], errors='coerce') == args.bet_id
    if not mask.any():
        print(f"ERROR: no bet with id={args.bet_id}")
        sys.exit(1)

    df.loc[mask, 'close_iso']      = now_iso()
    df.loc[mask, 'close_t1_cents'] = str(args.close_t1)
    df.loc[mask, 'close_t2_cents'] = str(args.close_t2)
    save_log(df)

    row = df[mask].iloc[0]
    bet_cents = int(row['bet_t1_cents']) if row['side_bet'] == 'team1' else int(row['bet_t2_cents'])
    close_cents = args.close_t1 if row['side_bet'] == 'team1' else args.close_t2
    clv = close_cents - bet_cents
    print(f"\nBet #{args.bet_id}: closing prices logged ({args.close_t1}c / {args.close_t2}c)")
    print(f"  Bet side close: {close_cents}c  vs  bet price: {bet_cents}c  "
          f"=> CLV {clv:+d}c ({'good' if clv > 0 else 'bad' if clv < 0 else 'neutral'})")
    print(f"  Awaiting result.")


def cmd_result(args):
    df = load_log()
    mask = pd.to_numeric(df['bet_id'], errors='coerce') == args.bet_id
    if not mask.any():
        print(f"ERROR: no bet with id={args.bet_id}")
        sys.exit(1)

    row = df[mask].iloc[0]
    winner = args.winner.strip()

    # Validate winner matches one of the teams
    t1, t2 = row['team1'].strip(), row['team2'].strip()
    if winner.lower() == t1.lower():
        winner_norm = t1; team1_won = True
    elif winner.lower() == t2.lower():
        winner_norm = t2; team1_won = False
    else:
        print(f"ERROR: '{winner}' doesn't match either team ({t1!r} or {t2!r})")
        sys.exit(1)

    # Did the bet win?
    bet_team = row['side_bet']
    bet_won = (bet_team == 'team1' and team1_won) or (bet_team == 'team2' and not team1_won)

    stake = float(row['stake'])
    odds  = float(row['decimal_odds_taken'])
    payout = round(stake * odds, 2) if bet_won else 0.0
    profit = round(payout - stake, 2)

    cfg = load_config()
    unit_value = float(cfg['unit_value'])
    profit_units = round(profit / unit_value, 4)

    # CLV — uses recorded close prices if available
    clv_cents = ''
    clv_pct   = ''
    if row['close_t1_cents'] and row['close_t2_cents']:
        bet_cents = int(row['bet_t1_cents']) if bet_team == 'team1' else int(row['bet_t2_cents'])
        close_cents = int(row['close_t1_cents']) if bet_team == 'team1' else int(row['close_t2_cents'])
        clv_cents = close_cents - bet_cents
        clv_pct = round(clv_cents / bet_cents, 4) if bet_cents > 0 else 0.0

    df.loc[mask, 'actual_winner'] = winner_norm
    df.loc[mask, 'series_score']  = args.score or ''
    df.loc[mask, 'payout']        = str(payout)
    df.loc[mask, 'profit']        = str(profit)
    df.loc[mask, 'profit_units']  = str(profit_units)
    df.loc[mask, 'clv_cents']     = str(clv_cents)
    df.loc[mask, 'clv_pct']       = str(clv_pct)
    save_log(df)

    print(f"\nBet #{args.bet_id} resolved:")
    print(f"  {winner_norm} won {args.score or ''}")
    stake_units = round(stake / unit_value, 2)
    print(f"  {'WIN' if bet_won else 'LOSS'}: stake {stake_units:.2f}u (${stake}) -> "
          f"profit {'+' if profit >= 0 else ''}{profit_units:.2f}u (${profit:+.2f})")
    if clv_cents != '':
        print(f"  CLV: {clv_cents:+d}c ({float(clv_pct):+.1%})")


def cmd_report(args):
    df = load_log()
    cfg = load_config()
    unit_value = float(cfg['unit_value'])
    print(f"=== Paper trading log ({len(df)} total bets) ===")
    print(f"  Unit value: ${unit_value:.2f}/u   (1u = {unit_value/cfg['starting_bankroll']:.1%} of starting bankroll)")

    if len(df) == 0:
        return

    # Coerce numeric columns
    for c in ['stake', 'stake_units', 'profit', 'profit_units',
              'clv_cents', 'clv_pct', 'model_p_team1',
              'bet_t1_cents', 'bet_t2_cents', 'close_t1_cents', 'close_t2_cents']:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    resolved = df[df['actual_winner'].astype(str).str.strip() != ''].copy()
    open_bets = df[df['actual_winner'].astype(str).str.strip() == '']

    print(f"  Resolved: {len(resolved)}   Open: {len(open_bets)}")

    if len(resolved) == 0:
        print("\n(no resolved bets yet)")
        return

    # Backfill stake_units / profit_units if missing (e.g. older rows)
    resolved['stake_units']  = resolved['stake_units'].fillna(resolved['stake'] / unit_value)
    resolved['profit_units'] = resolved['profit_units'].fillna(resolved['profit'] / unit_value)

    # P&L
    total_staked_u = resolved['stake_units'].sum()
    total_profit_u = resolved['profit_units'].sum()
    total_staked_d = resolved['stake'].sum()
    total_profit_d = resolved['profit'].sum()
    n_wins = (resolved['profit'] > 0).sum()
    win_rate = n_wins / len(resolved)
    roi = total_profit_d / total_staked_d if total_staked_d > 0 else 0

    print(f"\n--- P&L ---")
    print(f"  Total staked: {total_staked_u:,.2f}u   (${total_staked_d:,.2f})")
    print(f"  Net profit:   {total_profit_u:+,.2f}u  (${total_profit_d:+,.2f})")
    print(f"  ROI:          {roi:+.1%}")
    print(f"  Win rate:     {n_wins}/{len(resolved)} = {win_rate:.1%}")

    # CLV
    has_clv = resolved.dropna(subset=['clv_cents']).copy()
    if len(has_clv) > 0:
        print(f"\n--- CLV ({len(has_clv)} bets with closing prices) ---")
        mean_clv = has_clv['clv_cents'].mean()
        median_clv = has_clv['clv_cents'].median()
        positive_clv = (has_clv['clv_cents'] > 0).sum()
        # Per-bet std for stat-significance check
        if len(has_clv) >= 5:
            sem = has_clv['clv_cents'].std() / (len(has_clv) ** 0.5)
            print(f"  Mean CLV:    {mean_clv:+.2f}c   (SE {sem:.2f}c, "
                  f"95% CI {mean_clv - 1.96*sem:+.1f}c to {mean_clv + 1.96*sem:+.1f}c)")
        else:
            print(f"  Mean CLV:    {mean_clv:+.2f}c")
        print(f"  Median CLV:  {median_clv:+.2f}c")
        print(f"  Positive:    {positive_clv}/{len(has_clv)} = {positive_clv/len(has_clv):.1%}")
    else:
        print(f"\n--- CLV ---  (no closing prices recorded yet)")

    # Per-league
    if resolved['league'].astype(str).str.strip().nunique() > 1:
        print(f"\n--- By league ---")
        for lg, grp in resolved.groupby('league'):
            if not lg or len(grp) < 2:
                continue
            lg_profit_u = grp['profit_units'].sum()
            lg_stake_u  = grp['stake_units'].sum()
            lg_roi      = lg_profit_u / lg_stake_u if lg_stake_u > 0 else 0
            lg_wr       = (grp['profit'] > 0).sum() / len(grp)
            print(f"  {lg:10s} n={len(grp):3d}  ROI {lg_roi:+.1%}  WR {lg_wr:.0%}  "
                  f"P&L {lg_profit_u:+.2f}u")

    # Per Bo
    if resolved['bo'].astype(str).str.strip().nunique() > 1:
        print(f"\n--- By Bo length ---")
        for bo, grp in resolved.groupby('bo'):
            if len(grp) < 2:
                continue
            bo_profit_u = grp['profit_units'].sum()
            bo_stake_u  = grp['stake_units'].sum()
            bo_roi      = bo_profit_u / bo_stake_u if bo_stake_u > 0 else 0
            print(f"  Bo{bo}    n={len(grp):3d}  ROI {bo_roi:+.1%}  "
                  f"P&L {bo_profit_u:+.2f}u")

    # Recent activity
    if len(resolved) >= 3:
        recent_n = min(10, len(resolved))
        recent = resolved.tail(recent_n)
        print(f"\n--- Last {recent_n} bets ---")
        for _, r in recent.iterrows():
            side_team = r['team1'] if r['side_bet'] == 'team1' else r['team2']
            tag = 'W' if r['profit'] > 0 else 'L'
            clv_s = f"CLV {r['clv_cents']:+.0f}c" if pd.notna(r['clv_cents']) else 'CLV n/a'
            print(f"  #{r['bet_id']:>3} [{tag}] {r['team1']:<20} vs {r['team2']:<20} "
                  f"bet {side_team:<20} {float(r['stake_units']):>5.2f}u -> "
                  f"profit {float(r['profit_units']):+6.2f}u  {clv_s}")


def cmd_pending(args):
    df = load_log()
    open_bets = df[df['actual_winner'].astype(str).str.strip() == '']
    if len(open_bets) == 0:
        print("No pending bets.")
        return
    print(f"\n{len(open_bets)} pending bet(s):")
    for _, r in open_bets.iterrows():
        needs_close = (str(r['close_t1_cents']).strip() == '')
        side = r['team1'] if r['side_bet'] == 'team1' else r['team2']
        marker = "(needs close + result)" if needs_close else "(needs result)"
        print(f"  #{r['bet_id']:>3}  {r['team1']} vs {r['team2']}  Bo{r['bo']}  "
              f"bet {side} ${r['stake']}  {marker}")


# ── main / dispatch ───────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    # init
    pi = sub.add_parser('init', help='Initialize / update bankroll + unit value')
    pi.add_argument('--bankroll',   type=float, default=10000.0,
                    help='Starting bankroll in dollars (default 10000)')
    pi.add_argument('--unit-value', dest='unit_value', type=float, default=None,
                    help='Dollars per unit (default: 1%% of bankroll)')
    pi.set_defaults(func=cmd_init)

    # log
    pl = sub.add_parser('log', help='Record a new paper bet')
    pl.add_argument('--team1', required=True)
    pl.add_argument('--team2', required=True)
    pl.add_argument('--bo', required=True, type=int, choices=[1,3,5])
    pl.add_argument('--league', default=None,
                    help="Display league name (LCK / LEC / LCS / CBLOL / LCK CL / LCP)")
    pl.add_argument('--model-p', dest='model_p', required=True, type=float,
                    help="Model's probability for team1")
    pl.add_argument('--bet-t1', dest='bet_t1', required=True, type=int,
                    help="Polymarket cents price for team1 at bet time")
    pl.add_argument('--bet-t2', dest='bet_t2', required=True, type=int,
                    help="Polymarket cents price for team2 at bet time")
    pl.add_argument('--side', dest='side_bet', required=True, choices=['team1','team2'],
                    help="Which side you're betting on")
    pl.add_argument('--stake', type=float, default=None,
                    help="Stake in dollars (use this OR --units, not both)")
    pl.add_argument('--units', type=float, default=None,
                    help="Stake in units (1u = unit_value from paper_config.json)")
    pl.add_argument('--prediction-date', dest='prediction_date', default=None,
                    help="When the prediction was made (default: today)")
    pl.add_argument('--match-date', dest='match_date', default=None,
                    help="When the match is scheduled (optional)")
    pl.set_defaults(func=cmd_log)

    # close
    pc = sub.add_parser('close', help='Record closing prices for an open bet')
    pc.add_argument('--bet-id', dest='bet_id', required=True, type=int)
    pc.add_argument('--close-t1', dest='close_t1', required=True, type=int)
    pc.add_argument('--close-t2', dest='close_t2', required=True, type=int)
    pc.set_defaults(func=cmd_close)

    # result
    pr = sub.add_parser('result', help='Record outcome for an open bet')
    pr.add_argument('--bet-id', dest='bet_id', required=True, type=int)
    pr.add_argument('--winner', required=True,
                    help="Winning team name (must match team1 or team2)")
    pr.add_argument('--score', default=None,
                    help="Series score (e.g. '3-2' from team1 perspective)")
    pr.set_defaults(func=cmd_result)

    # report
    pp = sub.add_parser('report', help='Show running stats')
    pp.set_defaults(func=cmd_report)

    # pending
    pn = sub.add_parser('pending', help='Show open bets needing close prices or results')
    pn.set_defaults(func=cmd_pending)

    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
