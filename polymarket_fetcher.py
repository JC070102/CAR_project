"""
polymarket_fetcher.py — Read-only client for Polymarket's public APIs.

Three responsibilities, no logic / no I/O beyond network:
  1. Discover LoL match markets in a date range
  2. Fetch current prices (best ask/bid, last trade) for a given market
  3. Fetch historical price snapshots at a specific timestamp (closing line)

APIs used (no auth required):
  - Gamma API:  https://gamma-api.polymarket.com/  (market metadata, current prices)
  - CLOB API:   https://clob.polymarket.com/       (historical price-history endpoint)

Returns plain Python dicts. Caller decides what to do with them.

Tested model: response shapes follow the Polymarket public API as of late 2025.
If Polymarket changes their schema, the parsing functions need updates.

Usage from Python:
    from polymarket_fetcher import find_lol_markets, get_current_price

    markets = find_lol_markets(start_date='2025-10-01', end_date='2025-11-30')
    for m in markets:
        print(m['question'], m['outcome_prices'])

    price = get_current_price(condition_id='0x...')
"""
import json
import re
import time
from difflib import SequenceMatcher
from datetime import datetime, timezone
from typing import Optional

import requests

GAMMA_BASE = 'https://gamma-api.polymarket.com'
CLOB_BASE  = 'https://clob.polymarket.com'

DEFAULT_TIMEOUT = 30
DEFAULT_RATE_LIMIT_SLEEP = 0.5  # seconds between requests in batch ops

# Pattern matching the standard LoL match-market title
_MATCH_TITLE_RE = re.compile(
    r'^LoL:\s*(.+?)\s+vs\.?\s+(.+?)\s*\(BO\s*(\d+)\)\s*$',
    re.IGNORECASE,
)


# ── HTTP helpers ──────────────────────────────────────────────────────────────

def _get(url, params=None, timeout=DEFAULT_TIMEOUT, retries=3):
    """GET with retry on 429 / 5xx, raise for other errors."""
    for attempt in range(retries):
        r = requests.get(url, params=params, timeout=timeout)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            wait = 2 ** attempt
            time.sleep(wait)
            continue
        r.raise_for_status()
    raise RuntimeError(f"Failed after {retries} retries: {url}")


# ── market discovery ─────────────────────────────────────────────────────────

def find_lol_markets(start_date=None, end_date=None, limit=500):
    """
    Discover LoL match-style markets via the Gamma API.

    start_date / end_date: 'YYYY-MM-DD' strings (filter by event end date).
                          If both None, returns all matching markets in archive.
    limit: max markets per page; pagination handled internally.

    Returns: list of dicts with keys:
        condition_id, question, event_title, slug, end_date, outcomes,
        outcome_prices, volume, liquidity, clob_token_ids, team1, team2, bo
    where team1/team2/bo are extracted from event_title pattern
    "LoL: TeamA vs TeamB (BOx)". Markets that don't match the pattern
    are skipped.
    """
    results = []
    offset = 0

    while True:
        params = {
            'tag_slug': 'lol',          # Polymarket esports tag for League of Legends
            'closed':   'true',          # only resolved markets are useful for backtest
            'limit':    limit,
            'offset':   offset,
        }
        if end_date:
            params['end_date_max'] = f"{end_date}T23:59:59Z"
        if start_date:
            params['end_date_min'] = f"{start_date}T00:00:00Z"

        try:
            page = _get(f"{GAMMA_BASE}/markets", params=params)
        except Exception as e:
            print(f"  WARN: Gamma /markets fetch failed at offset {offset}: {e}")
            break

        if not page:
            break  # empty response = end of pagination

        for m in page:
            parsed = _parse_market(m)
            if parsed:
                results.append(parsed)

        if len(page) < limit:
            break  # last page
        offset += limit
        time.sleep(DEFAULT_RATE_LIMIT_SLEEP)

    return results


def _parse_market(m):
    """Extract our standard fields from a raw Gamma market record."""
    title = m.get('event_title') or ''
    match = _MATCH_TITLE_RE.match(title)
    if not match:
        return None

    # outcomes / outcomePrices arrive as JSON-encoded strings
    outcomes = m.get('outcomes')
    if isinstance(outcomes, str):
        try: outcomes = json.loads(outcomes)
        except Exception: outcomes = None
    prices = m.get('outcomePrices')
    if isinstance(prices, str):
        try: prices = json.loads(prices)
        except Exception: prices = None
    token_ids = m.get('clobTokenIds')
    if isinstance(token_ids, str):
        try: token_ids = json.loads(token_ids)
        except Exception: token_ids = None

    return {
        'condition_id':    m.get('conditionId'),
        'question':        m.get('question'),
        'event_title':     title,
        'slug':            m.get('slug'),
        'end_date':        m.get('endDate'),
        'start_date':      m.get('startDate'),
        'outcomes':        outcomes,
        'outcome_prices':  prices,
        'volume':          m.get('volume'),
        'liquidity':       m.get('liquidity'),
        'clob_token_ids':  token_ids,
        'team1':           match.group(1).strip(),
        'team2':           match.group(2).strip(),
        'bo':              int(match.group(3)),
    }


# ── current prices ────────────────────────────────────────────────────────────

def get_current_price(condition_id):
    """
    Fetch current best ask / bid / last trade for a market by conditionId.

    Returns dict:
        {'best_ask_t1': float, 'best_bid_t1': float, 'last_trade_t1': float,
         'best_ask_t2': ..., 'best_bid_t2': ..., 'last_trade_t2': ...}
    Each price is in cents (0..1, multiply by 100 for cents).

    Returns None if market not found.
    """
    try:
        data = _get(f"{GAMMA_BASE}/markets/{condition_id}")
    except Exception as e:
        print(f"  WARN: market {condition_id} fetch failed: {e}")
        return None
    if not data:
        return None

    parsed = _parse_market(data)
    if parsed is None:
        return None

    return {
        'condition_id':   condition_id,
        'team1':          parsed['team1'],
        'team2':          parsed['team2'],
        'last_trade_t1':  float(parsed['outcome_prices'][0]) if parsed['outcome_prices'] else None,
        'last_trade_t2':  float(parsed['outcome_prices'][1]) if parsed['outcome_prices'] else None,
        'best_ask_t1':    data.get('bestAsk'),
        'best_bid_t1':    data.get('bestBid'),
    }


# ── historical / closing line ─────────────────────────────────────────────────

def get_price_at_time(token_id, timestamp_unix=None, fidelity_minutes=60):
    """
    Fetch the price snapshot nearest to a given timestamp via CLOB price-history.

    token_id:        clobTokenIds[i] — outcome-specific token ID (one per outcome)
    timestamp_unix:  unix seconds; if None, returns the most recent snapshot
    fidelity_minutes: CLOB endpoint argument; how granular the time-series is

    Returns dict {'price': float (0..1), 'timestamp': int} or None if unavailable.
    """
    params = {'market': token_id, 'fidelity': fidelity_minutes}
    if timestamp_unix is not None:
        # Pull a window around the target so we have data to find the closest point
        params['startTs'] = int(timestamp_unix - 6 * 3600)
        params['endTs']   = int(timestamp_unix + 6 * 3600)

    try:
        data = _get(f"{CLOB_BASE}/prices-history", params=params)
    except Exception as e:
        print(f"  WARN: prices-history fetch failed for token {token_id}: {e}")
        return None

    history = data.get('history') or []
    if not history:
        return None

    if timestamp_unix is None:
        # Return most recent
        last = history[-1]
        return {'price': float(last['p']), 'timestamp': int(last['t'])}

    # Find the snapshot closest to target timestamp
    closest = min(history, key=lambda x: abs(int(x['t']) - timestamp_unix))
    return {'price': float(closest['p']), 'timestamp': int(closest['t'])}


def get_closing_price(condition_id, end_date_iso=None, lookback_minutes=30):
    """
    Convenience: get the closing line for a market.

    Defined as the price at the moment the market locked (just before resolution).
    Looks up the market to find its end_date and clob_token_ids, then queries
    the price-history endpoint for the snapshot lookback_minutes before close.

    Returns dict {'close_price_t1': float, 'close_price_t2': float,
                  'snapshot_timestamp': int} in 0..1 probability units.
    Returns None if market or history unavailable.
    """
    try:
        m = _get(f"{GAMMA_BASE}/markets/{condition_id}")
    except Exception as e:
        print(f"  WARN: closing-price market fetch failed: {e}")
        return None
    if not m:
        return None

    parsed = _parse_market(m)
    if not parsed or not parsed['clob_token_ids'] or len(parsed['clob_token_ids']) < 2:
        return None

    end_iso = end_date_iso or parsed['end_date']
    if not end_iso:
        return None

    end_dt = datetime.fromisoformat(end_iso.replace('Z', '+00:00'))
    target_unix = int(end_dt.timestamp() - lookback_minutes * 60)

    p1 = get_price_at_time(parsed['clob_token_ids'][0], target_unix)
    p2 = get_price_at_time(parsed['clob_token_ids'][1], target_unix)
    if not p1 or not p2:
        return None

    return {
        'close_price_t1':     p1['price'],
        'close_price_t2':     p2['price'],
        'snapshot_timestamp': p1['timestamp'],
        'team1':              parsed['team1'],
        'team2':              parsed['team2'],
    }


# ── team name fuzzy matching ──────────────────────────────────────────────────

# Hand-curated aliases (Polymarket → our master display name)
# Add to this as you encounter mismatches in real data.
_NAME_ALIASES = {
    'dplus kia':                'Dplus Kia',
    'oksavingsbank brion':      'OKBRION',          # may need adjustment
    'dn freecs':                'DN SOOPers',       # 2025+ rebrand
    'nongshim red force':       'Nongshim RedForce',
    'hanjin brion':             'HANJIN BRION',
    'gen.g':                    'Gen.G',
    't1':                       'T1',
    'kt rolster':               'KT Rolster',
    'hanwha life esports':      'Hanwha Life Esports',
    'bnk fearx':                'BNK FEARX',
}


def _normalize(name):
    if not name:
        return ''
    return name.strip().lower().replace('  ', ' ')


def match_team(polymarket_name, our_team_list, threshold=0.75):
    """
    Fuzzy match a Polymarket team name to one of our team names.

    First checks the alias dict, then falls back to SequenceMatcher ratio.
    Returns the matched team name from our_team_list, or None if no match.
    """
    pm_norm = _normalize(polymarket_name)

    # Direct alias hit
    if pm_norm in _NAME_ALIASES:
        candidate = _NAME_ALIASES[pm_norm]
        if candidate in our_team_list:
            return candidate

    # Direct case-insensitive match
    for our in our_team_list:
        if _normalize(our) == pm_norm:
            return our

    # Fuzzy match
    best_score = 0.0
    best_match = None
    for our in our_team_list:
        score = SequenceMatcher(None, pm_norm, _normalize(our)).ratio()
        if score > best_score:
            best_score = score
            best_match = our

    return best_match if best_score >= threshold else None


# ── self-test ─────────────────────────────────────────────────────────────────

def _smoke_test():
    """Probe the Polymarket APIs with one real query each. Run live to verify."""
    print("=== polymarket_fetcher smoke test ===\n")

    print("1. Gamma /markets discovery (LoL, last 30 days):")
    from datetime import date, timedelta
    end = date.today()
    start = end - timedelta(days=30)
    try:
        markets = find_lol_markets(
            start_date=start.isoformat(),
            end_date=end.isoformat(),
            limit=20,
        )
        print(f"   found {len(markets)} LoL match-markets")
        if markets:
            sample = markets[0]
            print(f"   sample: {sample['team1']} vs {sample['team2']} (Bo{sample['bo']})")
            print(f"           condition_id: {sample['condition_id']}")
            print(f"           end_date: {sample['end_date']}")
            print(f"           outcome_prices: {sample['outcome_prices']}")
    except Exception as e:
        print(f"   FAILED: {e}")
        return

    if not markets:
        print("   (no markets to test downstream calls)")
        return

    sample_id = markets[0]['condition_id']
    print(f"\n2. get_current_price({sample_id[:20]}...):")
    try:
        cp = get_current_price(sample_id)
        print(f"   {cp}")
    except Exception as e:
        print(f"   FAILED: {e}")

    print(f"\n3. get_closing_price({sample_id[:20]}...):")
    try:
        close = get_closing_price(sample_id)
        print(f"   {close}")
    except Exception as e:
        print(f"   FAILED: {e}")

    print(f"\n4. match_team test:")
    our = ['T1', 'Gen.G', 'Dplus Kia', 'KT Rolster', 'Hanwha Life Esports']
    for pm_name in ['Dplus KIA', 'OKSavingsBank BRION', 'T1', 'Hanwha Life Esports', 'NRG']:
        match = match_team(pm_name, our)
        print(f"   {pm_name!r:30s} -> {match!r}")


if __name__ == '__main__':
    _smoke_test()
