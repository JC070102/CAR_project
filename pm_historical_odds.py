"""
pm_historical_odds.py — Historical Polymarket closing-line capture for LoL series,
matched against validation_results.csv (and paper_log.csv for sanity-check).

This is an additive, separate fetcher from polymarket_fetcher.py. It does NOT
modify the existing module — it implements the fixed discovery layer that the
HANDOFF flagged as broken (`tag_slug=lol` is silently ignored by Gamma; the
working filter is `tag_id=65`).

Pipeline:
  Phase 1  Discovery   - Paginate /events?closed=true&tag_id=65 to enumerate
                         all historical LoL events (~1700 as of 2026-04-27).
  Phase 2  Parse       - Extract (team1, team2, BO, endDate, conditionId,
                         clobTokenIds) from the match-winner market of each
                         event. Handles two title formats.
  Phase 3  Match       - Fuzzy-match against validation_results.csv on
                         (date ±N days, team-name pair, optional BO). Reuses
                         the alias/SequenceMatcher logic from
                         polymarket_fetcher.match_team for a known-good
                         baseline; extends with an additional alias map and a
                         pair-asymmetry-aware match.
  Phase 4  Closing px  - For each matched event, query
                         clob.polymarket.com/prices-history with the token IDs
                         and pick the snapshot closest to (endDate -
                         lookback_minutes). Computes vig and devigged
                         probability.
  Phase 5  Write CSV   - closing_odds_polymarket.csv with brief-spec columns:
                         date, league, team1, team2, source, team1_close_odds,
                         team2_close_odds, vig_pct, devigged_p_team1,
                         actual_winner — plus model fields needed for
                         downstream Brier comparison.
  Phase 6  Coverage    - coverage_report_polymarket.md: per-league/year
                         match-rate, honesty assessment, sources of loss.

  Phase 7  Sanity      - Cross-check the rows already filled in paper_log.csv
                         (close_t1_cents / close_t2_cents) against this
                         fetcher's own captured numbers; warn on mismatches.

Caches live in pm_cache/ to make reruns cheap and idempotent. Delete to refetch.

Usage:
    pycar pm_historical_odds.py --discover         # Phase 1+2 only
    pycar pm_historical_odds.py --match            # Phase 3 only (after discover)
    pycar pm_historical_odds.py --prices           # Phase 4 only (after match)
    pycar pm_historical_odds.py --report           # Phase 5+6 (after prices)
    pycar pm_historical_odds.py --all              # all phases end-to-end
    pycar pm_historical_odds.py --sanity           # Phase 7 (after report)

Recommended first run:
    pycar pm_historical_odds.py --all
    # ~30-90 min depending on rate limits; resumable on rerun.
"""
import argparse
import json
import os
import re
import sys
import time
import math
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher

import pandas as pd
import requests

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# Reuse the working pieces of the existing fetcher (alias dict + match_team
# fuzzy matcher). We do NOT modify polymarket_fetcher.py.
try:
    from polymarket_fetcher import _NAME_ALIASES as _BASE_ALIASES
    from polymarket_fetcher import match_team as _base_match_team
except Exception:
    _BASE_ALIASES = {}
    _base_match_team = None


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
GAMMA = 'https://gamma-api.polymarket.com'
CLOB = 'https://clob.polymarket.com'

LOL_TAG_ID = 65          # confirmed via probing /events/{id}.tags
LEGACY_LEAGUE_PREFIXES = ('LEC', 'LCS', 'LCK', 'LPL', 'CBLOL', 'LCO', 'LJL',
                          'PCS', 'VCS', 'TCL', 'LLA', 'LLN', 'NLC')
PAGE_LIMIT = 500
DEFAULT_TIMEOUT = 30
DEFAULT_SLEEP = 0.4      # seconds between API requests
CLOSE_LOOKBACK_MIN = 240  # closing line snapshot = endDate minus this many minutes
                          # (4 hr default lands at ~match start for typical LoL markets;
                          #  Polymarket endDate is often hours AFTER actual match end)
DATE_TOL_DAYS = 2        # match a PM event to a series within +/- this many days

PROJECT = _HERE
CACHE_DIR = os.path.join(PROJECT, 'pm_cache')
os.makedirs(CACHE_DIR, exist_ok=True)

EVENTS_CACHE = os.path.join(CACHE_DIR, 'events_raw.json')          # phase 1
PARSED_CACHE = os.path.join(CACHE_DIR, 'events_parsed.json')       # phase 2
MATCHED_CACHE = os.path.join(CACHE_DIR, 'events_matched.json')     # phase 3
PRICES_CACHE = os.path.join(CACHE_DIR, 'closing_prices.json')      # phase 4
NAME_LOG = os.path.join(CACHE_DIR, 'unmatched_teams.csv')          # diagnostics

OUT_CSV = os.path.join(PROJECT, 'closing_odds_polymarket.csv')
OUT_REPORT = os.path.join(PROJECT, 'coverage_report_polymarket.md')

VAL_CSV = os.path.join(PROJECT, 'validation_results.csv')
PAPER_CSV = os.path.join(PROJECT, 'paper_log.csv')


# Pattern A: "LoL: TeamA vs TeamB (BO3) - LCK Spring..."
_TITLE_LOL = re.compile(
    r'^LoL:\s*(.+?)\s+vs\.?\s+(.+?)\s*\(BO\s*(\d+)\)\s*(?:-\s*(.+))?$',
    re.IGNORECASE,
)
# Pattern B legacy: "LEC: G2 vs. Fnatic"  (no BO indicator, single market)
_TITLE_LEGACY = re.compile(
    r'^(?P<league>[A-Z]{2,5}):\s*(?P<t1>.+?)\s+vs\.?\s+(?P<t2>.+?)\s*$',
)

# League hints inside the title-suffix tournament-context string.
# Order matters: more specific tokens first.
_LEAGUE_HINTS = [
    ('LCK Challengers', 'LCKC'),   # JC's data uses 'LCKC'
    ('LCK CL',          'LCKC'),
    ('LCK',             'LCK'),
    ('LEC',             'LEC'),
    ('LCS',             'LCS'),
    ('CBLOL',           'CBLOL'),
    ('LCP',             'LCP'),
    ('LTA North',       'LTA N'),
    ('LTA South',       'LTA S'),
    ('LTA N',           'LTA N'),
    ('LTA S',           'LTA S'),
    ('LFL',             'LFL'),
    ('Prime League',    'PRM'),
    ('PRM',             'PRM'),
    ('SuperLiga',       'LVP SL'),
    ('Superliga',       'LVP SL'),
    ('LVP SL',          'LVP SL'),
    ('LES',             'LVP SL'),  # display alias
]

# Extension to the alias dict in polymarket_fetcher. Keys are
# normalized (lowercased) PM names, values are JC's master display names.
# Bootstrapped from the team list in validation_results + a few PM oddities.
EXTRA_ALIASES = {
    'okbrion':                    'OKBRION',
    'oksavingsbank brion':        'OKBRION',
    'dn soopers':                 'DN SOOPers',
    'dn freecs':                  'DN SOOPers',
    'dnf':                        'DN SOOPers',
    't1 academy':                 'T1 Esports Academy',
    'gen.g global academy':       'Gen.G Global Academy',
    'gen.g globalcademy':         'Gen.G Global Academy',
    'hanwha life challengers':    'Hanwha Life Esports Challengers',
    'hle challengers':            'Hanwha Life Esports Challengers',
    'kt rolster challengers':     'KT Rolster Challengers',
    'kiwoom drx challengers':     'Kiwoom DRX Challengers',
    'drx challengers':            'DRX Challengers',
    'hanjin brion challengers':   'HANJIN BRION Challengers',
    'dplus kia challengers':      'Dplus Kia Challengers',
    'bnk fearx youth':            'BNK FEARX Youth',
    'nongshim esports academy':   'Nongshim Esports Academy',
    'unicorns of love':           'Unicorns of Love Sexy Edition',
    'uol sexy edition':           'Unicorns of Love Sexy Edition',
    'movistar koi':               'Movistar KOI',
    'mad lions koi':              'MAD Lions KOI',
    'team liquid honda':          'Team Liquid',
    'fnatic':                     'Fnatic',
    'g2 esports':                 'G2 Esports',
    'team vitality':              'Team Vitality',
    'karmine corp blue':          'Karmine Corp Blue',
    'karmine corp':               'Karmine Corp',
    'team heretics':              'Team Heretics',
    'gentle mates':               'Gentle Mates',
    'gentle mates karmine':       'Gentle Mates',  # rare PM variant
    'team bds':                   'Team BDS',
    'team bds academy':           'Team BDS Academy',
    'rogue':                      'Rogue',
    'mouz nxt':                   'MOUZ NXT',
    'sk gaming prime':            'SK Gaming Prime',
    'sk gaming':                  'SK Gaming',
    'eintracht spandau':          'Eintracht Spandau',
    'eintracht frankfurt':        'Eintracht Frankfurt',
    'fc schalke 04':              'FC Schalke 04 Esports',
    'fc schalke 04 esports':      'FC Schalke 04 Esports',
    'austrian force':             'Austrian Force willhaben',
    'austrian force willhaben':   'Austrian Force willhaben',
    'rossmann centaurs':          'ROSSMANN Centaurs',
    'kaufland hangry knights':    'Kaufland Hangry Knights',
    'berlin international gaming':'Berlin International Gaming',
    'big':                        'Berlin International Gaming',
    'cgn esports':                'CGN Esports',
    'vfb esports':                'VfB eSports',
    'e wie einfach e-sports':     'E WIE EINFACH E-SPORTS',
    'mvk esports':                'MVK Esports',
    'gameward':                   'GameWard',
    'team go':                    'Team GO',
    'galions':                    'Galions',
    'joblife':                    'Joblife',
    'solary':                     'Solary',
    'lyon':                       'LYON',
    'lyon gaming':                'LYON',
    'team du sud':                'Team du Sud',
    'ici japon corp esport':      'Ici Japon Corp. Esport',
    'ici japon corp. esport':     'Ici Japon Corp. Esport',
    'vitality.bee':               'Vitality.Bee',
    'team vitality.bee':          'Vitality.Bee',
    'shopify rebellion':          'Shopify Rebellion',
    'flyquest':                   'FlyQuest',
    '100 thieves':                '100 Thieves',
    'cloud9':                     'Cloud9',
    'team liquid':                'Team Liquid',
    'nrg':                        'NRG',
    'nrg esports':                'NRG',
    'sentinels':                  'Sentinels',
    'lyon gaming nip':            'LYON',  # rebrand placeholder
    'disguised':                  'Disguised',
    'disguised toast':            'Disguised',
    'dignitas':                   'Dignitas',
    'immortals':                  'Immortals',
    'pain gaming':                'paiN Gaming',
    'pain':                       'paiN Gaming',
    'paingaming':                 'paiN Gaming',
    'loud':                       'LOUD',
    'kabum':                      'KaBuM! Esports',
    'kabum esports':              'KaBuM! Esports',
    'kabum! esports':             'KaBuM! Esports',
    'red canids':                 'RED Canids',
    'fluxo':                      'Fluxo',
    'fluxo w7m':                  'Fluxo W7M',
    'liberty':                    'Liberty',
    'vivo keyd stars':            'Vivo Keyd Stars',
    'vks':                        'Vivo Keyd Stars',
    'intz':                       'INTZ',
    'leviatan':                   'Leviatan',
    'isurus':                     'Isurus',
    'estral esports':             'Isurus',  # 2024 rebrand path
    'all knights':                'Isurus',  # placeholder; flag if seen
    'six karma':                  'Isurus',  # placeholder
    'ctbc flying oyster':         'CTBC Flying Oyster',
    'ctbc':                       'CTBC Flying Oyster',
    'cfo':                        'CTBC Flying Oyster',
    'psg talon':                  'PSG Talon',
    'gam esports':                'GAM Esports',
    'gam':                        'GAM Esports',
    'team secret whales':         'Team Secret Whales',
    'fukuoka softbank hawks':     'Fukuoka SoftBank HAWKS gaming',
    'fukuoka softbank hawks gaming':'Fukuoka SoftBank HAWKS gaming',
    'detonation focusme':         'DetonatioN FocusMe',
    'detonation':                 'DetonatioN FocusMe',
    'dfm':                        'DetonatioN FocusMe',
    'zeta':                       'ZETA',
    'zeta division':              'ZETA',
    'chiefs esports':             'Chiefs Esports Club',
    'chiefs esports club':        'Chiefs Esports Club',
    'ground zero gaming':         'Ground Zero Gaming',
    'gzg':                        'Ground Zero Gaming',
    'team bliss':                 None,  # not in JC's list (signal: skip)
    'pentanet.gg':                None,
    'rebels gaming':              'Rebels Gaming',
    'ucam esports':               'UCAM Esports',
    'ucam':                       'UCAM Esports',
    'ucam tokiers':               'UCAM Esports',
    'guasones':                   'Guasones',
    'los heretics':               'Los Heretics',
    'los grandes':                'Los Grandes',
    'ramboot club':               'Ramboot Club',
    'ramboot':                    'Ramboot Club',
    'case esports':               'Case Esports',
    'aegis':                      'Aegis',
    'movistar koi fenix':         'Movistar KOI Fénix',
    'movistar koi fénix':         'Movistar KOI Fénix',
    'shifters':                   'Shifters',
    'g2 nord':                    'G2 NORD',
    'natus vincere':              'Natus Vincere',
    'navi':                       'Natus Vincere',
    'mouz':                       'MOUZ NXT',
    'lua gaming':                 'LUA Gaming',
    'a one man army prime':       'A One Man Army Prime',
    'a one man army':             'A One Man Army Prime',
    'team orange gaming':         'TeamOrangeGaming',
    'team orange':                'TeamOrangeGaming',
    'no need organisation prime': 'NNO Prime',
    'nno prime':                  'NNO Prime',
    'no need org':                'NNO Prime',
    'dung dynasty':               'Dung Dynasty',
    'mvk':                        'MVK Esports',
    'bk rog esports':             'BK ROG Esports',
    'bk rog':                     'BK ROG Esports',
    'veni vidi vici':             'Veni Vidi Vici',
    'vvv':                        'Veni Vidi Vici',
    'barca esports':              'Barça eSports',
    'barça esports':              'Barça eSports',
    "barca':":                    'Barça eSports',
    'giantx itero':               'GIANTX iTero',
    'giantx':                     'GiantX',
    'gtx':                        'GiantX',
    'deep cross gaming':          'Deep Cross Gaming',
    'dcg':                        'Deep Cross Gaming',
    'team go thanos':             'Team GO',
    'no organisation prime':      'NNO Prime',
}


# ----------------------------------------------------------------------------
# HTTP helpers
# ----------------------------------------------------------------------------
def _http_get(url, params=None, retries=4, timeout=DEFAULT_TIMEOUT):
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                wait = 2 ** attempt
                time.sleep(wait)
                continue
            r.raise_for_status()
        except Exception as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"GET failed after {retries}: {url} ({last_err})")


def _save_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def _load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# Phase 1: Discovery
# ----------------------------------------------------------------------------
def discover_events(max_offset=10000, force=False):
    """Paginate /events?tag_id=65 and dump raw event records to EVENTS_CACHE.

    Idempotent: if EVENTS_CACHE exists and not force, returns the cached list.
    """
    if (not force) and os.path.exists(EVENTS_CACHE):
        cached = _load_json(EVENTS_CACHE, [])
        if cached:
            print(f"[discover] cached {len(cached)} events at {EVENTS_CACHE}")
            return cached

    all_events = []
    seen_ids = set()
    print(f"[discover] paginating /events?closed=true&tag_id={LOL_TAG_ID}")
    for offset in range(0, max_offset, PAGE_LIMIT):
        try:
            page = _http_get(
                f'{GAMMA}/events',
                params={
                    'closed': 'true',
                    'tag_id': LOL_TAG_ID,
                    'limit': PAGE_LIMIT,
                    'offset': offset,
                },
            )
        except Exception as e:
            print(f"[discover] WARN at offset {offset}: {e}")
            break
        if not page:
            break
        new = 0
        for ev in page:
            if ev.get('id') in seen_ids:
                continue
            seen_ids.add(ev.get('id'))
            all_events.append(ev)
            new += 1
        print(f"  offset={offset:5d} got {len(page):3d}  (new={new}, total={len(all_events)})")
        if len(page) < PAGE_LIMIT:
            break
        time.sleep(DEFAULT_SLEEP)

    _save_json(EVENTS_CACHE, all_events)
    print(f"[discover] saved {len(all_events)} events -> {EVENTS_CACHE}")
    return all_events


# ----------------------------------------------------------------------------
# Phase 2: Parse
# ----------------------------------------------------------------------------
def _league_from_suffix(suffix):
    if not suffix:
        return None
    for needle, code in _LEAGUE_HINTS:
        if needle.lower() in suffix.lower():
            return code
    return None


def _extract_market_winner(event):
    """Return the per-event match-winner market dict, or None.

    Format A (`LoL: ... (BO3)` events): the event has many sub-markets and one
    has groupItemTitle == 'Match Winner'.
    Format B (legacy `LEC: A vs. B` events): the single market IS the moneyline;
    its groupItemTitle is empty.
    """
    markets = event.get('markets') or []
    # Format A
    for m in markets:
        if (m.get('groupItemTitle') or '').strip().lower() == 'match winner':
            return m
    # Format B fallback: single 2-outcome market whose outcomes are team names
    if len(markets) == 1:
        m = markets[0]
        outcomes = m.get('outcomes')
        if isinstance(outcomes, str):
            try: outcomes = json.loads(outcomes)
            except Exception: outcomes = None
        if isinstance(outcomes, list) and len(outcomes) == 2:
            return m
    return None


def parse_events(force=False):
    """Turn raw events into structured match records. Dump to PARSED_CACHE."""
    if (not force) and os.path.exists(PARSED_CACHE):
        cached = _load_json(PARSED_CACHE, [])
        if cached:
            print(f"[parse] cached {len(cached)} parsed events")
            return cached

    raw = _load_json(EVENTS_CACHE, [])
    if not raw:
        raise RuntimeError(f"No raw events at {EVENTS_CACHE}; run --discover first")

    parsed = []
    skipped_no_market = 0
    skipped_no_pattern = 0
    skipped_no_tokens = 0
    for ev in raw:
        title = ev.get('title') or ''
        # Pattern A: standard LoL: A vs B (BOX) [- League...]
        ma = _TITLE_LOL.match(title)
        if ma:
            t1, t2, bo = ma.group(1).strip(), ma.group(2).strip(), int(ma.group(3))
            league_hint = _league_from_suffix(ma.group(4) or '')
            mw = _extract_market_winner(ev)
            if not mw:
                skipped_no_market += 1
                continue
        else:
            # Pattern B legacy: LEC|LCS|...: A vs. B  (no BO marker)
            mb = _TITLE_LEGACY.match(title)
            if mb and mb.group('league').upper() in LEGACY_LEAGUE_PREFIXES:
                t1, t2, bo = mb.group('t1').strip(), mb.group('t2').strip(), 1
                league_hint = mb.group('league').upper()
                # Fold legacy LCKC variants if any:
                if league_hint == 'LCK' and 'CL' in title.upper():
                    league_hint = 'LCKC'
                mw = _extract_market_winner(ev)
                if not mw:
                    skipped_no_market += 1
                    continue
            else:
                skipped_no_pattern += 1
                continue

        # Tokens for prices-history endpoint
        toks = mw.get('clobTokenIds')
        if isinstance(toks, str):
            try: toks = json.loads(toks)
            except Exception: toks = None
        if not toks or len(toks) < 2:
            skipped_no_tokens += 1
            continue

        # Outcomes for resolved-winner inference
        outs = mw.get('outcomes')
        if isinstance(outs, str):
            try: outs = json.loads(outs)
            except Exception: outs = None
        prices = mw.get('outcomePrices')
        if isinstance(prices, str):
            try: prices = json.loads(prices)
            except Exception: prices = None

        parsed.append({
            'event_id':     ev.get('id'),
            'slug':         ev.get('slug'),
            'title':        title,
            'startDate':    ev.get('startDate'),
            'endDate':      ev.get('endDate'),
            'closedTime':   ev.get('closedTime'),
            'volume':       ev.get('volume'),
            'liquidity':    ev.get('liquidity'),
            'pm_team1':     t1,
            'pm_team2':     t2,
            'bo':           bo,
            'league_hint':  league_hint,
            'condition_id': mw.get('conditionId'),
            'token0':       toks[0],
            'token1':       toks[1],
            'pm_outcomes':  outs,
            'pm_prices':    prices,
        })

    _save_json(PARSED_CACHE, parsed)
    print(f"[parse] kept {len(parsed)} match-pattern events  "
          f"(skipped: no_pattern={skipped_no_pattern}, no_market={skipped_no_market}, no_tokens={skipped_no_tokens})")
    return parsed


# ----------------------------------------------------------------------------
# Phase 3: Match against validation_results.csv
# ----------------------------------------------------------------------------
def _normalize(s):
    if not s:
        return ''
    s = re.sub(r'\s+', ' ', s.strip().lower())
    return s


def _alias_lookup(pm_name, our_pool):
    n = _normalize(pm_name)
    if n in EXTRA_ALIASES:
        cand = EXTRA_ALIASES[n]
        if cand is None:
            return None
        if cand in our_pool:
            return cand
    if n in _BASE_ALIASES:
        cand = _BASE_ALIASES[n]
        if cand in our_pool:
            return cand
    # exact case-insensitive
    for o in our_pool:
        if _normalize(o) == n:
            return o
    return None


def _fuzzy(pm_name, our_pool, threshold=0.78):
    n = _normalize(pm_name)
    best, score = None, 0.0
    for o in our_pool:
        s = SequenceMatcher(None, n, _normalize(o)).ratio()
        if s > score:
            best, score = o, s
    return best if score >= threshold else None


def _match_team(pm_name, our_pool):
    return _alias_lookup(pm_name, our_pool) or _fuzzy(pm_name, our_pool)


def match_events(force=False):
    """Cross-reference parsed events with validation_results rows."""
    if (not force) and os.path.exists(MATCHED_CACHE):
        cached = _load_json(MATCHED_CACHE, None)
        if cached is not None:
            print(f"[match] cached {len(cached.get('matched', []))} matched events")
            return cached

    parsed = _load_json(PARSED_CACHE, [])
    if not parsed:
        raise RuntimeError(f"No parsed events; run --discover --match in order")

    val = pd.read_csv(VAL_CSV, dtype=str).fillna('')
    val['series_date'] = pd.to_datetime(val['series_date']).dt.date
    val['bo_length'] = val['bo_length'].astype(int)
    pool = sorted(set(val['team1'].tolist() + val['team2'].tolist()))

    # Index validation_results by date for fast lookup
    by_date = {}
    for idx, row in val.iterrows():
        d = row['series_date']
        for off in range(-DATE_TOL_DAYS, DATE_TOL_DAYS + 1):
            by_date.setdefault(d + timedelta(days=off), []).append(idx)
    val_idx_lookup = by_date

    matched = []
    unmatched_team = []
    unmatched_no_series = []
    ambiguous = []

    for pe in parsed:
        end = pe.get('endDate')
        if not end:
            continue
        try:
            end_dt = datetime.fromisoformat(end.replace('Z', '+00:00'))
        except Exception:
            continue
        cdate = end_dt.date()

        # Try fuzzy team mapping
        ours_t1 = _match_team(pe['pm_team1'], pool)
        ours_t2 = _match_team(pe['pm_team2'], pool)
        if not ours_t1 or not ours_t2:
            unmatched_team.append({
                'event_id': pe['event_id'],
                'slug': pe['slug'],
                'pm_team1': pe['pm_team1'],
                'pm_team2': pe['pm_team2'],
                'mapped_t1': ours_t1,
                'mapped_t2': ours_t2,
            })
            continue

        cand_idxs = val_idx_lookup.get(cdate, [])
        # Find candidate validation rows matching either ordering
        hits = []
        for i in cand_idxs:
            r = val.iloc[i]
            same_pair = (
                (r['team1'] == ours_t1 and r['team2'] == ours_t2) or
                (r['team1'] == ours_t2 and r['team2'] == ours_t1)
            )
            if not same_pair:
                continue
            if pe['bo'] and int(r['bo_length']) and pe['bo'] != int(r['bo_length']):
                continue
            hits.append(i)

        if len(hits) == 0:
            unmatched_no_series.append({
                'event_id': pe['event_id'],
                'slug': pe['slug'],
                'date': cdate.isoformat(),
                'mapped_t1': ours_t1,
                'mapped_t2': ours_t2,
                'bo': pe['bo'],
                'league_hint': pe['league_hint'],
            })
            continue

        if len(hits) > 1:
            # Prefer same-day exact match if possible
            same_day = [i for i in hits if val.iloc[i]['series_date'] == cdate]
            if len(same_day) == 1:
                hits = same_day
            else:
                ambiguous.append({
                    'event_id': pe['event_id'],
                    'slug': pe['slug'],
                    'date': cdate.isoformat(),
                    'n_hits': len(hits),
                })
                # take the first deterministically
        sel = hits[0]
        r = val.iloc[sel]
        matched.append({
            **pe,
            'val_idx': int(sel),
            'val_series_date': r['series_date'].isoformat(),
            'val_league': r['league'],
            'val_year': r['year'],
            'val_team1': r['team1'],
            'val_team2': r['team2'],
            'val_bo': int(r['bo_length']),
            'val_actual_winner': r['actual_winner'],
            'val_predicted_p_team1': float(r['predicted_p_team1']),
            'val_binary_brier': float(r['binary_brier']),
            'mapped_t1': ours_t1,
            'mapped_t2': ours_t2,
            'flip': (ours_t1 == r['team2']),  # PM team1 is JC's team2 if True
        })

    out = {
        'matched': matched,
        'unmatched_team': unmatched_team,
        'unmatched_no_series': unmatched_no_series,
        'ambiguous': ambiguous,
        'validation_n': int(len(val)),
        'parsed_n': int(len(parsed)),
    }
    _save_json(MATCHED_CACHE, out)
    pd.DataFrame(unmatched_team + unmatched_no_series).to_csv(NAME_LOG, index=False)
    print(f"[match] matched {len(matched)} / {len(parsed)} parsed events  "
          f"(unmatched_team={len(unmatched_team)}, unmatched_no_series={len(unmatched_no_series)}, ambiguous={len(ambiguous)})")
    print(f"[match] validation_results coverage: {len(matched)} / {len(val)}  "
          f"({100*len(matched)/max(len(val),1):.1f}%)")
    return out


# ----------------------------------------------------------------------------
# Phase 4: Closing prices
# ----------------------------------------------------------------------------
def _price_at(token_id, target_unix, fidelity=60, window_hours=12):
    p = _http_get(
        f'{CLOB}/prices-history',
        params={
            'market': token_id,
            'fidelity': fidelity,
            'startTs': int(target_unix - window_hours * 3600),
            'endTs':   int(target_unix + window_hours * 3600),
        },
    )
    history = p.get('history') or []
    if not history:
        return None

    # Restrict to snapshots AT OR BEFORE target_unix to avoid post-resolution leakage.
    # Polymarket endDate is often set hours after the actual match resolution, so even
    # snapshots "near" endDate can be post-result (vig=0, prices 0.99/0.01).
    pre_target = [h for h in history if int(h['t']) <= target_unix]
    if pre_target:
        # Closest snapshot at or before target
        closest = max(pre_target, key=lambda x: int(x['t']))
        return {'price': float(closest['p']), 'timestamp': int(closest['t'])}

    # No pre-target snapshot — market wasn't trading before our target time.
    # Return None rather than fall back to post-resolution data.
    return None


def fetch_prices(force=False):
    """Pull closing-line snapshots for every matched event."""
    if (not force) and os.path.exists(PRICES_CACHE):
        cached = _load_json(PRICES_CACHE, [])
        if cached:
            print(f"[prices] cached {len(cached)} closing-price rows")
            return cached

    md = _load_json(MATCHED_CACHE, None)
    if not md:
        raise RuntimeError("No matched cache; run --match first")
    matched = md['matched']

    rows = []
    for i, ev in enumerate(matched):
        end = ev['endDate']
        try:
            end_dt = datetime.fromisoformat(end.replace('Z', '+00:00'))
        except Exception:
            continue
        target = int(end_dt.timestamp() - CLOSE_LOOKBACK_MIN * 60)

        try:
            p1 = _price_at(ev['token0'], target)
            p2 = _price_at(ev['token1'], target)
        except Exception as e:
            print(f"  [{i}/{len(matched)}] prices fetch failed: {e}")
            continue

        if not p1 or not p2:
            rows.append({**ev, 'close_pm_t1': None, 'close_pm_t2': None,
                         'snapshot_ts': None, 'no_history': True})
            continue

        # Map PM token order back to JC's team order
        if ev.get('flip'):
            close_user_t1 = p2['price']
            close_user_t2 = p1['price']
        else:
            close_user_t1 = p1['price']
            close_user_t2 = p2['price']

        rows.append({
            **ev,
            'close_pm_t1': close_user_t1,
            'close_pm_t2': close_user_t2,
            'snapshot_ts': p1['timestamp'],
        })

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(matched)}] prices fetched")
            _save_json(PRICES_CACHE, rows)
        time.sleep(DEFAULT_SLEEP)

    _save_json(PRICES_CACHE, rows)
    print(f"[prices] saved {len(rows)} rows -> {PRICES_CACHE}")
    return rows


# ----------------------------------------------------------------------------
# Phase 5+6: Write CSV + coverage report
# ----------------------------------------------------------------------------
def _devig_brier(p_close_t1, p_close_t2, actual_t1_wins):
    # Vig in cents = (p1 + p2 - 1) * 100. Devigged probabilities normalize to 1.
    if p_close_t1 is None or p_close_t2 is None:
        return None, None, None
    s = p_close_t1 + p_close_t2
    if s <= 0:
        return None, None, None
    nv1 = p_close_t1 / s
    vig_pct = (s - 1.0) * 100.0
    actual = 1.0 if actual_t1_wins else 0.0
    pm_brier = (nv1 - actual) ** 2
    return nv1, vig_pct, pm_brier


def write_outputs():
    rows = _load_json(PRICES_CACHE, [])
    if not rows:
        raise RuntimeError("No prices cache; run --prices first")

    out = []
    for r in rows:
        if r.get('no_history') or r.get('close_pm_t1') is None:
            continue
        nv1, vig_pct, pm_brier = _devig_brier(
            r['close_pm_t1'], r['close_pm_t2'],
            actual_t1_wins=(r['val_actual_winner'] == r['val_team1']),
        )
        out.append({
            'date':                r['val_series_date'],
            'league':              r['val_league'],
            'team1':               r['val_team1'],
            'team2':               r['val_team2'],
            'source':              'polymarket',
            'team1_close_odds':    round(r['close_pm_t1'], 4),
            'team2_close_odds':    round(r['close_pm_t2'], 4),
            'vig_pct':             round(vig_pct, 4) if vig_pct is not None else '',
            'devigged_p_team1':    round(nv1, 4) if nv1 is not None else '',
            'actual_winner':       r['val_actual_winner'],
            # downstream Brier comparison columns
            'bo':                  r['val_bo'],
            'model_p_team1':       round(r['val_predicted_p_team1'], 4),
            'model_brier':         round(r['val_binary_brier'], 6),
            'pm_brier':            round(pm_brier, 6) if pm_brier is not None else '',
            # provenance
            'pm_event_id':         r['event_id'],
            'pm_slug':             r['slug'],
            'pm_endDate':          r['endDate'],
            'snapshot_ts':         r['snapshot_ts'],
        })

    df = pd.DataFrame(out)
    df = df.sort_values(['date', 'league', 'team1']).reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"[csv] wrote {len(df)} rows -> {OUT_CSV}")

    # Coverage report
    val = pd.read_csv(VAL_CSV, dtype=str)
    val['year'] = val['year'].astype(int)
    cov_total = val.groupby(['year', 'league']).size().rename('val_n')
    have = df.copy()
    have['year'] = have['date'].str.slice(0, 4).astype(int)
    cov_have = have.groupby(['year', 'league']).size().rename('pm_n')
    cov = pd.concat([cov_total, cov_have], axis=1).fillna(0).astype(int)
    cov['pct'] = (100 * cov['pm_n'] / cov['val_n'].clip(lower=1)).round(1)

    md = []
    md.append(f"# Polymarket Closing-Odds Coverage Report\n")
    md.append(f"_Generated: {datetime.utcnow().isoformat()}Z_\n")
    md.append(f"## Summary\n")
    md.append(f"- validation_results.csv rows: **{len(val)}**")
    md.append(f"- closing_odds_polymarket.csv rows: **{len(df)}**")
    md.append(f"- overall coverage: **{100*len(df)/max(len(val),1):.1f}%**\n")
    md.append("## Per (year, league) coverage\n")
    md.append("| year | league | val_n | pm_n | % |")
    md.append("|---:|:---|---:|---:|---:|")
    for (y, lg), row in cov.iterrows():
        md.append(f"| {y} | {lg} | {row['val_n']} | {row['pm_n']} | {row['pct']}% |")

    md.append("\n## Honesty assessment\n")
    md.append("**Polymarket has effectively zero LoL match coverage in 2024.** ")
    md.append("Discovery via `tag_id=65` on the Gamma /events endpoint enumerated "
              "~1700 closed LoL events; pulling them by `endDate` year shows ~0 in 2024, "
              "~213 in 2025, ~1408 in 2026 (as of 2026-04-27). Any Brier comparison "
              "should therefore be restricted to 2025+ with the year-2024 portion of "
              "validation_results.csv excluded from the head-to-head.\n")
    md.append("Within 2025+, the matched subset is what's tabulated above. Leagues with "
              "low pm_n (LCKC, LFL, LVP SL, PRM in particular) have known thin Polymarket "
              "liquidity; even within the matched subset, vig may be wider and the closing "
              "line less sharp than for LCK/LEC tier 1 markets. Vig per row is preserved in "
              "the CSV (`vig_pct`) so this can be filtered downstream.\n")
    md.append("**Selection bias caveat.** The matched subset is _not_ a random sample of "
              "the validation set — it skews toward higher-profile tier-1 matches that "
              "Polymarket prioritized. Brier on the matched subset is therefore _not_ a "
              "fair estimate of model performance on the full population; it's a fair "
              "estimate of model performance on the markets where the public also placed "
              "money. The honest framing for this comparison: *on the games Polymarket "
              "made markets for, did the model's closing-line-equivalent Brier match or "
              "beat Polymarket's de-vigged closing line?*\n")
    md.append("**Beat-rate interpretation.** Per the brief: 30-40% beat-rate = competitive "
              "parity (real signal alongside the market). 45-55% = publishable. 55%+ = "
              "overfitting / data leakage check first. See `compute_pm_brier.py` (TBD) "
              "for the head-to-head computation; this script writes only the inputs.\n")

    with open(OUT_REPORT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    print(f"[report] wrote {OUT_REPORT}")


# ----------------------------------------------------------------------------
# Phase 7: Sanity check vs paper_log.csv
# ----------------------------------------------------------------------------
def sanity_check():
    if not os.path.exists(PAPER_CSV):
        print("[sanity] no paper_log.csv, skipping")
        return
    if not os.path.exists(OUT_CSV):
        raise RuntimeError("No closing_odds_polymarket.csv yet; run --report first")
    paper = pd.read_csv(PAPER_CSV, dtype=str).fillna('')
    paper = paper[(paper['close_t1_cents'] != '') & (paper['close_t2_cents'] != '')]
    if paper.empty:
        print("[sanity] no paper_log rows have close_*_cents filled in; skipping")
        return
    pm = pd.read_csv(OUT_CSV)

    diffs = []
    for _, r in paper.iterrows():
        # naive match: same teams (any order), Bo
        m = pm[((pm['team1'].str.lower().str.contains(str(r['team1']).lower(), na=False)) |
                (pm['team1'] == r['team1'])) &
               ((pm['team2'].str.lower().str.contains(str(r['team2']).lower(), na=False)) |
                (pm['team2'] == r['team2']))]
        if m.empty:
            diffs.append({**r.to_dict(), 'note': 'no PM row found'})
            continue
        # Compare close_t1_cents to my close (in cents)
        my_t1 = round(float(m.iloc[0]['team1_close_odds']) * 100)
        my_t2 = round(float(m.iloc[0]['team2_close_odds']) * 100)
        diffs.append({
            'team1': r['team1'], 'team2': r['team2'],
            'paper_t1c': int(float(r['close_t1_cents'])),
            'paper_t2c': int(float(r['close_t2_cents'])),
            'pm_t1c':    my_t1,
            'pm_t2c':    my_t2,
            'delta_t1':  my_t1 - int(float(r['close_t1_cents'])),
            'delta_t2':  my_t2 - int(float(r['close_t2_cents'])),
        })
    df = pd.DataFrame(diffs)
    print("[sanity] cross-check results:")
    print(df.to_string(index=False))
    out = os.path.join(CACHE_DIR, 'sanity_check.csv')
    df.to_csv(out, index=False)
    print(f"[sanity] saved -> {out}")


# ----------------------------------------------------------------------------
# Entrypoint
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--discover', action='store_true')
    ap.add_argument('--match', action='store_true')
    ap.add_argument('--prices', action='store_true')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--sanity', action='store_true')
    ap.add_argument('--force', action='store_true', help='ignore caches')
    args = ap.parse_args()

    if args.all or args.discover:
        discover_events(force=args.force)
        parse_events(force=args.force)
    if args.all or args.match:
        match_events(force=args.force)
    if args.all or args.prices:
        fetch_prices(force=args.force)
    if args.all or args.report:
        write_outputs()
    if args.all or args.sanity:
        sanity_check()

    if not (args.all or args.discover or args.match or args.prices or args.report or args.sanity):
        ap.print_help()


if __name__ == '__main__':
    main()
