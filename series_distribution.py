"""
series_distribution.py — Convert series win probability to per-game probability
and a full distribution over series outcomes.

Useful for:
  - Map handicap markets: P(team1 covers -1.5 maps), P(team1 covers +1.5 maps)
  - Total maps O/U: P(over 3.5 maps), P(under 3.5 maps)
  - Specific score markets: P(3-0), P(3-1), P(3-2), etc.

Assumption: each game in a series is i.i.d. with the same per-game win
probability p_game. This is an approximation — it ignores side selection,
champion pool shifts, and momentum — but is the standard first-cut model
used by sportsbooks for LoL handicap pricing.

Self-contained module. No project dependencies. Safe to import from anywhere.

Quick reference:
  series_win_prob(p_game, bo)        # P(team1 wins series) given per-game p
  series_to_game_p(p_series, bo)     # invert: solve for per-game p
  outcome_distribution(p_game, bo)   # full distribution: list of (a, b, prob)
  handicap_prob(p_game, bo, h)       # P(team1 covers map handicap h)
  over_under_prob(p_game, bo, t)     # (P_over_t, P_under_t)
  exact_score_prob(p_game, bo, a, b) # P(series ends a-b for team1)
"""
from math import comb

try:
    from scipy.optimize import brentq
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


# ── core math ─────────────────────────────────────────────────────────────────

def _wins_needed(bo):
    """Games needed to win a Bo-N series."""
    return (bo + 1) // 2


def series_win_prob(p_game, bo):
    """
    P(team1 wins a Bo-N series) given p_game = P(team1 wins one game).

    The series ends when team1 reaches `wins_needed` wins. For each
    possible loss count k = 0..wins_needed-1, team1 wins in exactly
    wins_needed + k games, and the last game is necessarily a team1 win.
    """
    if p_game <= 0.0:
        return 0.0
    if p_game >= 1.0:
        return 1.0
    n = _wins_needed(bo)
    total = 0.0
    for k in range(n):
        total += comb(n - 1 + k, k) * (p_game ** n) * ((1 - p_game) ** k)
    return total


def series_to_game_p(p_series, bo):
    """
    Inverse of series_win_prob: given P(team1 wins series), solve for p_game.

    Uses scipy.optimize.brentq if available, falls back to bisection.
    series_win_prob is strictly monotonic in p_game so the inverse is unique.
    """
    if p_series <= 0.0:
        return 0.0
    if p_series >= 1.0:
        return 1.0
    if bo == 1:
        return p_series  # trivially equal for Bo1

    f = lambda p: series_win_prob(p, bo) - p_series
    if _HAS_SCIPY:
        return float(brentq(f, 1e-9, 1 - 1e-9, xtol=1e-9))

    # Manual bisection fallback
    lo, hi = 1e-9, 1 - 1e-9
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ── outcome distribution ──────────────────────────────────────────────────────

def outcome_distribution(p_game, bo):
    """
    Full distribution of series outcomes given p_game and Bo length.

    Returns: list of dicts with keys {team1_wins, team2_wins, total_games, p}.
    The probabilities sum to 1.0.

    Bo1: [(1,0), (0,1)]
    Bo3: [(2,0), (2,1), (1,2), (0,2)]
    Bo5: [(3,0), (3,1), (3,2), (2,3), (1,3), (0,3)]
    """
    n = _wins_needed(bo)
    p = p_game
    q = 1 - p
    outcomes = []

    # Team1 wins n-k where k = 0, 1, ..., n-1 losses
    for k in range(n):
        prob = comb(n - 1 + k, k) * (p ** n) * (q ** k)
        outcomes.append({
            'team1_wins':  n,
            'team2_wins':  k,
            'total_games': n + k,
            'p':           prob,
        })

    # Team2 wins n-k where k = team1's wins
    for k in range(n):
        prob = comb(n - 1 + k, k) * (q ** n) * (p ** k)
        outcomes.append({
            'team1_wins':  k,
            'team2_wins':  n,
            'total_games': n + k,
            'p':           prob,
        })

    return outcomes


def exact_score_prob(p_game, bo, team1_wins, team2_wins):
    """P(series ends with team1 winning team1_wins games, team2 team2_wins games)."""
    for o in outcome_distribution(p_game, bo):
        if o['team1_wins'] == team1_wins and o['team2_wins'] == team2_wins:
            return o['p']
    return 0.0  # impossible score


# ── handicap and O/U ──────────────────────────────────────────────────────────

def handicap_prob(p_game, bo, handicap):
    """
    P(team1 covers a map handicap).

    Convention: handicap is added to team1's win count for cover purposes.
      handicap = -1.5  →  team1 must win by 2+ maps (e.g. 3-0 or 3-1 in Bo5)
      handicap = +1.5  →  team1 covers if (team2_wins - team1_wins) <= 1
                          (i.e. loses by 1 map at most)

    Uses strict inequality (handicaps are typically half-points so no ties).
    For integer handicaps with possible push, use exact_score_prob to enumerate.
    """
    p_cover = 0.0
    for o in outcome_distribution(p_game, bo):
        if (o['team1_wins'] + handicap) > o['team2_wins']:
            p_cover += o['p']
    return p_cover


def over_under_prob(p_game, bo, threshold):
    """
    Returns (P_over, P_under) for total maps played.

      threshold = 3.5 in a Bo5  →  over = series goes to 4+ maps
                                   under = sweep (3-0 or 0-3, 3 maps total)

    Half-point thresholds eliminate pushes. For integer thresholds, P_over
    is strictly greater than threshold.
    """
    p_over = 0.0
    p_under = 0.0
    for o in outcome_distribution(p_game, bo):
        if o['total_games'] > threshold:
            p_over += o['p']
        else:
            p_under += o['p']
    return p_over, p_under


# ── pricing helper (for paper-trading workflow) ───────────────────────────────

def implied_prob_to_decimal(decimal_odds):
    """Decimal odds → implied probability (no vig adjustment)."""
    return 1.0 / decimal_odds


def edge_vs_market(model_p, market_p):
    """
    Multiplicative edge: how much your model's probability exceeds the market's.
    Positive = your model thinks the bet is undervalued.
    """
    return (model_p - market_p) / market_p


def kelly_fraction(model_p, decimal_odds, fraction=0.25):
    """
    Kelly stake as a fraction of bankroll.

    fraction=1.0 is full Kelly (theoretically optimal but high variance).
    fraction=0.25 (default) is quarter-Kelly — common, much safer.

    Returns 0 if no edge.
    """
    b = decimal_odds - 1.0  # net odds
    p = model_p
    q = 1.0 - p
    f_full = (b * p - q) / b
    if f_full <= 0:
        return 0.0
    return f_full * fraction


# ── demo / smoke-test ─────────────────────────────────────────────────────────

def _demo():
    """Print a small sanity check for Bo5 and Bo3."""
    print("=" * 64)
    print("series_distribution.py — demo")
    print("=" * 64)

    for p_series, bo in [(0.55, 5), (0.70, 5), (0.55, 3), (0.85, 3)]:
        p_game = series_to_game_p(p_series, bo)
        print(f"\nBo{bo}, P(team1 wins series) = {p_series:.2f}")
        print(f"  -> implied per-game P(team1) = {p_game:.4f}")
        print(f"  Outcome distribution:")
        for o in outcome_distribution(p_game, bo):
            tag = ' (team1 wins)' if o['team1_wins'] > o['team2_wins'] else ''
            print(f"    {o['team1_wins']}-{o['team2_wins']}  "
                  f"({o['total_games']} maps): {o['p']:.4f}{tag}")
        # Common markets
        if bo == 5:
            ph_15 = handicap_prob(p_game, bo, -1.5)
            ph_25 = handicap_prob(p_game, bo, -2.5)
            po, pu = over_under_prob(p_game, bo, 3.5)
            print(f"  P(team1 -1.5 maps)  = {ph_15:.4f}")
            print(f"  P(team1 -2.5 maps)  = {ph_25:.4f}  (3-0 sweep only)")
            print(f"  P(over 3.5 maps)    = {po:.4f}")
            print(f"  P(under 3.5 maps)   = {pu:.4f}")
        elif bo == 3:
            ph = handicap_prob(p_game, bo, -1.5)
            po, pu = over_under_prob(p_game, bo, 2.5)
            print(f"  P(team1 -1.5 maps)  = {ph:.4f}  (2-0 sweep)")
            print(f"  P(over 2.5 maps)    = {po:.4f}")

    # Verify probabilities sum to 1
    print(f"\nSanity: distribution sums to 1.0:")
    for bo in [1, 3, 5]:
        for p in [0.2, 0.5, 0.8]:
            total = sum(o['p'] for o in outcome_distribution(p, bo))
            print(f"  Bo{bo}, p_game={p:.1f}: sum = {total:.10f}")


if __name__ == '__main__':
    _demo()
