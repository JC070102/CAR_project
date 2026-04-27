"""
betting_engine.py — Self-contained bet decision and sizing engine.

Implements a four-layer dynamic Kelly framework:

  1. Edge floor          — skip bet if edge < threshold (default 3%)
  2. Base Kelly          — derived from overall model Brier (better Brier = larger fraction)
  3. Strength multiplier — scale by league + Bo where the model has more or less edge
  4. Confidence multiplier — reduce when prediction has model-flagged uncertainty
  5. Bankroll cap        — hard ceiling on any single bet (default 5%)

No external dependencies beyond stdlib + math. Safe to import anywhere.

Design philosophy: same edge percentage means very different Kelly stake depending
on WHERE the edge is. An LCK Bo3 prediction with no flags is far more reliable than
an LCS Bo1 prediction with two flags. Multipliers reflect this empirically.

The multipliers below are calibrated from the 1,348-series validation dataset
(per-league β applied). Re-tune them after you have ~100 paper bets.
"""
import math


# ── core math ─────────────────────────────────────────────────────────────────

def implied_prob(decimal_odds):
    """Decimal odds → implied probability (raw, includes vig)."""
    if decimal_odds <= 1.0:
        raise ValueError(f"Invalid decimal odds: {decimal_odds}")
    return 1.0 / decimal_odds


def no_vig_prob(odds_team1, odds_team2):
    """
    Strip vig from two-sided market. Returns (p_team1_no_vig, p_team2_no_vig).
    Uses the standard normalization method (each prob / total).
    """
    p1_raw = implied_prob(odds_team1)
    p2_raw = implied_prob(odds_team2)
    total = p1_raw + p2_raw
    return (p1_raw / total, p2_raw / total)


def kelly_full(model_p, decimal_odds):
    """
    Full Kelly fraction: f = (b·p - q) / b   where b = decimal_odds - 1.
    Returns 0 if no edge (negative or zero EV).
    """
    b = decimal_odds - 1.0
    p = model_p
    q = 1.0 - p
    if b <= 0:
        return 0.0
    f = (b * p - q) / b
    return max(0.0, f)


# ── dynamic Kelly multipliers ─────────────────────────────────────────────────
# Calibrated from 1,348-series validation dataset (per-league β applied).
# Re-evaluate these after you accumulate ~100 paper bets and recheck per-bin
# realized Brier vs predicted.

# Base Kelly fraction as a function of overall validation Brier.
# Lower Brier (better model) → larger fraction. See sources.md for derivation.
def base_kelly_fraction(brier):
    """
    Map model's overall Brier to a base Kelly fraction.
    Below 0.16 capped at 0.5 (half Kelly).
    Above 0.25 returns 0 (don't bet at all).
    """
    if brier >= 0.25:
        return 0.0
    if brier <= 0.16:
        return 0.50
    # Linear interp: 0.25 → 0, 0.16 → 0.50
    return 0.50 * (0.25 - brier) / (0.25 - 0.16)


# Per-league multiplier. >1 = league we're confident in; <1 = league we're shakier on.
# Updated 2026-04-27 after EU regional integration + recalibration on n=2456 series.
LEAGUE_MULTIPLIER = {
    # Top tier — best discrimination, ride this hard
    'LCK':    1.40,   # Brier 0.167 — model genuinely understands LCK
    'LCP':    1.30,   # Brier 0.173, n=91 — strong but smaller sample
    # Solid tier — comparable Brier to original LEC/LCS baseline
    'LFL':    1.00,   # NEW — Brier 0.213, comparable to LEC/LCS
    'LCS':    1.00,   # Brier 0.214, improved with more data
    'LEC':    0.95,   # Brier 0.216 — slight reduction from EU regional ripple
    # Medium tier — modest signal
    'LES':    0.80,   # NEW — Brier 0.219 (raw 'LVP SL')
    'LVP SL': 0.80,   # alias for raw league code
    'LCK CL': 0.75,   # Brier 0.220 — dev league, high variance
    # Weak tier — heavily discounted
    'PRM':    0.65,   # NEW — Brier 0.222, weakest β=0.607, high roster turnover
    'CBLOL':  0.50,   # REDUCED from 0.85 — kitchen-sink baseline beats us in CBLOL
                       # (structural resolution problem; consider 0.0 to skip entirely)
}
LEAGUE_MULTIPLIER_DEFAULT = 0.70   # unknown league — be conservative


# Per-Bo multiplier.
BO_MULTIPLIER = {
    1: 0.60,   # single-game variance dominates; small Bo1 stake even on big edge
    3: 1.20,   # best signal-to-noise; bet bigger
    5: 1.00,   # decent but small validation sample so neutral
}


# Confidence flag multiplier — number of flagged players summed across both teams.
def flag_multiplier(num_flags):
    """0 flags → 1.0;  1 → 0.70;  2 → 0.50;  3+ → 0.30"""
    if num_flags <= 0:
        return 1.00
    if num_flags == 1:
        return 0.70
    if num_flags == 2:
        return 0.50
    return 0.30


# Hard caps and floors
DEFAULT_EDGE_FLOOR = 0.03      # skip if edge < 3%
DEFAULT_BANKROLL_CAP = 0.05    # never stake more than 5% of bankroll
KELLY_OUTPUT_CAP = 0.50        # hard cap on combined Kelly fraction


# ── decision engine ──────────────────────────────────────────────────────────

def evaluate_bet(
    model_p,
    decimal_odds,
    bankroll,
    *,
    odds_other_side=None,
    league=None,
    bo=None,
    num_flags=0,
    overall_brier=0.20,
    edge_floor=DEFAULT_EDGE_FLOOR,
    bankroll_cap=DEFAULT_BANKROLL_CAP,
):
    """
    Evaluate a potential bet and return a sizing recommendation.

    Required:
      model_p       — your model's probability the side wins
      decimal_odds  — market decimal odds for the side you'd bet on
      bankroll      — current bankroll value (in your unit, e.g. dollars)

    Optional context (better recs when provided):
      odds_other_side — opposing side's decimal odds (lets us strip vig properly)
      league          — display league name ('LCK', 'LEC', 'CBLOL', etc.)
      bo              — 1 / 3 / 5
      num_flags       — total confidence flags across both teams' starters
      overall_brier   — your model's validation Brier (default 0.20 ≈ current)

    Returns a dict with the full reasoning, suitable for logging and review.
    """
    # 1. Compute no-vig market probability
    if odds_other_side is not None:
        p_market, _ = no_vig_prob(decimal_odds, odds_other_side)
        vig_note = f"no-vig (paired with {odds_other_side})"
    else:
        p_market = implied_prob(decimal_odds)
        vig_note = "raw implied (vig included; pass odds_other_side to strip)"

    # 2. Edge calculation
    edge_pct = (model_p - p_market) / p_market if p_market > 0 else 0.0

    # 3. Edge floor check
    if edge_pct < edge_floor:
        return {
            'should_bet':       False,
            'p_market_no_vig':  round(p_market, 4),
            'edge_pct':         round(edge_pct, 4),
            'stake':            0.0,
            'stake_pct':        0.0,
            'rationale':        f"Edge {edge_pct:.1%} below floor {edge_floor:.1%}; skipping.",
        }

    # 4. Compute Kelly fraction with all multipliers
    f_full = kelly_full(model_p, decimal_odds)
    base   = base_kelly_fraction(overall_brier)
    lg_m   = LEAGUE_MULTIPLIER.get(league, LEAGUE_MULTIPLIER_DEFAULT) if league else 1.0
    bo_m   = BO_MULTIPLIER.get(bo, 1.0) if bo else 1.0
    fl_m   = flag_multiplier(num_flags)

    fraction = base * lg_m * bo_m * fl_m
    fraction = min(fraction, KELLY_OUTPUT_CAP)
    f_kelly  = f_full * fraction

    # 5. Bankroll cap
    f_capped = min(f_kelly, bankroll_cap)
    cap_triggered = f_kelly > bankroll_cap

    stake = round(bankroll * f_capped, 2)

    rationale = (
        f"Edge {edge_pct:.1%} ({vig_note}) | "
        f"Full Kelly {f_full:.3f} | "
        f"Base {base:.2f} (Brier {overall_brier:.3f}) "
        f"x League {lg_m:.2f} ({league or 'unknown'}) "
        f"x Bo {bo_m:.2f} (Bo{bo or '?'}) "
        f"x Flags {fl_m:.2f} ({num_flags}) "
        f"= effective fraction {fraction:.3f} -> stake fraction {f_capped:.4f}"
    )
    if cap_triggered:
        rationale += f" [bankroll cap triggered: would have been {f_kelly:.4f}]"

    return {
        'should_bet':       True,
        'p_market_no_vig':  round(p_market, 4),
        'p_model':          round(model_p, 4),
        'edge_pct':         round(edge_pct, 4),
        'full_kelly':       round(f_full, 4),
        'base_fraction':    round(base, 4),
        'league_mult':      lg_m,
        'bo_mult':          bo_m,
        'flag_mult':        fl_m,
        'effective_fraction': round(fraction, 4),
        'stake_fraction':   round(f_capped, 4),
        'stake':            stake,
        'cap_triggered':    cap_triggered,
        'rationale':        rationale,
    }


# ── demo / smoke test ─────────────────────────────────────────────────────────

def _print_decision(label, **kwargs):
    print(f"\n--- {label} ---")
    print(f"  Inputs: {kwargs}")
    out = evaluate_bet(**kwargs)
    print(f"  -> should_bet: {out['should_bet']}, stake: ${out['stake']}")
    print(f"  Rationale: {out['rationale']}")


def _demo():
    print("=" * 72)
    print("betting_engine.py — demo")
    print("=" * 72)

    BR = 10000  # $10k paper bankroll

    # Strong play: LCK Bo3, model 65%, market 55%, no flags
    _print_decision(
        "LCK Bo3, big edge, no flags",
        model_p=0.65, decimal_odds=1.85, odds_other_side=2.05, bankroll=BR,
        league='LCK', bo=3, num_flags=0, overall_brier=0.20,
    )

    # Same bet, two flags
    _print_decision(
        "LCK Bo3, big edge, 2 flags",
        model_p=0.65, decimal_odds=1.85, odds_other_side=2.05, bankroll=BR,
        league='LCK', bo=3, num_flags=2, overall_brier=0.20,
    )

    # CBLOL Bo1 with same edge
    _print_decision(
        "CBLOL Bo1, same edge",
        model_p=0.65, decimal_odds=1.85, odds_other_side=2.05, bankroll=BR,
        league='CBLOL', bo=1, num_flags=0, overall_brier=0.20,
    )

    # Marginal edge below floor
    _print_decision(
        "LCK Bo3, tiny edge (skip)",
        model_p=0.55, decimal_odds=1.91, odds_other_side=1.91, bankroll=BR,
        league='LCK', bo=3, num_flags=0, overall_brier=0.20,
    )

    # Underdog play with huge multiplier (low cents = big payout per dollar)
    _print_decision(
        "LCK Bo3, underdog edge (model 25%, market 12%)",
        model_p=0.25, decimal_odds=8.0, odds_other_side=1.13, bankroll=BR,
        league='LCK', bo=3, num_flags=0, overall_brier=0.20,
    )

    # Bankroll cap test: huge edge that would Kelly to 8%
    _print_decision(
        "LCK Bo3, massive edge (cap should trigger)",
        model_p=0.85, decimal_odds=2.20, odds_other_side=1.83, bankroll=BR,
        league='LCK', bo=3, num_flags=0, overall_brier=0.16,
    )


if __name__ == '__main__':
    _demo()
