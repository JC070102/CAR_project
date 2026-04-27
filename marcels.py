"""
marcels.py — Project player CAR using historical multi-year shrinkage.

Inspired by Tom Tango's Marcels projection system from baseball sabermetrics.
Adapted for League of Legends pro play with the following choices:

- Time index:    Calendar years (full-year datasets per player)
- Year weights:  5 / 3 / 1 (most recent year heaviest)
- Shrinkage to:  Median CAR for the role, within current league-year
- R constant:    40 GP equivalent (the "halfway point" of trust)
- Cross-region:  Hard reset — new region = no carry-forward history
- Rookies:       Pure shrinkage to role median, GP-weighted by current year only
"""
import pandas as pd
import numpy as np


# ============================================================================
# CONFIGURATION
# ============================================================================

# Year weights: most recent = 5, previous = 3, two-years-prior = 1.
YEAR_WEIGHTS = (5, 3, 1)

# Regression constant: GP at which observed CAR gets equal weight to role mean.
DEFAULT_R = 40

# Shrinkage target: 'median' (robust to outliers), 'mean', or 'replacement'.
SHRINKAGE_TARGET = 'median'

# League tiers — used to apply a cross-tier discount when pulling history.
# Tier 1 = top professional level. Tier 2/3 = developmental/secondary leagues.
# Same-tier history is full weight; cross-tier history is discounted to reflect
# the strength differential. Discount is symmetric (applies in both directions).
LEAGUE_TIERS = {
    'LCK':    1,
    'LCK CL': 2,
    'LEC':    2,
    'LCS':    2,
    'CBLOL':  3,
    'LCP':    3,
    # NEW (2026-04): EU regional tier-3 leagues. Same-tier with each other
    # (1:1 player transfers within the LFL/PRM/LES ecosystem). Cross-tier
    # vs LEC gets 0.5x discount via the TIER_DISCOUNT mechanism.
    'LFL':    3,
    'PRM':    3,
    'LES':    3,    # display name (raw 'LVP SL' is renamed via LEAGUE_RENAME)
}

# Discount factor per tier-step difference. With factor 0.5:
#   same tier    → weight × 1.0
#   1 tier apart → weight × 0.5
#   2 tiers apart → weight × 0.25
TIER_DISCOUNT = 0.5


# ============================================================================
# CORE PROJECTION
# ============================================================================

def get_role_shrinkage_target(master_df, region, league, year, role, method='median'):
    """
    Compute the shrinkage target for a role within a specific league-year.
    
    This is the value that low-GP players get pulled toward. We compute it
    within the *current* league-year context (not historical) because that's
    the universe the player is being projected into.
    
    Args:
        master_df: full master_players DataFrame
        region:    e.g. 'Korea'
        league:    e.g. 'LCK'
        year:      e.g. 2024
        role:      e.g. 'Mid'
        method:    'median', 'mean', or 'replacement'
    
    Returns:
        Float: the role-typical CAR value to shrink toward.
    """
    pool = master_df[
        (master_df['Region'] == region) &
        (master_df['League'] == league) &
        (master_df['Year'] == year) &
        (master_df['Pos'] == role)
    ]
    
    if len(pool) == 0:
        return 0.0  # fallback — shouldn't happen with full master
    
    if method == 'median':
        return pool['WAR'].median()
    elif method == 'mean':
        return pool['WAR'].mean()
    elif method == 'replacement':
        # Replacement CAR = 25th percentile (consistent with lol_war.py's REPLACEMENT_QUANTILE)
        return pool['WAR'].quantile(0.25)
    else:
        raise ValueError(f"Unknown shrinkage method: {method}")


def get_player_history(master_df, player, role, region, current_year, n_years=3):
    """
    Pull a player's intra-region history for the n_years preceding current_year.
    
    Returns rows in temporal order (oldest first) so we can apply weights cleanly.
    Filters to same region (hard reset on cross-region transfers).
    """
    history = master_df[
        (master_df['Player'] == player) &
        (master_df['Pos'] == role) &
        (master_df['Region'] == region) &  # HARD RESET: same region only
        (master_df['Year'] < current_year) &
        (master_df['Year'] >= current_year - n_years)
    ].sort_values('Year')
    
    return history


def project_car(observed_war, observed_gp, history_df, role_mean, R=DEFAULT_R,
                year_weights=YEAR_WEIGHTS, current_year=None,
                target_league=None, league_tiers=None, tier_discount=TIER_DISCOUNT):
    """
    Compute Marcels-projected CAR.
    
    Formula (full multi-year version):
    
        proj = (w₁·WAR₁·GP₁ + w₂·WAR₂·GP₂ + w₃·WAR₃·GP₃ + role_mean × R)
               ─────────────────────────────────────────────────────────
                w₁·GP₁ + w₂·GP₂ + w₃·GP₃ + R
    
    Where year 1 = current observed, year 2 = last year, year 3 = two years ago.
    Missing years contribute zero to numerator and denominator (no fake data).
    
    If target_league and league_tiers are provided, historical rows from a
    different tier than the projection target receive a discount applied to
    their weight: weight × (tier_discount ** |tier_diff|). This reflects the
    fact that a CAR earned in a weaker league does not translate 1:1 to a
    stronger league projection (and vice versa).
    
    Args:
        observed_war:    current-year observed WAR (np.nan to skip)
        observed_gp:     current-year observed GP
        history_df:      DataFrame of prior-year rows (must include 'League' col)
        role_mean:       shrinkage target value
        R:               regression constant
        year_weights:    tuple (current, last, prior, ...)
        current_year:    year we're projecting into
        target_league:   league we're projecting INTO (for tier comparison)
        league_tiers:    dict mapping league name → tier number
        tier_discount:   factor applied per tier-step difference (default 0.5)
    
    Returns:
        dict with: proj_war, effective_gp, hist_gp_used, splits_used
    """
    w_current, *w_history = year_weights
    
    numer = 0.0
    denom = 0.0
    hist_gp_used = 0
    splits_used = 0
    
    # Current year contribution (current is by definition same tier — no discount)
    if not pd.isna(observed_war) and observed_gp > 0:
        numer += w_current * observed_war * observed_gp
        denom += w_current * observed_gp
        splits_used += 1
    
    # Historical contributions
    if current_year is not None and len(history_df) > 0:
        history_recent_first = history_df.sort_values('Year', ascending=False)
        for offset, (_, row) in enumerate(history_recent_first.iterrows(), start=1):
            if offset > len(w_history):
                break
            
            year_diff = current_year - row['Year']
            
            if year_diff > offset:
                if year_diff - 1 < len(w_history):
                    w = w_history[year_diff - 1]
                else:
                    continue
            else:
                w = w_history[offset - 1]
            
            # Tier discount: if history league is a different tier from projection target,
            # discount the weight by tier_discount^|tier_difference|
            if target_league is not None and league_tiers is not None:
                src_tier = league_tiers.get(row['League'], None)
                tgt_tier = league_tiers.get(target_league, None)
                if src_tier is not None and tgt_tier is not None and src_tier != tgt_tier:
                    tier_steps = abs(src_tier - tgt_tier)
                    w = w * (tier_discount ** tier_steps)
            
            numer += w * row['WAR'] * row['GP']
            denom += w * row['GP']
            hist_gp_used += int(row['GP'])
            splits_used += 1
    
    # Shrinkage component
    numer += role_mean * R
    denom += R
    
    proj = numer / denom if denom > 0 else role_mean
    
    return {
        'proj_war': proj,
        'effective_gp': denom,  # this represents the "reliability weight" of the projection
        'hist_gp_used': hist_gp_used,
        'splits_used': splits_used,
    }


# ============================================================================
# BATCH PROJECTION OVER FULL MASTER
# ============================================================================

def add_projections_to_master(master_df, R=DEFAULT_R, year_weights=YEAR_WEIGHTS,
                               shrinkage_method='median', include_current=True):
    """
    For every (player, role, year) in the master, compute its projected CAR.
    
    Two modes:
    
    1. include_current=True (DEFAULT): "Best current estimate of true skill"
       Projection includes the row's own observed CAR weighted by year_weights[0],
       plus prior years weighted by remaining year_weights, plus shrinkage to role mean.
       Rookies/transfers get a smooth gradient: their observed CAR is partially trusted
       in proportion to GP, anchored toward role median when GP is small.
       This is the right projection for live-season estimation.
    
    2. include_current=False: "As-of prediction" — what we'd predict BEFORE the year
       started, using only prior-year data. Rookies/transfers project exactly to role
       median because there's no prior data. This is the right projection for
       retrospective validation tests of "did last year's data predict this year's?"
    
    Adds these columns to the output:
        proj_WAR              — projected WAR for the player
        proj_effective_gp     — total weighted GP behind the projection (≥ R always)
        proj_hist_gp_used     — historical GP factored in (excludes current year)
        proj_splits_used      — count of split-years that fed the projection
        cross_region_first    — True if first year in this region (no carry-forward)
        shrinkage_target_used — the role median used as shrinkage target
    """
    out = master_df.copy()
    
    # Pre-compute role medians per (region, league, year, role) for efficiency
    print(f"Computing role medians for shrinkage targets... (include_current={include_current})")
    role_medians = (master_df
                    .groupby(['Region', 'League', 'Year', 'Pos'])['WAR']
                    .median()
                    .to_dict())
    
    # Iterate over every row; for each, compute projection
    proj_results = []
    for idx, row in master_df.iterrows():
        player = row['Player']
        role = row['Pos']
        region = row['Region']
        league = row['League']
        year = row['Year']
        
        target_key = (region, league, year, role)
        role_mean = role_medians.get(target_key, 0.0)
        
        # Pull intra-region history (HARD RESET on cross-region)
        history = get_player_history(
            master_df, player, role, region, year, n_years=len(year_weights) - 1
        )
        
        # Cross-region detection
        ever_other_region = master_df[
            (master_df['Player'] == player) &
            (master_df['Pos'] == role) &
            (master_df['Region'] != region) &
            (master_df['Year'] < year)
        ]
        ever_this_region = master_df[
            (master_df['Player'] == player) &
            (master_df['Pos'] == role) &
            (master_df['Region'] == region) &
            (master_df['Year'] < year)
        ]
        cross_region_first = (len(ever_other_region) > 0 and len(ever_this_region) == 0)
        
        # Pass current observed values if include_current; otherwise nan to skip them
        if include_current:
            obs_war = row['WAR']
            obs_gp = row['GP']
        else:
            obs_war = np.nan
            obs_gp = 0
        
        result = project_car(
            observed_war=obs_war,
            observed_gp=obs_gp,
            history_df=history,
            role_mean=role_mean,
            R=R,
            year_weights=year_weights,
            current_year=year,
            target_league=league,
            league_tiers=LEAGUE_TIERS,
            tier_discount=TIER_DISCOUNT,
        )
        
        proj_results.append({
            'proj_WAR': round(result['proj_war'], 3),
            'proj_effective_gp': round(result['effective_gp'], 1),
            'proj_hist_gp_used': result['hist_gp_used'],
            'proj_splits_used': result['splits_used'],
            'cross_region_first': cross_region_first,
            'shrinkage_target_used': round(role_mean, 3),
        })
    
    proj_df = pd.DataFrame(proj_results, index=master_df.index)
    return pd.concat([out, proj_df], axis=1)
