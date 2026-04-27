"""
team_strength.py — Compute hybrid Team Strength scores for series prediction.

    Team_Strength(team) = 0.666 × z(Projected_Team_WAR)
                        + 0.334 × Macro_Score

    Macro_Score(team) =
        0.20 × z(gold_diff_15_to_20)
      + 0.20 × z(xp_diff_15_to_20)
      + 0.30 × z(gold_diff_20_to_25)
      + 0.30 × z(xp_diff_20_to_25)

All z-scores computed within league-year.
"""
import os
import sys

import pandas as pd
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from build_new_master import (
    build_player_team_for_slice, finalize,
    LEAGUE_RENAME, TEAM_RENAMES,
    GP_FLOOR_DEFAULT, AVG_SHARE_THRESHOLD,
)

# ── locked config ────────────────────────────────────────────────────────────
MARCELS_R       = 60
MARCELS_WEIGHTS = (5, 2, 1)

# Macro signal weights (spec-locked for v1)
_MACRO_W = {
    'gold_diff_1520': 0.20,
    'xp_diff_1520':   0.20,
    'gold_diff_2025': 0.30,
    'xp_diff_2025':   0.30,
}

# Recency weighting for macro signal — exponential decay by game number.
# half_life=N means a game played N games ago contributes 50% of the weight
# of the most recent game. None disables decay (flat-mean original behavior).
# Half-life of 30 games is a soft default: the previous split is weighted ~50%
# of the current split for a team playing ~30 games per split.
MACRO_HALF_LIFE = 30

# ── strength composition weights — empirically optimized via grid search ─────
# grid_search_weights.py on the 1348-series component-rich validation set found
# w_car = 0.50 minimizes Brier (was 0.666 originally — the original spec was a
# starting guess, the data preferred a 50/50 split). Curve is flat between
# 0.40-0.55, so no need to over-tune; bigger Brier gains are elsewhere.
CAR_WEIGHT   = 0.50
MACRO_WEIGHT = 0.50

# ── logistic scale (β) — calibrated from validation harness at w_car=0.50 ────
# Per-league fit + 50/50 weights drives Brier from naive 0.25 down to 0.20.
# Higher β = steeper curve = more confident predictions on the same delta.
# Re-run calibrate_beta.py after any harness re-run that changes strengths.
BETA = 0.837  # global fallback when league is unknown / cross-league match

# Updated 2026-04-27 after EU regional integration (LFL/PRM/LES added).
# Values from calibrate_beta.py on n=2456 series across 2024-2026.
# LogLik-fit and Brier-fit agree within 0.05 for all leagues — calibration robust.
BETA_PER_LEAGUE = {
    'CBLOL':  0.697,
    'LCK':    1.331,    # was 1.371; slight drop with more data
    'LCK CL': 0.687,    # was 0.674; minor shift
    'LCP':    1.601,    # was 1.804; convergence with more 2026 data
    'LCS':    0.791,    # was 0.729; meaningful increase with more data
    'LEC':    0.760,    # was 0.803; ripple from EU regional addition (acceptable)
    # NEW EU regional leagues:
    'LFL':    0.801,
    'LVP SL': 0.819,    # raw league code; LEAGUE_RENAME maps to display 'LES'
    'LES':    0.819,    # alias for display name lookup
    'PRM':    0.607,
}


def get_beta(league=None, league2=None):
    """
    Look up beta for a prediction.

    league:  display league name of team1 (e.g. 'LCK', 'LEC')
    league2: optional display league of team2 — for cross-league matches,
             return the average of both leagues' betas.

    Falls back to global BETA when league is unknown.
    """
    if league is None:
        return BETA
    b1 = BETA_PER_LEAGUE.get(league, BETA)
    if league2 is None or league2 == league:
        return b1
    b2 = BETA_PER_LEAGUE.get(league2, BETA)
    return 0.5 * (b1 + b2)


# ── utilities ────────────────────────────────────────────────────────────────

def _zscore(s):
    """z-score a Series, NaN-safe. Returns zeros if std == 0."""
    s = pd.to_numeric(s, errors='coerce')
    sd = s.std()
    if sd == 0 or pd.isna(sd):
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / sd


# ── macro signal ─────────────────────────────────────────────────────────────

def _weighted_mean(values, weights):
    """NaN-safe weighted mean. Drops rows where value is NaN."""
    v = pd.to_numeric(values, errors='coerce')
    mask = v.notna()
    if not mask.any():
        return np.nan
    v = v[mask]; w = weights[mask]
    if w.sum() == 0:
        return np.nan
    return (v * w).sum() / w.sum()


def compute_macro_scores_for_league_year(per_game_df, raw_league, year,
                                         half_life=None):
    """
    Return a DataFrame (Team, League, Year, gold_diff_1520, xp_diff_1520,
    gold_diff_2025, xp_diff_2025, Macro_Score) for one raw-league/year slice.

    raw_league is the per-game 'league' column value (e.g. 'LCKC', 'LTA N').
    League in the output is the display name after LEAGUE_RENAME.

    Games that ended before 25 min have NaN golddiffat25; weighted mean
    skips them automatically.

    Recency weighting: if half_life is given (default = MACRO_HALF_LIFE),
    each team's per-game macro signal is weighted with weight = 0.5^(games_ago/half_life)
    so recent games count more than old ones.
    """
    if half_life is None:
        half_life = MACRO_HALF_LIFE

    df = per_game_df[
        (per_game_df['league'] == raw_league) &
        (per_game_df['year'] == year) &
        (per_game_df['position'] == 'team')
    ].copy()

    if len(df) == 0:
        return pd.DataFrame()

    # Apply same team renames as build_new_master so names match the master CSV
    for (lg, yr, src), dst in TEAM_RENAMES.items():
        if lg == raw_league and yr == year:
            df.loc[df['teamname'] == src, 'teamname'] = dst

    df['_date'] = pd.to_datetime(df['date'], errors='coerce')

    rows = []
    for team, grp in df.groupby('teamname'):
        # Sort oldest → newest, then assign exponential weights anchored on the
        # most recent game (weight 1.0). half_life games back → weight 0.5.
        g = grp.sort_values('_date')
        n = len(g)
        if half_life and half_life > 0:
            games_ago = np.arange(n - 1, -1, -1, dtype=float)
            w = pd.Series(0.5 ** (games_ago / half_life), index=g.index)
        else:
            w = pd.Series(1.0, index=g.index)

        gold_1520 = _weighted_mean(g['golddiffat20'] - g['golddiffat15'], w)
        xp_1520   = _weighted_mean(g['xpdiffat20']   - g['xpdiffat15'],   w)
        gold_2025 = _weighted_mean(g['golddiffat25'] - g['golddiffat20'], w)
        xp_2025   = _weighted_mean(g['xpdiffat25']   - g['xpdiffat20'],   w)

        rows.append({
            'Team':          team,
            'gold_diff_1520': gold_1520,
            'xp_diff_1520':   xp_1520,
            'gold_diff_2025': gold_2025,
            'xp_diff_2025':   xp_2025,
        })

    out = pd.DataFrame(rows)
    out['Macro_Score'] = sum(
        w * _zscore(out[col]) for col, w in _MACRO_W.items()
    )
    out['League'] = LEAGUE_RENAME.get(raw_league, raw_league)
    out['Year']   = int(year)
    return out[['Team', 'League', 'Year',
                'gold_diff_1520', 'xp_diff_1520',
                'gold_diff_2025', 'xp_diff_2025',
                'Macro_Score']]


def compute_all_macro_scores(per_game_df):
    """Compute Macro_Score for every (raw_league, year) present in per_game_df."""
    pieces = []
    for (lg, yr), _ in per_game_df.groupby(['league', 'year']):
        m = compute_macro_scores_for_league_year(per_game_df, lg, int(yr))
        if len(m):
            pieces.append(m)
    if not pieces:
        return pd.DataFrame(columns=['Team', 'League', 'Year', 'Macro_Score'])
    return pd.concat(pieces, ignore_index=True)


# ── team strength ─────────────────────────────────────────────────────────────

def compute_team_strength(master_teams_proj_df, per_game_df):
    """
    Add Macro_Score, z_Proj_WAR, and Team_Strength to a copy of
    master_teams_proj_df (which must already have a Projected_Team_WAR column).

    z(Projected_Team_WAR) is z-scored within each (League, Year) group.
    Teams with no matching macro data get Macro_Score = 0 (neutral).

    Returns a new DataFrame with the additional columns.
    """
    macro = compute_all_macro_scores(per_game_df)

    result = master_teams_proj_df.copy()

    if len(macro):
        result = result.merge(
            macro[['Team', 'League', 'Year', 'Macro_Score']],
            on=['Team', 'League', 'Year'],
            how='left',
        )
    else:
        result['Macro_Score'] = np.nan

    result['Macro_Score'] = result['Macro_Score'].fillna(0.0)
    result['z_Proj_WAR'] = (
        result.groupby(['League', 'Year'])['Projected_Team_WAR']
        .transform(_zscore)
    )
    result['Team_Strength'] = (
        CAR_WEIGHT * result['z_Proj_WAR']
        + MACRO_WEIGHT * result['Macro_Score']
    )
    return result


# ── projected team WAR helper ─────────────────────────────────────────────────

def _projected_team_war(master_p_proj,
                        gp_floor=GP_FLOOR_DEFAULT,
                        avg_threshold=AVG_SHARE_THRESHOLD):
    """
    Replicate build_new_master's starter-selection logic to compute
    Projected_Team_WAR from player proj_WAR values.

    Returns DataFrame: Team, League, Year, Projected_Team_WAR
    """
    rows = []
    for (team, league, year, pos), grp in master_p_proj.groupby(
            ['Team', 'League', 'Year', 'Pos']):
        above = grp[grp['GP'] >= gp_floor].sort_values('GP', ascending=False)

        if len(above) >= 2:
            top1, top2 = above.iloc[0], above.iloc[1]
            share = top1['GP'] / (top1['GP'] + top2['GP'])
            if share <= avg_threshold:
                rows.append({
                    'Team': team, 'League': league, 'Year': year, 'Pos': pos,
                    'proj_WAR': (top1['proj_WAR'] + top2['proj_WAR']) / 2,
                })
                continue

        if len(above) >= 1:
            rows.append({
                'Team': team, 'League': league, 'Year': year, 'Pos': pos,
                'proj_WAR': float(above.iloc[0]['proj_WAR']),
            })
        elif len(grp) >= 1:
            # No one cleared the floor; take whoever played the most
            rows.append({
                'Team': team, 'League': league, 'Year': year, 'Pos': pos,
                'proj_WAR': float(grp.sort_values('GP', ascending=False)
                                  .iloc[0]['proj_WAR']),
            })

    if not rows:
        return pd.DataFrame(columns=['Team', 'League', 'Year', 'Projected_Team_WAR'])

    sdf = pd.DataFrame(rows)
    return (sdf.groupby(['Team', 'League', 'Year'])['proj_WAR']
               .sum()
               .reset_index()
               .rename(columns={'proj_WAR': 'Projected_Team_WAR'}))


# ── date-bounded pipeline ─────────────────────────────────────────────────────

def compute_car_at_cutoff(per_game_df, cutoff_date, leagues=None,
                          gp_floor=1, min_team_gp=5):
    """
    Slice per-game data to games strictly before cutoff_date, then run the
    full CAR + Marcels pipeline to produce projections "as of" that date.

    Args:
        per_game_df:   combined per-game DataFrame (all years concatenated)
        cutoff_date:   str or datetime-like — exclusive upper bound on game date
        leagues:       optional list of raw per-game league codes to restrict
                       (e.g. ['LCK', 'LEC']). None = all available leagues.

    Returns:
        (master_players_asof, master_teams_asof)

        master_players_asof  — player CAR rows with proj_WAR and Marcels metadata
        master_teams_asof    — team rows with Projected_Team_WAR

    Both can be passed directly to compute_team_strength() for Team_Strength
    computation. Note: for macro scores, also pass the same date-sliced
    per_game_df (pg[pg['date'] < cutoff_date]) to compute_team_strength().
    """
    from marcels import add_projections_to_master

    pg = per_game_df.copy()
    pg['_date'] = pd.to_datetime(pg['date'], errors='coerce')
    pg_known = pg[pg['_date'] < pd.to_datetime(cutoff_date)].drop(columns='_date')

    if leagues is not None:
        pg_known = pg_known[pg_known['league'].isin(leagues)]

    combos = pg_known.groupby(['league', 'year']).size().reset_index().drop(columns=0)

    all_players, all_teams = [], []
    for _, r in combos.iterrows():
        lg, yr = r['league'], int(r['year'])
        try:
            p_df, t_df = build_player_team_for_slice(
                pg_known, lg, yr,
                gp_floor=gp_floor,
                min_team_gp=min_team_gp,
            )
        except Exception as e:
            print(f"  Warning: {lg} {yr} failed — {e}")
            continue
        if p_df is not None:
            all_players.append(p_df)
            all_teams.append(t_df)

    if not all_players:
        raise ValueError(f"No data found before cutoff {cutoff_date}")

    master_p, master_t = finalize(
        pd.concat(all_players, ignore_index=True),
        pd.concat(all_teams,   ignore_index=True),
    )

    # Run locked Marcels config (include_current=True: current-year games are trusted)
    master_p_proj = add_projections_to_master(
        master_p,
        R=MARCELS_R,
        year_weights=MARCELS_WEIGHTS,
        shrinkage_method='median',
        include_current=True,
    )

    # Aggregate Projected_Team_WAR from player projections
    team_proj = _projected_team_war(master_p_proj, gp_floor=gp_floor)
    master_t_proj = master_t.merge(
        team_proj, on=['Team', 'League', 'Year'], how='left'
    )
    master_t_proj['Projected_Team_WAR'] = (
        master_t_proj['Projected_Team_WAR'].fillna(0.0)
    )

    return master_p_proj, master_t_proj
