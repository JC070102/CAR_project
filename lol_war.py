#!/usr/bin/env python3
"""
League of Legends WAR (Wins Above Replacement) Calculator
Input:  Oracle's Elixir player CSV + team CSV (any league, any split)
Output: Terminal leaderboard by role + full leaderboard + CSV component breakdown

Dependencies: pip install pandas numpy scipy tabulate

Usage:
    python lol_war.py <player_csv> <team_csv> [output.csv]

Example:
    python lol_war.py LEC_players.csv LEC_teams.csv lec_war.csv
"""

import sys
import warnings
import pandas as pd
import numpy as np
from scipy import stats

warnings.filterwarnings('ignore')


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# All tunable parameters live here. Adjust weights and factors without
# touching the computation logic.
# ══════════════════════════════════════════════════════════════════════════════

# Type 1 dampening: fraction of team-context variance subtracted from raw stat.
# 0.0 = no team adjustment, 1.0 = full removal.
DAMPENING = 0.20

# K-constant cap: maximum gold-per-CTR%-point in the CTR_adj_GD10 formula.
# Prevents small-sample top lane regressions from producing extreme penalties.
K_CAP = 100.0

# Minimum GP for a player to be included in replacement level calculation.
# GP > 10 (i.e. GP >= 11) for combined multi-split datasets.
# Lower to 6 for single short-split runs (e.g. LEC Spring, ~9-18 GP).
MIN_GP_REPLACEMENT = 10

# Replacement level: Xth percentile of qualifying players at each role.
# More robust than bottom-N-teams median — resistant to extreme outliers.
REPLACEMENT_QUANTILE = 0.25

# TLDPS sub-weights: Top Lane Damage-Pressure Score
# Combines DMG%/GOLD% efficiency with TDPG × tower conversion.
TLDPS_DMG_W  = 0.45
TLDPS_TDPG_W = 0.55

# JSAD sub-weights: Jungle Style-Adjusted Damage
# Low-weight component normalising damage by jungler's economic style.
JSAD_DMG_W  = 0.50
JSAD_EGPM_W = 0.50

# Post-sum modifier weights (applied after main composite score)
JG_OBJ_MOD     = 0.06  # jungle objective attribution scalar — reduced
SUP_VISION_MOD = 0.08  # support team vision economy scalar

# WAR display multiplier — scales output for readability.
# ×10 means 10 WAR ≈ solid starter, 20+ ≈ elite, 0 = replacement.
WAR_SCALE = 10

# ── Role composite weights ─────────────────────────────────────────────────
# Keys must match derived column names produced in compute_war().
# Values must sum to 1.0 per role.
WEIGHTS = {
    'ADC': {
        'DMG_GOLD_ratio': 0.225, # damage output per gold consumed — equalized with DPM
        'CSPM':           0.15,  # farming rate
        'DPM_adj':        0.225, # damage per minute, MLR-adjusted — equalized with efficiency
        'neg_DTH':        0.20,  # survival
        'EGPM_adj':       0.10,  # earned gold rate, GD15-adjusted
        'GD10_adj':       0.10,  # bot lane phase, LNE%-adjusted
    },
    'Middle': {
        'DMG_GOLD_ratio': 0.20,  # damage efficiency
        'XPD10_adj':      0.10,  # XP lead at 10, EGR-adjusted
        'DPM_adj':        0.10,  # damage output, MLR-adjusted
        'KP_residual':    0.15,  # KP above CKPM expectation — reduced: losing team inflation
        'GD10_adj':       0.15,  # laning, LNE%-adjusted
        'KS_pct':         0.10,  # kill-securing rate
        'neg_DTH':        0.10,  # survival
        'EGPM_adj':       0.10,  # earned gold, GPR-adjusted — increased: rewards econ maximisation
    },
    'Top': {
        'CTR_adj_GD10':   0.15,  # GD10 penalised/rewarded for counterpick rate
        'TLDPS':          0.25,  # damage-pressure composite (pre-computed)
        'XPD10_adj':      0.25,  # XP differential — most skill-expressive laning signal
        'KP_residual':    0.15,  # KP above CKPM expectation — reduced for D%P15
        'neg_DTH_adj':    0.10,  # survival, DRG%-normalised (map control correction)
        'D_P15_adj':      0.10,  # D%P15/GOLD% normalised, MLR-adj: mid/late damage efficiency
    },
    'Jungle': {
        'KP_residual':    0.20,  # KP above CKPM expectation — reduced for EGPM
        'WCPM_type3':     0.10,  # wards cleared vs. rest-of-team
        'GD10_adj':       0.10,  # early pathing efficiency — reduced for CSD10
        'EGPM_adj':       0.20,  # camp+skirmish income — increased: economic efficiency signal
        'JSAD':           0.15,  # style-adjusted damage composite
        'CSD10_adj':      0.15,  # CS diff at 10 — increased: cleaner pathing signal
        'CWPM_type3':     0.05,  # control wards vs. rest-of-team
        'neg_DTH_adj':    0.05,  # survival, DRG%-normalised
    },
    'Support': {
        'WCPM_type3':     0.20,  # vision denial vs. rest-of-team — reduced
        'KP_residual':    0.20,  # fight presence above team pace expectation
        'WPM_type3':      0.20,  # vision creation vs. rest-of-team
        'CWPM_type3':     0.10,  # control ward economy
        'neg_DTH':        0.15,  # survival — reduced
        'GD10_adj':       0.15,  # bot lane phase, LNE+EGR combined driver — strengthened
    },
}

# Pre-computed composites: already on z-score scale — skip re-normalisation.
PRECOMPUTED = {'TLDPS', 'JSAD'}

ROLE_ORDER = ['Top', 'Jungle', 'Middle', 'ADC', 'Support']


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def parse_pct(series):
    """Convert Oracle's Elixir percentage strings ('67.6%') to 0–1 floats."""
    return (
        series.astype(str)
              .str.strip()
              .str.replace('%', '', regex=False)
              .replace({'': np.nan, 'nan': np.nan, 'None': np.nan})
              .astype(float)
        / 100
    )


def _parse_player_df(df):
    """Parse percentage and numeric columns in a player DataFrame in-place."""
    for col in ['W%', 'CTR%', 'KP', 'KS%', 'DTH%', 'FB%',
                'CS%P15', 'DMG%', 'D%P15', 'GOLD%']:
        if col in df.columns:
            df[col] = parse_pct(df[col])
    for col in ['GD10','XPD10','CSD10','CSPM','DPM','TDPG','EGPM',
                'STL','WPM','CWPM','WCPM','KDA','K','D','A','GP']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def _parse_team_df(df):
    """Parse percentage and numeric columns in a team DataFrame in-place."""
    for col in ['FT%', 'F3T%', 'HLD%', 'GRB%', 'FD%', 'DRG%',
                'ELD%', 'FBN%', 'BN%', 'LNE%', 'JNG%', 'GSPD']:
        if col in df.columns:
            df[col] = parse_pct(df[col])
    for col in ['EGR','MLR','GD15','CKPM','GPR','AGT',
                'W','L','GP','WPM','CWPM','WCPM']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df['W_pct'] = df['W'] / df['GP']
    return df


def load_data(player_csv, team_csv):
    """Load and parse a single player+team CSV pair."""
    players = _parse_player_df(pd.read_csv(player_csv))
    teams   = _parse_team_df(pd.read_csv(team_csv))
    return players, teams


# ── Column classifications for combining ──────────────────────────────────
# Rate/average stats: combined via GP-weighted average.
_PLAYER_RATE_COLS = [
    'W%','CTR%','KP','KS%','DTH%','FB%','CS%P15','DMG%','D%P15','GOLD%',
    'CSPM','EGPM','DPM','WPM','CWPM','WCPM','GD10','XPD10','CSD10','TDPG','KDA',
]
_PLAYER_COUNT_COLS = ['K', 'D', 'A', 'STL']

_TEAM_RATE_COLS = [
    'CKPM','GPR','GSPD','EGR','MLR','GD15','AGT','PPG',
    'FT%','F3T%','HLD%','GRB%','FD%','DRG%','ELD%','FBN%','BN%','LNE%','JNG%',
    'WPM','CWPM','WCPM',
]
_TEAM_COUNT_COLS = ['K', 'D']


def combine_player_data(csv_paths):
    """
    Combine multiple Oracle's Elixir player CSVs into one aggregated DataFrame.
    Rate stats → GP-weighted average. Count stats → summed.
    Players identified by (Player, Pos). Team assigned from highest-GP dataset.
    """
    frames = [_parse_player_df(pd.read_csv(p)) for p in csv_paths]
    combined = pd.concat(frames, ignore_index=True)

    rows = []
    for (player, pos), grp in combined.groupby(['Player', 'Pos']):
        grp = grp.dropna(subset=['GP'])
        if grp.empty:
            continue
        total_gp = grp['GP'].sum()
        # Use team from the split with most games (most representative context)
        team = grp.loc[grp['GP'].idxmax(), 'Team']

        row = {'Player': player, 'Team': team, 'Pos': pos, 'GP': total_gp}

        for col in _PLAYER_RATE_COLS:
            if col in grp.columns:
                valid = grp[['GP', col]].dropna()
                if not valid.empty:
                    row[col] = (valid[col] * valid['GP']).sum() / valid['GP'].sum()

        for col in _PLAYER_COUNT_COLS:
            if col in grp.columns:
                row[col] = grp[col].sum()

        # Recompute KDA from summed counts
        if 'K' in row and 'D' in row and 'A' in row and row['D'] > 0:
            row['KDA'] = (row['K'] + row['A']) / row['D']

        rows.append(row)

    return pd.DataFrame(rows)


def combine_team_data(csv_paths):
    """
    Combine multiple Oracle's Elixir team CSVs into one aggregated DataFrame.
    Rate stats → GP-weighted average. W/L/K/D → summed.
    """
    frames = [_parse_team_df(pd.read_csv(p)) for p in csv_paths]
    combined = pd.concat(frames, ignore_index=True)

    rows = []
    for team, grp in combined.groupby('Team'):
        grp = grp.dropna(subset=['GP'])
        if grp.empty:
            continue
        total_gp = grp['GP'].sum()
        total_w  = grp['W'].sum()
        total_l  = grp['L'].sum()

        row = {
            'Team': team, 'GP': total_gp,
            'W': total_w, 'L': total_l,
            'W_pct': total_w / total_gp if total_gp > 0 else 0.0,
        }

        for col in _TEAM_RATE_COLS:
            if col in grp.columns:
                valid = grp[['GP', col]].dropna()
                if not valid.empty:
                    row[col] = (valid[col] * valid['GP']).sum() / valid['GP'].sum()

        for col in _TEAM_COUNT_COLS:
            if col in grp.columns:
                row[col] = grp[col].sum()

        if row.get('D', 0) > 0:
            row['KD'] = row.get('K', 0) / row['D']

        rows.append(row)

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def safe_zscore(series):
    """Z-score with NaN handling and zero-std guard."""
    s = pd.to_numeric(series, errors='coerce')
    mu, sigma = s.mean(), s.std()
    if sigma == 0 or pd.isna(sigma):
        return pd.Series(0.0, index=s.index)
    return (s - mu) / sigma


def linreg(x, y):
    """Simple OLS regression; returns (slope, intercept). Requires ≥3 valid pairs."""
    xy = pd.DataFrame({'x': x, 'y': y}).dropna()
    if len(xy) < 3:
        return 0.0, float(y.mean()) if hasattr(y, 'mean') else 0.0
    slope, intercept, *_ = stats.linregress(xy['x'], xy['y'])
    return slope, intercept


def type1_adj(player_stat, team_z, role_std, alpha=DAMPENING):
    """
    Additive Type 1 team-environment adjustment.
    Removes `alpha` fraction of team-driven variance from individual stat.
        stat_adj = stat - alpha * role_std * team_z
    """
    return player_stat - alpha * role_std * team_z


def type3_adj(player_stat, team_total, n_others=4):
    """
    Type 3: individual contribution relative to rest-of-team average.
        adj = player_stat - mean(other 4 players' stat)
    """
    other_avg = (team_total - player_stat) / n_others
    return player_stat - other_avg


# ══════════════════════════════════════════════════════════════════════════════
# MAIN COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_war(players, teams):
    """
    Core WAR computation. Accepts pre-loaded, pre-parsed DataFrames.
    Use load_data() for a single CSV pair, or combine_* for multi-split.
    """
    # ── League-level team z-scores ─────────────────────────────────────────
    team_z_map = {
        'MLR':  'tz_MLR',   'EGR':  'tz_EGR',   'GD15': 'tz_GD15',
        'LNE%': 'tz_LNE',   'JNG%': 'tz_JNG',   'CKPM': 'tz_CKPM',
        'FD%':  'tz_FD',    'FBN%': 'tz_FBN',   'HLD%': 'tz_HLD',
        'WCPM': 'tz_WCPM',  'WPM':  'tz_WPM',   'GPR':  'tz_GPR',
        'DRG%': 'tz_DRG',   # map control proxy — used for DTH% normalization
    }
    for col, zname in team_z_map.items():
        teams[zname] = safe_zscore(teams[col]) if col in teams.columns else 0.0

    # Combined driver for support GD10: average of laning quality and early game rating
    if 'tz_LNE' in teams.columns and 'tz_EGR' in teams.columns:
        teams['tz_LNE_EGR'] = 0.5 * teams['tz_LNE'] + 0.5 * teams['tz_EGR']
    else:
        teams['tz_LNE_EGR'] = 0.0

    # ── Merge team context onto player rows ────────────────────────────────
    team_pull = (
        ['Team', 'W_pct', 'CKPM', 'EGR', 'MLR', 'GD15',
         'FT%', 'F3T%', 'HLD%', 'FD%', 'FBN%', 'LNE%', 'JNG%',
         'WPM', 'CWPM', 'WCPM']
        + list(team_z_map.values())
        + ['tz_LNE_EGR']
    )
    team_pull = [c for c in team_pull if c in teams.columns]

    df = players.merge(
        teams[team_pull], on='Team',
        suffixes=('', '_T'),   # player cols keep name; team cols get _T suffix
        how='left'
    )

    # After merge, team vision cols are WPM_T / CWPM_T / WCPM_T
    # (player cols WPM / CWPM / WCPM remain unchanged)

    # ── Base derived stats ─────────────────────────────────────────────────
    df['DMG_GOLD_ratio'] = df['DMG%'] / df['GOLD%'].replace(0, np.nan)
    df['neg_DTH']        = -df['DTH%']
    df['KS_pct']         = df['KS%']
    df['tower_conv']     = 0.5 * df.get('FT%', 0) + 0.5 * df.get('F3T%', 0)

    # D%P15 normalized against gold share — Top lane mid/late damage efficiency.
    # Higher GOLD% deflates the ratio (carry champs consuming resources).
    df['D_P15_adj_raw'] = df['D%P15'] / df['GOLD%'].replace(0, np.nan)

    # ── DTH% normalization for Top and Jungle (DRG%-based) ────────────────
    # High map control (DRG%) inflates DTH% for isolated roles — top laners
    # get dove in winning states, junglers die in reactive skirmishes when
    # behind. The adjustment ADDS back the penalty (sign flipped vs Type 1)
    # because the contamination direction is inverted: high DRG% → more deaths.
    for role in ['Top', 'Jungle']:
        m = df['Pos'] == role
        std_dth = df.loc[m, 'neg_DTH'].std()
        tz_drg  = df.loc[m, 'tz_DRG'].fillna(0) if 'tz_DRG' in df.columns else pd.Series(0.0, index=df[m].index)
        # Add (not subtract) because relationship is inverted
        df.loc[m, 'neg_DTH_adj'] = df.loc[m, 'neg_DTH'] + DAMPENING * std_dth * tz_drg

    # ── K constant: CTR% → GD10 linear regression (top laners) ───────────
    tops = df[df['Pos'] == 'Top']
    K, _K_int = linreg(tops['CTR%'], tops['GD10'])
    K = min(K, K_CAP)   # cap prevents small-sample regressions from over-penalising
    df['CTR_adj_GD10'] = df['GD10'] - K * df['CTR%']

    # ── Type 1 adjustments ────────────────────────────────────────────────
    # (role, raw_stat, team_z_col, output_col)
    t1_specs = [
        ('ADC',    'DPM',          'tz_MLR',  'DPM_adj'),
        ('Middle', 'DPM',          'tz_MLR',  'DPM_adj'),
        ('ADC',    'EGPM',         'tz_GD15', 'EGPM_adj'),
        ('ADC',    'GD10',         'tz_LNE',  'GD10_adj'),
        ('Middle', 'XPD10',        'tz_EGR',  'XPD10_adj'),
        ('Middle', 'GD10',         'tz_LNE',  'GD10_adj'),
        ('Middle', 'EGPM',         'tz_GPR',  'EGPM_adj'),
        ('Top',    'XPD10',        'tz_EGR',  'XPD10_adj'),
        ('Top',    'D_P15_adj_raw','tz_MLR',  'D_P15_adj'),   # mid/late dmg efficiency, MLR-adj
        ('Jungle', 'GD10',         'tz_JNG',  'GD10_adj'),
        ('Jungle', 'EGPM',         'tz_JNG',  'EGPM_adj'),
        ('Jungle', 'CSD10',        'tz_GD15', 'CSD10_adj'),
        ('Support','GD10',         'tz_LNE_EGR', 'GD10_adj'), # bot lane, combined LNE+EGR driver
    ]
    for role, stat, tz_col, out_col in t1_specs:
        m   = df['Pos'] == role
        std = df.loc[m, stat].std()
        tz  = df.loc[m, tz_col] if tz_col in df.columns else pd.Series(0.0, index=df[m].index)
        df.loc[m, out_col] = type1_adj(df.loc[m, stat], tz, std)

    # ── Type 3 adjustments (vision stats) ─────────────────────────────────
    for p_col, t_col, out_col in [
        ('WCPM', 'WCPM_T', 'WCPM_type3'),
        ('WPM',  'WPM_T',  'WPM_type3'),
        ('CWPM', 'CWPM_T', 'CWPM_type3'),
    ]:
        if t_col in df.columns:
            df[out_col] = type3_adj(df[p_col], df[t_col])
        else:
            df[out_col] = df[p_col]  # fallback: use raw stat

    # ── KP residual: individual KP above team-CKPM expectation ───────────
    df['KP_residual'] = np.nan
    for role in WEIGHTS:
        m = df['Pos'] == role
        rdf = df[m]
        slope, intercept = linreg(rdf['CKPM'], rdf['KP'])
        expected = slope * rdf['CKPM'] + intercept
        df.loc[m, 'KP_residual'] = (rdf['KP'] - expected).values

    # ── TLDPS (Top) ────────────────────────────────────────────────────────
    # Pre-computed: weighted sum of z-scores — used directly in CPS sum.
    m = df['Pos'] == 'Top'
    df.loc[m, 'TLDPS'] = (
        TLDPS_DMG_W  * safe_zscore(df.loc[m, 'DMG_GOLD_ratio']).values
      + TLDPS_TDPG_W * safe_zscore(df.loc[m, 'TDPG'] * df.loc[m, 'tower_conv']).values
    )

    # ── JSAD (Jungle) ─────────────────────────────────────────────────────
    m = df['Pos'] == 'Jungle'
    df.loc[m, 'JSAD'] = (
        JSAD_DMG_W  * safe_zscore(df.loc[m, 'DMG_GOLD_ratio']).values
      + JSAD_EGPM_W * safe_zscore(df.loc[m, 'EGPM']).values
    )

    # ══════════════════════════════════════════════════════════════════════
    # COMPOSITE SCORE
    # Z-score each component within its role, apply weights, sum to CPS.
    # Pre-computed composites (TLDPS, JSAD) skip the z-score step.
    # ══════════════════════════════════════════════════════════════════════
    df['CPS'] = 0.0
    component_z_cols = []  # tracked for CSV export

    for role, weight_dict in WEIGHTS.items():
        m   = df['Pos'] == role
        idx = df[m].index
        role_cps = pd.Series(0.0, index=idx)

        for comp, weight in weight_dict.items():
            if comp not in df.columns:
                continue

            z_col = f'z_{comp}'

            if comp in PRECOMPUTED:
                z_vals = df.loc[m, comp].fillna(0.0)
            else:
                z_vals = safe_zscore(df.loc[m, comp])

            df.loc[m, z_col] = z_vals.values
            role_cps = role_cps + weight * z_vals.values

            if z_col not in component_z_cols:
                component_z_cols.append(z_col)

        df.loc[m, 'CPS'] = role_cps.values

    # ── Modifier: Jungle objective attribution ────────────────────────────
    m = df['Pos'] == 'Jungle'
    jg_scalar = (
        0.50 * df.loc[m, 'tz_FD'].fillna(0)
      + 0.30 * df.loc[m, 'tz_FBN'].fillna(0)
      + 0.20 * df.loc[m, 'tz_HLD'].fillna(0)
    )
    df.loc[m, 'jg_obj_scalar']  = jg_scalar
    df.loc[m, 'CPS']           += JG_OBJ_MOD * jg_scalar

    # ── Modifier: Support vision economy ──────────────────────────────────
    m = df['Pos'] == 'Support'
    sup_scalar = (
        0.55 * df.loc[m, 'tz_WCPM'].fillna(0)
      + 0.45 * df.loc[m, 'tz_WPM'].fillna(0)
    )
    df.loc[m, 'sup_vision_scalar'] = sup_scalar
    df.loc[m, 'CPS']              += SUP_VISION_MOD * sup_scalar

    # ══════════════════════════════════════════════════════════════════════
    # REPLACEMENT LEVEL
    # 25th percentile of all qualifying players (GP >= MIN_GP_REPLACEMENT)
    # at each role. Robust to extreme outliers in small splits.
    # ══════════════════════════════════════════════════════════════════════
    repl_teams = ['percentile-based (Q25, GP≥{})'.format(MIN_GP_REPLACEMENT)]

    repl_cps = {}
    for role in WEIGHTS:
        m    = (df['Pos'] == role) & (df['GP'] >= MIN_GP_REPLACEMENT)
        vals = df.loc[m, 'CPS']
        repl_cps[role] = vals.quantile(REPLACEMENT_QUANTILE) if len(vals) > 0 else 0.0

    df['repl_CPS'] = df['Pos'].map(repl_cps)

    # ══════════════════════════════════════════════════════════════════════
    # CPS → WAR CONVERSION
    # GP-weighted team quality vs. win rate regression.
    # Each player's CPS is weighted by their fraction of team games played,
    # preventing partial-season players from inflating team totals.
    # Falls back to distribution-based calibration when regression is
    # unstable (e.g., small league samples or heavily unequal rosters).
    # WAR = (player_CPS - replacement_CPS) / cps_per_win * WAR_SCALE
    # ══════════════════════════════════════════════════════════════════════

    # Build GP-weighted average player quality per team
    team_gp_map = teams.set_index('Team')['GP'].to_dict()
    df['_team_gp'] = df['Team'].map(team_gp_map)
    df['_cps_weighted'] = df['CPS'] * (df['GP'] / df['_team_gp'].clip(lower=1))

    team_quality = (
        df.groupby('Team')
          .agg(_wq=('_cps_weighted', 'sum'), _n=('_cps_weighted', 'count'))
          .assign(avg_quality=lambda x: x['_wq'] / x['_n'])
          .reset_index()
          .merge(teams[['Team', 'W', 'GP']], on='Team')
    )
    team_quality['win_rate'] = team_quality['W'] / team_quality['GP']

    slope_pg, _ = linreg(team_quality['avg_quality'], team_quality['win_rate'])

    # Derive cps_per_win: one player improving by 1 CPS unit moves team quality
    # by 1/5 (one of five positions), changing win rate by slope_pg/5.
    # Over a median-GP season that translates to slope_pg/5 * median_gp wins.
    median_gp = float(df['GP'].median())
    if slope_pg and abs(slope_pg) > 1e-6:
        cps_per_win_reg = 5.0 / (abs(slope_pg) * median_gp)
    else:
        cps_per_win_reg = None

    # Distribution-based fallback: anchors Q90 player ≈ 30 WAR, stable across
    # any weight configuration or split length.
    qualifying_cps = df.loc[df['GP'] >= MIN_GP_REPLACEMENT, 'CPS']
    cps_span = qualifying_cps.quantile(0.90) - qualifying_cps.quantile(REPLACEMENT_QUANTILE)
    cps_per_win_dist = float(cps_span / 3.0) if cps_span > 0 else 0.4

    # Use regression when it produces readable values; otherwise fall back.
    READABLE_RANGE = (0.15, 8.0)
    if cps_per_win_reg and READABLE_RANGE[0] <= cps_per_win_reg <= READABLE_RANGE[1]:
        cps_per_win = cps_per_win_reg
        cal_method  = 'regression (GP-weighted)'
    else:
        cps_per_win = cps_per_win_dist
        cal_method  = 'distribution-based (Q90 anchor)'

    # Clean up temp columns
    df.drop(columns=['_team_gp', '_cps_weighted'], inplace=True, errors='ignore')

    df['WAR'] = (df['CPS'] - df['repl_CPS']) / cps_per_win * WAR_SCALE
    df['WAR_per_game'] = (df['WAR'] / df['GP']).round(3)

    meta = {
        'K':                K,
        'replacement_teams': repl_teams,
        'repl_cps':          repl_cps,
        'cps_per_win':       cps_per_win,
        'cal_method':        cal_method,
        'component_z_cols':  component_z_cols,
    }
    return df, meta


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT
# ══════════════════════════════════════════════════════════════════════════════

def _fmt(val, dec=2, sign=True):
    if pd.isna(val):
        return 'N/A'
    spec = f'+.{dec}f' if sign else f'.{dec}f'
    return format(float(val), spec)


def display_results(df, meta, output_csv='war_output.csv'):
    try:
        from tabulate import tabulate
        def make_table(data, headers):
            return tabulate(data, headers=headers, tablefmt='simple',
                            colalign=('left','left','right','right','right','right'))
    except ImportError:
        def make_table(data, headers):
            widths = [max(len(str(h)), max((len(str(r[i])) for r in data), default=2))
                      for i, h in enumerate(headers)]
            sep = '  '.join('-' * w for w in widths)
            hdr = '  '.join(str(h).ljust(widths[i]) for i, h in enumerate(headers))
            rows = [sep, hdr, sep]
            for row in data:
                rows.append('  '.join(str(v).ljust(widths[i]) for i, v in enumerate(row)))
            return '\n'.join(rows)

    bar = '═' * 68

    # ── Calibration header ────────────────────────────────────────────────
    print(f'\n{bar}')
    print('  LoL WAR  —  Wins Above Replacement  (Oracle\'s Elixir)')
    print(f'{bar}')
    print(f'\n  CALIBRATION')
    print(f'  {"Replacement method":<26}: Q{int(REPLACEMENT_QUANTILE*100)}, GP ≥ {MIN_GP_REPLACEMENT}')
    print(f'  {"CPS per win":<26}: {meta["cps_per_win"]:.4f}  [{meta["cal_method"]}]')
    print(f'  {"WAR scale":<26}: ×{WAR_SCALE}  (0 = replacement, ~10 = starter, 20+ = elite)')
    print(f'  {"CTR% K-constant (top)":<26}: {meta["K"]:.1f} gold per 1 pct CTR  (cap: {K_CAP:.0f})')
    print(f'\n  Replacement CPS by role:')
    for role in ROLE_ORDER:
        if role in meta['repl_cps']:
            print(f'    {role:<12}: {meta["repl_cps"][role]:+.4f}')

    # ── Per-role tables ───────────────────────────────────────────────────
    for role in ROLE_ORDER:
        rdf = df[df['Pos'] == role].copy().sort_values('WAR', ascending=False)
        if rdf.empty:
            continue

        rows = []
        for _, r in rdf.iterrows():
            flag = ' *' if r['GP'] < 5 else ''
            wpg = r['WAR_per_game'] if 'WAR_per_game' in r else r['WAR'] / r['GP']
            wpg_str = _fmt(wpg) + (' ~' if r['GP'] < 25 else '')
            rows.append([
                r['Player'],
                r['Team'],
                f"{int(r['GP'])}{flag}",
                _fmt(r['WAR']),
                wpg_str,
                _fmt(r['CPS'], sign=False),
            ])

        print(f'\n{"─"*72}')
        print(f'  {role.upper()}')
        print(f'{"─"*72}')
        print(make_table(rows, ['Player', 'Team', 'GP', 'WAR', 'WAR/G', 'CPS']))

    # ── Full leaderboard ──────────────────────────────────────────────────
    full = df.sort_values('WAR', ascending=False).reset_index(drop=True)
    rows = []
    for i, (_, r) in enumerate(full.iterrows(), 1):
        flag = '*' if r['GP'] < 5 else ''
        wpg = r['WAR_per_game'] if 'WAR_per_game' in r else r['WAR'] / r['GP']
        wpg_str = _fmt(wpg) + (' ~' if r['GP'] < 25 else '')
        rows.append([
            i,
            r['Player'],
            r['Team'],
            r['Pos'],
            f"{int(r['GP'])}{flag}",
            _fmt(r['WAR']),
            wpg_str,
        ])

    print(f'\n{bar}')
    print('  FULL LEADERBOARD')
    print(f'{bar}')
    try:
        from tabulate import tabulate
        print(tabulate(rows,
                       headers=['#','Player','Team','Pos','GP','WAR','WAR/G'],
                       tablefmt='simple',
                       colalign=('right','left','left','left','right','right','right')))
    except ImportError:
        print(make_table(rows, ['#','Player','Team','Pos','GP','WAR','WAR/G']))

    print(f'\n  * = fewer than 5 GP — small sample, interpret with caution')
    print(f'  ~ = fewer than 25 GP — WAR/G less stable, treat as directional')

    # ── CSV export (includes all z-score components for back-end audit) ───
    export_cols = (
        ['Player', 'Team', 'Pos', 'GP', 'WAR', 'WAR_per_game', 'CPS', 'repl_CPS']
        + meta['component_z_cols']
    )
    export_cols = [c for c in export_cols if c in df.columns]

    role_order_map = {r: i for i, r in enumerate(ROLE_ORDER)}
    export_df = (
        df[export_cols]
        .copy()
        .assign(_role_order=df['Pos'].map(role_order_map))
        .sort_values(['_role_order', 'WAR_per_game'], ascending=[True, False])
        .drop(columns='_role_order')
        .round(4)
    )
    export_df.to_csv(output_csv, index=False)

    print(f'\n  CSV exported  →  {output_csv}')
    print(f'  Components included in CSV: {", ".join(meta["component_z_cols"])}')
    print(f'{bar}\n')


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = sys.argv[1:]

    if len(args) < 2:
        print('\nUsage (single split):')
        print('  python lol_war.py <player.csv> <team.csv> [output.csv]')
        print('\nUsage (combined splits — interleaved pairs):')
        print('  python lol_war.py <p1.csv> <t1.csv> <p2.csv> <t2.csv> [output.csv]')
        print('\nExamples:')
        print('  python lol_war.py LCK_p.csv LCK_t.csv lck_war.csv')
        print('  python lol_war.py LCK_s1_p.csv LCK_s1_t.csv LCKCup_p.csv LCKCup_t.csv combined.csv\n')
        sys.exit(1)

    # Detect CSV pairs: args come in player/team pairs, optional output at end
    # Even-indexed args (0,2,4…) = player CSVs
    # Odd-indexed args (1,3,5…)  = team CSVs
    # If total non-output args is even → pure pairs; if odd → last is output
    csv_args = args
    output_csv = 'war_output.csv'
    if csv_args[-1].endswith('.csv') and len(csv_args) % 2 == 1:
        output_csv = csv_args[-1]
        csv_args   = csv_args[:-1]

    n_pairs = len(csv_args) // 2
    player_csvs = [csv_args[i * 2]     for i in range(n_pairs)]
    team_csvs   = [csv_args[i * 2 + 1] for i in range(n_pairs)]

    if n_pairs == 1:
        print(f'\n  Loading  {player_csvs[0]}')
        print(f'           {team_csvs[0]}')
        players, teams = load_data(player_csvs[0], team_csvs[0])
    else:
        print(f'\n  Combining {n_pairs} dataset pairs:')
        for p, t in zip(player_csvs, team_csvs):
            print(f'    {p}  +  {t}')
        players = combine_player_data(player_csvs)
        teams   = combine_team_data(team_csvs)
        print(f'  Combined: {len(players)} players across {len(teams)} teams')

    df, meta = compute_war(players, teams)
    display_results(df, meta, output_csv)


if __name__ == '__main__':
    main()
