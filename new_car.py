"""
new_car.py — Compute CAR using the new (v2) formula on per-game data.

Differences from lol_war.py:
- Uses per-game data via data_adapter aggregation (sum/sum throughout)
- Replaces OE proprietary EGR/MLR/CTR%/D%P15 with derived team-level macro signals:
  * tz_TEAM_DIFF_1015 (gold+xp swing during 10-15 minutes)
  * tz_TEAM_DIFF_1525 (gold+xp swing during 15-25 minutes)
  * tz_TEAM_DIFF_2025 (gold+xp swing during 20-25 minutes)
- Top role: 5 components (was 6); XPD10 flat, EGPM_adj replaces CTR + D_P15
- Support role: 5 components (was 6); GD15_adj replaces GD10_adj, CWPM_type3 removed

The function compute_car_at_cutoff() is the key entry point — it accepts a
per-game DataFrame (already filtered to the desired league/year/split slice)
and returns player + team CAR tables.
"""
import sys
sys.path.insert(0, '/home/claude/adapter')
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from data_adapter import aggregate_player_stats, slice_per_game

# ============================================================================
# CONFIGURATION
# ============================================================================

DAMPENING = 0.20
MIN_GP_REPLACEMENT = 10
REPLACEMENT_QUANTILE = 0.25
WAR_SCALE = 10

POS_MAP = {'top':'Top','jng':'Jungle','mid':'Middle','bot':'ADC','sup':'Support'}

ROLE_WEIGHTS = {
    'ADC': {
        'DMG_GOLD_ratio': 0.225,
        'CSPM':           0.15,
        'DPM_adj':        0.225,   # tz_TEAM_DIFF_2025
        'neg_DTH':        0.20,
        'EGPM_adj':       0.10,    # tz_GD15
        'GD10_adj':       0.10,    # tz_LNE
    },
    'Middle': {
        'DMG_GOLD_ratio': 0.20,
        'XPD10':          0.10,    # FLAT
        'DPM_adj':        0.10,    # tz_TEAM_DIFF_2025
        'KP_residual':    0.15,
        'GD10_adj':       0.15,    # tz_LNE
        'KS_pct':         0.10,
        'neg_DTH':        0.10,
        'EGPM_adj':       0.10,    # tz_GPR
    },
    'Top': {
        'EGPM_adj':       0.25,    # tz_TEAM_DIFF_1525  (replaces CTR + D_P15)
        'TLDPS':          0.25,
        'XPD10':          0.20,    # FLAT
        'KP_residual':    0.15,
        'neg_DTH_adj':    0.15,    # tz_DRG
    },
    'Jungle': {
        'KP_residual':    0.20,
        'WCPM_type3':     0.10,
        'GD10_adj':       0.10,    # tz_JNG
        'EGPM_adj':       0.20,    # tz_JNG
        'JSAD':           0.15,
        'CSD10_adj':      0.15,    # tz_GD15
        'CWPM_type3':     0.05,
        'neg_DTH_adj':    0.05,    # tz_DRG
    },
    'Support': {
        'WCPM_type3':     0.20,
        'KP_residual':    0.20,
        'WPM_type3':      0.20,
        'neg_DTH':        0.15,
        'GD15_adj':       0.25,    # tz_TEAM_DIFF_1015  (replaces GD10_adj; CWPM_type3 removed)
    },
}


def _zscore(s):
    """z-score, NaN-safe."""
    s = pd.to_numeric(s, errors='coerce')
    sd = s.std()
    if sd == 0 or pd.isna(sd):
        return pd.Series([0.0]*len(s), index=s.index)
    return (s - s.mean()) / sd


# ============================================================================
# TEAM-LEVEL AGGREGATION (extends data_adapter logic with new macro signals)
# ============================================================================

def aggregate_team_stats_for_car(per_game_df):
    """
    Build team-level table with all the macro signals the new CAR formula needs.
    
    Returns DataFrame with columns:
      Team, GP, W, L,
      GD15, JNG_pct, LNE_pct, GPR,
      FD_pct, FBN_pct, HLD_pct, DRG_pct,
      WPM, CWPM, WCPM,
      team_diff_1015_gold, team_diff_1015_xp,
      team_diff_1525_gold, team_diff_1525_xp,
      team_diff_2025_gold, team_diff_2025_xp,
      gd15_player_at15  (for support GD15_adj — uses team gd15 ÷ position-specific data)
    """
    df = per_game_df.copy()
    df['_minutes'] = df['gamelength'] / 60.0
    
    team_rows = df[df['position']=='team'].copy()
    player_rows = df[df['position'].isin(POS_MAP.keys())].copy()
    
    # === Team-level macro signals from team rows ===
    rows = []
    for team, grp in team_rows.groupby('teamname'):
        gp = len(grp)
        wins = int(grp['result'].sum())
        losses = gp - wins
        total_minutes = grp['_minutes'].sum()
        
        # GD15 — average gold diff at 15
        gd15 = grp['golddiffat15'].mean()
        
        # Team-diff for the new macro normalizers — derive from goldat15/20/25
        # for THIS team and the corresponding opp_*at*. We have those columns.
        # team_diff_1015 = (team gold at 15 − team gold at 10) − (opp gold at 15 − opp gold at 10)
        #                  averaged across games where the data is present
        gold_diff_1015 = ((grp['goldat15'] - grp['goldat10']) -
                         (grp['opp_goldat15'] - grp['opp_goldat10'])).mean()
        xp_diff_1015 = ((grp['xpat15'] - grp['xpat10']) -
                       (grp['opp_xpat15'] - grp['opp_xpat10'])).mean()
        gold_diff_1525 = ((grp['goldat25'] - grp['goldat15']) -
                         (grp['opp_goldat25'] - grp['opp_goldat15'])).mean()
        xp_diff_1525 = ((grp['xpat25'] - grp['xpat15']) -
                       (grp['opp_xpat25'] - grp['opp_xpat15'])).mean()
        gold_diff_2025 = ((grp['goldat25'] - grp['goldat20']) -
                         (grp['opp_goldat25'] - grp['opp_goldat20'])).mean()
        xp_diff_2025 = ((grp['xpat25'] - grp['xpat20']) -
                       (grp['opp_xpat25'] - grp['opp_xpat20'])).mean()
        
        # Existing aggregates retained
        fd_pct = grp['firstdragon'].fillna(0).sum() / gp if gp > 0 else np.nan
        fbn_pct = grp['firstbaron'].fillna(0).sum() / gp if gp > 0 else np.nan
        hld_sum = grp['heralds'].fillna(0).sum()
        opp_hld_sum = grp['opp_heralds'].fillna(0).sum()
        hld_pct = hld_sum / (hld_sum + opp_hld_sum) if (hld_sum + opp_hld_sum) > 0 else np.nan
        drg_sum = grp['dragons'].fillna(0).sum()
        opp_drg_sum = grp['opp_dragons'].fillna(0).sum()
        drg_pct = drg_sum / (drg_sum + opp_drg_sum) if (drg_sum + opp_drg_sum) > 0 else np.nan
        
        # GPR (Gold Percent Rating): proxy as average gold-share-at-15 vs opponent
        # = sum(team gold at 15) / sum(team gold at 15 + opp gold at 15) - 0.5, *100
        gpr = ((grp['goldat15'] / (grp['goldat15'] + grp['opp_goldat15'])) - 0.5).mean() * 100
        
        # WPM/CWPM/WCPM at team level (sum/sum)
        wpm = grp['wardsplaced'].sum() / total_minutes if total_minutes > 0 else np.nan
        cwpm = grp['controlwardsbought'].sum() / total_minutes if total_minutes > 0 else np.nan
        wcpm = grp['wardskilled'].sum() / total_minutes if total_minutes > 0 else np.nan
        
        rows.append({
            'Team': team, 'GP': gp, 'W': wins, 'L': losses,
            'GD15': gd15,
            'gold_diff_1015': gold_diff_1015, 'xp_diff_1015': xp_diff_1015,
            'gold_diff_1525': gold_diff_1525, 'xp_diff_1525': xp_diff_1525,
            'gold_diff_2025': gold_diff_2025, 'xp_diff_2025': xp_diff_2025,
            'FD_pct': fd_pct, 'FBN_pct': fbn_pct,
            'HLD_pct': hld_pct, 'DRG_pct': drg_pct,
            'GPR': gpr,
            'WPM': wpm, 'CWPM': cwpm, 'WCPM': wcpm,
        })
    
    team_df = pd.DataFrame(rows)
    
    # === LNE% and JNG% — recomputed from player-row CS data ===
    # LNE% = (sum of lane CS by team) / (sum of lane CS for both teams in same games)
    # Lane positions = top, mid, bot. Sum their 'minionkills' per game per team.
    lane_positions = ['top', 'mid', 'bot']
    lane_cs_by_team_game = (
        player_rows[player_rows['position'].isin(lane_positions)]
        .groupby(['gameid', 'teamname'])['minionkills'].sum()
        .reset_index().rename(columns={'minionkills': 'team_lane_cs'})
    )
    # For each team, average their lane_cs share = team_lane_cs / (team_lane_cs + opponent_lane_cs)
    # We need opponent matched by gameid
    pivot = lane_cs_by_team_game.pivot(index='gameid', columns='teamname', values='team_lane_cs')
    
    lne_rows = []
    for team in team_df['Team']:
        shares = []
        for gameid, row in pivot.iterrows():
            if team not in row.index or pd.isna(row[team]):
                continue
            team_cs = row[team]
            opp_cs_series = row.drop(team).dropna()
            if len(opp_cs_series) == 1:
                opp_cs = opp_cs_series.iloc[0]
                if (team_cs + opp_cs) > 0:
                    shares.append(team_cs / (team_cs + opp_cs))
        lne = np.mean(shares) if shares else np.nan
        lne_rows.append({'Team': team, 'LNE_pct': lne})
    lne_df = pd.DataFrame(lne_rows)
    team_df = team_df.merge(lne_df, on='Team', how='left')
    
    # JNG% — same idea but for 'jng' position monsterkills
    jng_cs_by_team_game = (
        player_rows[player_rows['position']=='jng']
        .groupby(['gameid', 'teamname'])['monsterkills'].sum()
        .reset_index().rename(columns={'monsterkills': 'team_jng_cs'})
    )
    pivot_j = jng_cs_by_team_game.pivot(index='gameid', columns='teamname', values='team_jng_cs')
    
    jng_rows = []
    for team in team_df['Team']:
        shares = []
        for gameid, row in pivot_j.iterrows():
            if team not in row.index or pd.isna(row[team]):
                continue
            t_cs = row[team]
            opp = row.drop(team).dropna()
            if len(opp) == 1:
                o_cs = opp.iloc[0]
                if (t_cs + o_cs) > 0:
                    shares.append(t_cs / (t_cs + o_cs))
        jng_rows.append({'Team': team, 'JNG_pct': np.mean(shares) if shares else np.nan})
    jng_df = pd.DataFrame(jng_rows)
    team_df = team_df.merge(jng_df, on='Team', how='left')
    
    return team_df


# ============================================================================
# COMPUTE TEAM Z-SCORES
# ============================================================================

def compute_team_z_scores(team_df):
    """Add tz_* z-score columns to the team DataFrame."""
    out = team_df.copy()
    
    # Standard team-context z's (within league-year, but team_df already
    # represents a single league-year here — caller's responsibility)
    out['tz_GD15']  = _zscore(out['GD15'])
    out['tz_LNE']   = _zscore(out['LNE_pct'])
    out['tz_JNG']   = _zscore(out['JNG_pct'])
    out['tz_GPR']   = _zscore(out['GPR'])
    out['tz_FD']    = _zscore(out['FD_pct'])
    out['tz_FBN']   = _zscore(out['FBN_pct'])
    out['tz_HLD']   = _zscore(out['HLD_pct'])
    out['tz_DRG']   = _zscore(out['DRG_pct'])
    out['tz_WCPM']  = _zscore(out['WCPM'])
    out['tz_WPM']   = _zscore(out['WPM'])
    
    # NEW: Team macro signals — gold and xp z-scored separately, then averaged
    out['tz_TEAM_DIFF_1015'] = 0.5 * _zscore(out['gold_diff_1015']) + 0.5 * _zscore(out['xp_diff_1015'])
    out['tz_TEAM_DIFF_1525'] = 0.5 * _zscore(out['gold_diff_1525']) + 0.5 * _zscore(out['xp_diff_1525'])
    out['tz_TEAM_DIFF_2025'] = 0.5 * _zscore(out['gold_diff_2025']) + 0.5 * _zscore(out['xp_diff_2025'])
    
    return out


# ============================================================================
# PER-PLAYER GD15 (for support GD15_adj)
# ============================================================================

def aggregate_player_gd15(per_game_df):
    """Mean per-game golddiffat15 per (player, position)."""
    df = per_game_df[per_game_df['position'].isin(POS_MAP.keys())].copy()
    out = df.groupby(['playername', 'position'])['golddiffat15'].mean().reset_index()
    out = out.rename(columns={'golddiffat15': 'GD15', 'playername': 'Player'})
    out['Pos'] = out['position'].map(POS_MAP)
    return out[['Player', 'Pos', 'GD15']]


# ============================================================================
# COMPUTE PLAYER CAR (NEW FORMULA)
# ============================================================================

def _compute_kp_residuals(player_df):
    """Compute KP residuals per role: KP - expected_KP_from_CKPM."""
    out = player_df.copy()
    out['KP_residual'] = 0.0
    for role, grp in out.groupby('Pos'):
        if len(grp) < 5:
            continue
        valid = grp.dropna(subset=['KP', 'CKPM'])
        if len(valid) < 5:
            continue
        X = valid[['CKPM']].values
        y = valid['KP'].values
        reg = LinearRegression().fit(X, y)
        expected = reg.predict(grp[['CKPM']].fillna(grp['CKPM'].mean()).values)
        out.loc[grp.index, 'KP_residual'] = grp['KP'].fillna(0).values - expected
    return out


def compute_player_car(per_game_df, team_df_with_z):
    """
    Compute new-formula CAR for all qualifying players in the slice.
    
    Args:
        per_game_df:      slice of per-game data (single league-year-split)
        team_df_with_z:   output of compute_team_z_scores() for same slice
    
    Returns:
        player DataFrame with WAR and component columns
    """
    # Aggregate basic player stats via the shared adapter
    player_df = aggregate_player_stats(per_game_df)
    
    # Pull team CKPM for KP residual regression — recompute from team rows
    df = per_game_df.copy()
    df['_minutes'] = df['gamelength'] / 60.0
    team_rows = df[df['position']=='team']
    team_ckpm = team_rows.groupby('teamname').apply(
        lambda g: (g['kills'].sum() + g['deaths'].sum()) / (g['_minutes'].sum())
    ).reset_index().rename(columns={0: 'CKPM_team'})
    team_ckpm.columns = ['Team', 'CKPM_team']
    
    player_df = player_df.merge(team_ckpm, on='Team', how='left')
    player_df['CKPM'] = player_df['CKPM_team']
    
    # Per-player GD15 (for support GD15_adj)
    pgd15 = aggregate_player_gd15(per_game_df)
    player_df = player_df.merge(pgd15, on=['Player', 'Pos'], how='left', suffixes=('', '_dup'))
    if 'GD15_dup' in player_df.columns:
        player_df = player_df.drop(columns=['GD15_dup'])
    
    # Merge team z-scores onto each player row by Team
    z_cols = [c for c in team_df_with_z.columns if c.startswith('tz_')] + ['Team']
    player_df = player_df.merge(team_df_with_z[z_cols], on='Team', how='left')
    
    # === Derived stats ===
    player_df['DMG_GOLD_ratio'] = player_df['DMG%'] / player_df['GOLD%'].replace(0, np.nan)
    player_df['neg_DTH'] = -player_df['DTH%']
    player_df['KS_pct'] = player_df['KS%']
    player_df['tower_conv'] = 0.5 * 0  # FT% / F3T% are team-level — apply later
    
    # KP residual per role (linear regression of KP vs CKPM)
    player_df = _compute_kp_residuals(player_df)
    
    # Type 3 (rest-of-team) for vision stats
    # WCPM_type3 = player_WCPM - mean(other 4 lane players' WCPM on same team)
    for stat in ['WCPM', 'WPM', 'CWPM']:
        # For each player row: compute their team's mean of OTHER players' rate
        rest_avgs = []
        for idx, row in player_df.iterrows():
            team = row['Team']
            mates = player_df[(player_df['Team']==team) & (player_df.index != idx)][stat]
            rest_avgs.append(mates.mean() if len(mates) > 0 else np.nan)
        player_df[f'{stat}_type3'] = player_df[stat] - pd.Series(rest_avgs, index=player_df.index)
    
    # === Pre-compute composite stats ===
    # TLDPS — for top role only
    # First we need team FT% and F3T% — pull from team rows
    team_ftf3 = team_rows.groupby('teamname').agg(
        FT_pct=('firsttower', lambda s: s.fillna(0).mean()),
        F3T_pct=('firsttothreetowers', lambda s: s.fillna(0).mean()),
    ).reset_index().rename(columns={'teamname':'Team'})
    player_df = player_df.merge(team_ftf3, on='Team', how='left')
    player_df['tower_conv'] = 0.5*player_df['FT_pct'] + 0.5*player_df['F3T_pct']
    
    # Compute TLDPS for top players
    top_mask = player_df['Pos'] == 'Top'
    if top_mask.sum() > 0:
        z_dmg_gold = _zscore(player_df.loc[top_mask, 'DMG_GOLD_ratio'])
        # TDPG already in adapter output (mean tower damage per game)
        z_tdpg = _zscore(player_df.loc[top_mask, 'TDPG'] * player_df.loc[top_mask, 'tower_conv'])
        player_df.loc[top_mask, 'TLDPS'] = 0.45 * z_dmg_gold + 0.55 * z_tdpg
    
    # JSAD for jungle
    jng_mask = player_df['Pos'] == 'Jungle'
    if jng_mask.sum() > 0:
        z_dmg_gold = _zscore(player_df.loc[jng_mask, 'DMG_GOLD_ratio'])
        z_egpm = _zscore(player_df.loc[jng_mask, 'EGPM'])
        player_df.loc[jng_mask, 'JSAD'] = 0.50 * z_dmg_gold + 0.50 * z_egpm
    
    # === Type 1 dampening adjustments ===
    # Pattern: stat_adj = stat - DAMPENING * std(stat) * tz_team_context
    
    def _type1(df, stat_col, tz_col, role_mask):
        """Apply Type 1 dampening for a given role."""
        sub = df[role_mask]
        std_s = sub[stat_col].std()
        adj = sub[stat_col] - DAMPENING * std_s * sub[tz_col]
        return adj
    
    def _type1_inv(df, stat_col, tz_col, role_mask):
        """Type 1 with inverted sign (for neg_DTH_adj on Top/Jungle)."""
        sub = df[role_mask]
        std_s = sub[stat_col].std()
        adj = sub[stat_col] + DAMPENING * std_s * sub[tz_col]
        return adj
    
    # ADC adjustments
    adc_mask = player_df['Pos'] == 'ADC'
    player_df.loc[adc_mask, 'DPM_adj']  = _type1(player_df, 'DPM',  'tz_TEAM_DIFF_2025', adc_mask)
    player_df.loc[adc_mask, 'EGPM_adj'] = _type1(player_df, 'EGPM', 'tz_GD15',           adc_mask)
    player_df.loc[adc_mask, 'GD10_adj'] = _type1(player_df, 'GD10', 'tz_LNE',            adc_mask)
    
    # Middle adjustments
    mid_mask = player_df['Pos'] == 'Middle'
    player_df.loc[mid_mask, 'DPM_adj']  = _type1(player_df, 'DPM',  'tz_TEAM_DIFF_2025', mid_mask)
    player_df.loc[mid_mask, 'GD10_adj'] = _type1(player_df, 'GD10', 'tz_LNE',            mid_mask)
    player_df.loc[mid_mask, 'EGPM_adj'] = _type1(player_df, 'EGPM', 'tz_GPR',            mid_mask)
    # Middle XPD10 is FLAT — no adjustment column needed (use raw XPD10)
    
    # Top adjustments
    top_mask = player_df['Pos'] == 'Top'
    player_df.loc[top_mask, 'EGPM_adj']    = _type1(player_df, 'EGPM', 'tz_TEAM_DIFF_1525', top_mask)
    player_df.loc[top_mask, 'neg_DTH_adj'] = _type1_inv(player_df, 'neg_DTH', 'tz_DRG',     top_mask)
    # Top XPD10 is FLAT — use raw XPD10
    
    # Jungle adjustments
    jng_mask = player_df['Pos'] == 'Jungle'
    player_df.loc[jng_mask, 'GD10_adj']   = _type1(player_df, 'GD10', 'tz_JNG',    jng_mask)
    player_df.loc[jng_mask, 'EGPM_adj']   = _type1(player_df, 'EGPM', 'tz_JNG',    jng_mask)
    player_df.loc[jng_mask, 'CSD10_adj']  = _type1(player_df, 'CSD10','tz_GD15',   jng_mask)
    player_df.loc[jng_mask, 'neg_DTH_adj']= _type1_inv(player_df, 'neg_DTH','tz_DRG', jng_mask)
    
    # Support adjustments
    sup_mask = player_df['Pos'] == 'Support'
    player_df.loc[sup_mask, 'GD15_adj'] = _type1(player_df, 'GD15', 'tz_TEAM_DIFF_1015', sup_mask)
    
    # === Build CPS (composite per-role z-sum) ===
    player_df['CPS'] = 0.0
    for role, weights in ROLE_WEIGHTS.items():
        mask = player_df['Pos'] == role
        if mask.sum() == 0:
            continue
        cps = pd.Series(0.0, index=player_df[mask].index)
        for stat, w in weights.items():
            if stat in ('TLDPS', 'JSAD'):
                # already z-scored composites
                cps = cps + w * player_df.loc[mask, stat].fillna(0)
            else:
                z = _zscore(player_df.loc[mask, stat])
                cps = cps + w * z.fillna(0)
        
        # Post-sum modifiers
        if role == 'Jungle':
            mod = (0.50*player_df.loc[mask, 'tz_FD'].fillna(0)
                 + 0.30*player_df.loc[mask, 'tz_FBN'].fillna(0)
                 + 0.20*player_df.loc[mask, 'tz_HLD'].fillna(0))
            cps = cps + 0.06 * mod
        elif role == 'Support':
            mod = (0.55*player_df.loc[mask, 'tz_WCPM'].fillna(0)
                 + 0.45*player_df.loc[mask, 'tz_WPM'].fillna(0))
            cps = cps + 0.08 * mod
        
        player_df.loc[mask, 'CPS'] = cps
    
    # === CPS → WAR conversion ===
    # Per role, replacement = 25th percentile CPS among players with GP >= MIN_GP_REPLACEMENT
    repl_by_role = {}
    for role in ROLE_WEIGHTS:
        sub = player_df[(player_df['Pos']==role) & (player_df['GP']>=MIN_GP_REPLACEMENT)]
        if len(sub) >= 3:
            repl_by_role[role] = sub['CPS'].quantile(REPLACEMENT_QUANTILE)
        else:
            repl_by_role[role] = sub['CPS'].min() if len(sub) > 0 else 0
    
    # cps_per_win — distribution-based fallback: cps_span = Q90 - Q25 across qualifying
    qualifying = player_df[player_df['GP'] >= MIN_GP_REPLACEMENT]
    cps_span = qualifying['CPS'].quantile(0.90) - qualifying['CPS'].quantile(0.25)
    cps_per_win = cps_span / 3.0 if cps_span > 0 else 1.0
    
    # WAR
    player_df['CPS_replacement'] = player_df['Pos'].map(repl_by_role)
    player_df['WAR'] = (player_df['CPS'] - player_df['CPS_replacement']) / cps_per_win * WAR_SCALE
    player_df['WAR'] = player_df['WAR'].round(3)
    player_df['WAR_per_Game'] = (player_df['WAR'] / player_df['GP']).round(4)
    
    return player_df


# ============================================================================
# TOP-LEVEL ENTRY POINT
# ============================================================================

def compute_car_for_slice(per_game_df):
    """
    Compute CAR for a single league-year slice (already filtered).
    
    Returns: (player_df, team_df) with WAR columns populated.
    """
    team_df = aggregate_team_stats_for_car(per_game_df)
    team_df = compute_team_z_scores(team_df)
    player_df = compute_player_car(per_game_df, team_df)
    return player_df, team_df
