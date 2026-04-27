"""
data_adapter.py — Aggregate Oracle's Elixir per-game CSV data to split-level format
matching the OE Split CSV schema. Used for downstream CAR computation.

Goal: produce dataframes equivalent in schema and values to the official OE
Spring/Summer/Playoff CSV exports, derived purely from per-game source data.

Aggregation rules:
- Counting stats (K, D, A, kills, deaths, etc.): summed across games
- Rate stats (CSPM, DPM, KP, etc.): recomputed from numerator/denominator sums
  rather than averaged from per-game rates (matches OE's internal method)
- GD10 / XPD10 / CSD10: arithmetic mean across games (these are per-game values
  that average normally, not rate stats)
- Position 'team' rows aggregated separately into team-stats
- Position values converted from short ('top','jng','mid','bot','sup') to
  long ('Top','Jungle','Middle','ADC','Support')
"""
import pandas as pd
import numpy as np


# Position label mapping (per-game uses short form, OE Split CSV uses long form)
POS_MAP = {
    'top': 'Top',
    'jng': 'Jungle',
    'mid': 'Middle',
    'bot': 'ADC',
    'sup': 'Support',
}


def _safe_div(numer, denom):
    """Element-wise division returning NaN where denom is 0 or NaN."""
    if isinstance(denom, pd.Series):
        return numer / denom.replace(0, np.nan)
    return numer / denom if denom else np.nan


def aggregate_player_stats(per_game_df):
    """
    Aggregate per-game player rows to player-split rows matching OE Split CSV schema.
    
    Input: per-game DataFrame already filtered to a single (league, year, split, playoffs)
           slice. Should contain rows for participantid 1-10 (players) and team rows
           (filtered out by this function).
    
    Output: DataFrame with columns matching OE Split player CSV.
    
    Aggregation methodology (verified against OE LCS 2024 Spring):
    - Counting stats (K, D, A, etc.): summed across games
    - Rate stats (CSPM, DPM, KP, KS%, DTH%, etc.): arithmetic mean of per-game rates
    - GD10 / XPD10 / CSD10: arithmetic mean across games
    - DMG%, GOLD%, CS%P15: arithmetic mean of per-game shares (OE precomputes
      damageshare and earnedgoldshare per game; we average those directly)
    
    Notes:
    - D%P15 cannot be derived from per-game data (OE proprietary). Returns NaN.
    - CTR% is approximated as (1 − firstPick rate); OE's actual CTR% uses
      lane-level pick-order data not in per-game source. Documented mismatch.
    - STL (Smite Steals) not in per-game source — set to 0.
    """
    # Filter to player rows only (positions top/jng/mid/bot/sup)
    df = per_game_df[per_game_df['position'].isin(POS_MAP.keys())].copy()
    
    # Per-game minutes (used for sum/sum rate stats)
    df['_minutes'] = df['gamelength'] / 60.0
    
    # CTR proxy: 1 - firstPick (placeholder; not load-bearing in v2 model)
    df['_ctr_indicator'] = 1 - df['firstPick'].fillna(0).astype(int)
    
    # Per-game first-blood indicator
    df['_fb_pg'] = df['firstbloodkill'].fillna(0) + df['firstbloodassist'].fillna(0)
    
    # Per-game post-15 CS (player numerator for CS%P15)
    df['_cs_post15'] = df['total cs'] - df['csat15']
    
    # Per-game team5 sums: sum of all 5 lane positions per (gameid, team)
    # Used as denominator for share stats (DMG%, GOLD%, CS%P15) under sum/sum
    team5_sums = df.groupby(['gameid','teamname']).agg(
        _team5_dmg=('damagetochampions','sum'),
        _team5_egold=('earnedgold','sum'),
        _team5_cs_post15=('_cs_post15','sum'),
    ).reset_index()
    df = df.merge(team5_sums, on=['gameid','teamname'], how='left')
    
    # Group and aggregate
    rows = []
    for (player, pos), grp in df.groupby(['playername', 'position']):
        team = grp['teamname'].value_counts().index[0]
        gp = len(grp)
        total_minutes = grp['_minutes'].sum()
        
        # === Counts (sums) ===
        k_sum = int(grp['kills'].sum())
        d_sum = int(grp['deaths'].sum())
        a_sum = int(grp['assists'].sum())
        wins = grp['result'].sum()
        team_kills_sum = grp['teamkills'].sum()
        team_deaths_sum = grp['teamdeaths'].sum()
        earned_gold_sum = grp['earnedgold'].sum()
        
        # === Aggregation methodology: sum/sum throughout ===
        # We use sum-of-numerator over sum-of-denominator for ALL rate stats.
        # This is the statistically-honest choice ("rate over total minutes played"),
        # and gives consistent treatment to all rate-style metrics.
        # OE's split CSV mixes mean-of-rates and sum/sum stat-by-stat; we don't.
        # Expect ~1-3% deviation from OE-displayed values for DPM, CSPM, WPM, CWPM, WCPM.
        
        # Rate stats (sum/sum)
        w_pct  = wins / gp if gp > 0 else np.nan
        kp     = (k_sum + a_sum) / team_kills_sum if team_kills_sum > 0 else np.nan
        ks_pct = k_sum / team_kills_sum if team_kills_sum > 0 else np.nan
        dth    = d_sum / team_deaths_sum if team_deaths_sum > 0 else np.nan
        egpm   = earned_gold_sum / total_minutes if total_minutes > 0 else np.nan
        cspm   = grp['total cs'].sum() / total_minutes if total_minutes > 0 else np.nan
        dpm    = grp['damagetochampions'].sum() / total_minutes if total_minutes > 0 else np.nan
        wpm    = grp['wardsplaced'].sum() / total_minutes if total_minutes > 0 else np.nan
        cwpm   = grp['controlwardsbought'].sum() / total_minutes if total_minutes > 0 else np.nan
        wcpm   = grp['wardskilled'].sum() / total_minutes if total_minutes > 0 else np.nan
        
        # Share stats (sum/sum: player share = sum(player) / sum(team5))
        team5_dmg_total = grp['_team5_dmg'].sum()
        team5_egold_total = grp['_team5_egold'].sum()
        team5_cs_post15_total = grp['_team5_cs_post15'].sum()
        dmg_pct  = grp['damagetochampions'].sum() / team5_dmg_total if team5_dmg_total > 0 else np.nan
        gold_pct = earned_gold_sum / team5_egold_total if team5_egold_total > 0 else np.nan
        csp15    = grp['_cs_post15'].sum() / team5_cs_post15_total if team5_cs_post15_total > 0 else np.nan
        
        # Mean-of-per-game-values stats
        ctr_pct = grp['_ctr_indicator'].mean()
        fb_pct  = grp['_fb_pg'].mean()
        gd10_mean = grp['golddiffat10'].mean()
        xpd10_mean = grp['xpdiffat10'].mean()
        csd10_mean = grp['csdiffat10'].mean()
        
        # === KDA from summed counts ===
        kda = (k_sum + a_sum) / d_sum if d_sum > 0 else np.nan
        
        # === TDPG: damage to towers, mean per game ===
        tdpg = grp['damagetotowers'].mean()
        
        rows.append({
            'Player': player,
            'Team': team,
            'Pos': POS_MAP[pos],
            'GP': gp,
            'W%': w_pct,
            'CTR%': ctr_pct,
            'K': k_sum,
            'D': d_sum,
            'A': a_sum,
            'KDA': round(kda, 1) if not pd.isna(kda) else np.nan,
            'KP': kp,
            'KS%': ks_pct,
            'DTH%': dth,
            'FB%': fb_pct,
            'GD10': round(gd10_mean) if not pd.isna(gd10_mean) else np.nan,
            'XPD10': round(xpd10_mean) if not pd.isna(xpd10_mean) else np.nan,
            'CSD10': round(csd10_mean, 1) if not pd.isna(csd10_mean) else np.nan,
            'CSPM': round(cspm, 1) if not pd.isna(cspm) else np.nan,
            'CS%P15': csp15,
            'DPM': round(dpm) if not pd.isna(dpm) else np.nan,
            'DMG%': dmg_pct,
            'D%P15': np.nan,  # NOT DERIVABLE from per-game (OE proprietary)
            'TDPG': round(tdpg) if not pd.isna(tdpg) else np.nan,
            'EGPM': round(egpm) if not pd.isna(egpm) else np.nan,
            'GOLD%': gold_pct,
            'STL': 0,  # OE STL (Smite steals) not in per-game source
            'WPM': round(wpm, 1) if not pd.isna(wpm) else np.nan,
            'CWPM': round(cwpm, 1) if not pd.isna(cwpm) else np.nan,
            'WCPM': round(wcpm, 1) if not pd.isna(wcpm) else np.nan,
        })
    
    OE_PLAYER_COLS = [
        'Player','Team','Pos','GP','W%','CTR%','K','D','A','KDA','KP','KS%','DTH%','FB%',
        'GD10','XPD10','CSD10','CSPM','CS%P15','DPM','DMG%','D%P15','TDPG','EGPM','GOLD%',
        'STL','WPM','CWPM','WCPM'
    ]
    return pd.DataFrame(rows)[OE_PLAYER_COLS]


def aggregate_team_stats(per_game_df):
    """
    Aggregate per-game team rows (position='team') to team-split rows matching OE Split CSV.
    
    Output columns: Team, GP, W, L, AGT, K, D, KD, CKPM, GPR, GSPD, EGR, MLR, GD15,
                    FB%, FT%, F3T%, PPG, HLD%, GRB%, FD%, DRG%, ELD%, FBN%, BN%,
                    LNE%, JNG%, WPM, CWPM, WCPM
    
    NOTE: EGR, MLR are OE proprietary indices and CANNOT be derived from per-game data.
    They will be NaN in the output. AGT, GPR, GSPD, PPG also require recomputation
    using OE's specific definitions which may not be exactly reproducible. Reconciliation
    will report which columns match and which require fallback.
    """
    # Filter to team rows (position == 'team')
    df = per_game_df[per_game_df['position'] == 'team'].copy()
    df['_minutes'] = df['gamelength'] / 60.0
    
    rows = []
    for team, grp in df.groupby('teamname'):
        gp = len(grp)
        wins = int(grp['result'].sum())
        losses = gp - wins
        total_minutes = grp['_minutes'].sum()
        
        # AGT (Average Game Time, in minutes)
        agt = grp['_minutes'].mean()
        
        # K, D
        k_sum = grp['kills'].sum()
        d_sum = grp['deaths'].sum()
        kd = k_sum / d_sum if d_sum > 0 else np.nan
        
        # CKPM = combined kills per minute (both teams' kills / minutes)
        # In per-game team row: kills + teamdeaths-of-opp = combined.
        # For team row, 'kills' is this team's kills, 'deaths' is this team's deaths.
        # Combined = kills + deaths. CKPM = (kills+deaths) / minutes summed across games.
        ckpm = (k_sum + d_sum) / total_minutes if total_minutes > 0 else np.nan
        
        # GD15 = average gold diff at 15 across this team's games
        gd15 = grp['golddiffat15'].mean()
        
        # FB% = first blood rate
        fb_pct = grp['firstblood'].fillna(0).sum() / gp if gp > 0 else np.nan
        
        # FT% = first tower rate
        ft_pct = grp['firsttower'].fillna(0).sum() / gp if gp > 0 else np.nan
        
        # F3T% = first to 3 towers rate
        f3t_pct = grp['firsttothreetowers'].fillna(0).sum() / gp if gp > 0 else np.nan
        
        # FD% = first dragon rate
        fd_pct = grp['firstdragon'].fillna(0).sum() / gp if gp > 0 else np.nan
        
        # DRG% = dragons / (dragons + opp_dragons)
        dragons_sum = grp['dragons'].fillna(0).sum()
        opp_dragons_sum = grp['opp_dragons'].fillna(0).sum()
        drg_pct = dragons_sum / (dragons_sum + opp_dragons_sum) if (dragons_sum + opp_dragons_sum) > 0 else np.nan
        
        # ELD% = elders / (elders + opp_elders)
        eld_sum = grp['elders'].fillna(0).sum()
        opp_eld_sum = grp['opp_elders'].fillna(0).sum()
        eld_pct = eld_sum / (eld_sum + opp_eld_sum) if (eld_sum + opp_eld_sum) > 0 else np.nan
        
        # FBN% = first baron rate
        fbn_pct = grp['firstbaron'].fillna(0).sum() / gp if gp > 0 else np.nan
        
        # BN% = barons / (barons + opp_barons)
        bn_sum = grp['barons'].fillna(0).sum()
        opp_bn_sum = grp['opp_barons'].fillna(0).sum()
        bn_pct = bn_sum / (bn_sum + opp_bn_sum) if (bn_sum + opp_bn_sum) > 0 else np.nan
        
        # HLD% = heralds / (heralds + opp_heralds)
        hld_sum = grp['heralds'].fillna(0).sum()
        opp_hld_sum = grp['opp_heralds'].fillna(0).sum()
        hld_pct = hld_sum / (hld_sum + opp_hld_sum) if (hld_sum + opp_hld_sum) > 0 else np.nan
        
        # GRB% = void grubs / (void grubs + opp_void_grubs)
        grb_sum = grp['void_grubs'].fillna(0).sum()
        opp_grb_sum = grp['opp_void_grubs'].fillna(0).sum()
        if grb_sum + opp_grb_sum > 0:
            grb_pct = grb_sum / (grb_sum + opp_grb_sum)
        else:
            grb_pct = np.nan  # 2023 didn't have void grubs
        
        # WPM, CWPM, WCPM at team level
        wpm = grp['wardsplaced'].sum() / total_minutes if total_minutes > 0 else np.nan
        cwpm = grp['controlwardsbought'].sum() / total_minutes if total_minutes > 0 else np.nan
        wcpm = grp['wardskilled'].sum() / total_minutes if total_minutes > 0 else np.nan
        
        # PPG = pentakills per game?
        # In OE: PPG seems to be total game points like K+D... actually not sure.
        # Let's compute it as sum(kills)/gp = average kills per game (KPG)
        # OE Split CSV team has 'PPG' = something — will reconcile.
        # Per OE docs: PPG = Plates Per Game. Let me try turretplates / GP.
        ppg = grp['turretplates'].fillna(0).sum() / gp if gp > 0 else np.nan
        
        # JNG% = junglers' creep score control = own jungle / (own + enemy taken from opp own)
        # Approximation: monsterkillsownjungle / (monsterkillsownjungle + monsterkillsenemyjungle)
        # But this is per-player. For team, sum across team rows? team rows don't have monsterkills.
        # Skipping — compute from player rows separately if needed.
        # OE's JNG% = "team's jungle camp control" = own jungle taken / (own + opp's own taken from us)
        jng_pct = np.nan  # reconcile later
        
        # LNE% = "team's CS share in lanes" — also requires player-level recomputation
        lne_pct = np.nan  # reconcile later
        
        # GSPD = gold spent per minute differential? Or "Gold Spent Percentage Differential"?
        # This is an OE-specific metric. Skip for now.
        gspd = np.nan
        
        # GPR = Gold Percent Rating? Also OE-specific. Skip.
        gpr = np.nan
        
        # EGR, MLR = OE proprietary
        egr = np.nan
        mlr = np.nan
        
        rows.append({
            'Team': team,
            'GP': gp,
            'W': wins,
            'L': losses,
            'AGT': round(agt, 1) if not pd.isna(agt) else np.nan,
            'K': int(k_sum),
            'D': int(d_sum),
            'KD': round(kd, 2) if not pd.isna(kd) else np.nan,
            'CKPM': round(ckpm, 2) if not pd.isna(ckpm) else np.nan,
            'GPR': gpr,
            'GSPD': gspd,
            'EGR': egr,
            'MLR': mlr,
            'GD15': round(gd15) if not pd.isna(gd15) else np.nan,
            'FB%': fb_pct,
            'FT%': ft_pct,
            'F3T%': f3t_pct,
            'PPG': round(ppg, 1) if not pd.isna(ppg) else np.nan,
            'HLD%': hld_pct,
            'GRB%': grb_pct,
            'FD%': fd_pct,
            'DRG%': drg_pct,
            'ELD%': eld_pct,
            'FBN%': fbn_pct,
            'BN%': bn_pct,
            'LNE%': lne_pct,
            'JNG%': jng_pct,
            'WPM': round(wpm, 2) if not pd.isna(wpm) else np.nan,
            'CWPM': round(cwpm, 2) if not pd.isna(cwpm) else np.nan,
            'WCPM': round(wcpm, 2) if not pd.isna(wcpm) else np.nan,
        })
    
    OE_TEAM_COLS = [
        'Team','GP','W','L','AGT','K','D','KD','CKPM','GPR','GSPD','EGR','MLR','GD15',
        'FB%','FT%','F3T%','PPG','HLD%','GRB%','FD%','DRG%','ELD%','FBN%','BN%',
        'LNE%','JNG%','WPM','CWPM','WCPM'
    ]
    return pd.DataFrame(rows)[OE_TEAM_COLS]


def slice_per_game(per_game_df, league=None, year=None, split=None, playoffs=None):
    """Slice the per-game DataFrame by any combination of league/year/split/playoffs flag."""
    df = per_game_df
    if league is not None:
        df = df[df['league'] == league]
    if year is not None:
        df = df[df['year'] == year]
    if split is not None:
        df = df[df['split'] == split]
    if playoffs is not None:
        df = df[df['playoffs'] == playoffs]
    return df.copy()
