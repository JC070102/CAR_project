"""
build_new_master.py — Batch-process all league-year combos with the new CAR formula.

For each (region, league, year) in the existing master, we:
1. Slice the per-game data for the corresponding splits (full year merged)
2. Run new_car.compute_car_for_slice() on the merged slice
3. Apply GP floor and averaging rules matching the existing master where applicable
4. Stitch into master_players_new.csv and master_teams_new.csv
"""
import sys
sys.path.insert(0, '/home/claude/new_car')
sys.path.insert(0, '/home/claude/adapter')
import pandas as pd
import numpy as np
from new_car import compute_car_for_slice

ROLE_ORDER = ['Top', 'Jungle', 'Middle', 'ADC', 'Support']
# GP floor for inclusion in the master CSV. Lowered from 12 → 1 so newcomers
# (rookies, mid-split subs) appear in the master and get Marcels projections.
# Marcels naturally shrinks low-GP players toward the role median, so including
# them doesn't pollute the data — but excluding them broke live-prediction
# roster lookups for any player with <12 games this split.
GP_FLOOR_DEFAULT = 1
AVG_SHARE_THRESHOLD = 0.60

# Region attribution per league
REGION_OF = {
    'LCK': 'Korea', 'LCKC': 'Korea',
    'LEC': 'Europe',
    'LFL': 'Europe', 'PRM': 'Europe', 'LVP SL': 'Europe',  # EU regional tier-3
    'LCS': 'Americas', 'CBLOL': 'Americas',
    'LTA N': 'Americas', 'LTA S': 'Americas',
    'LCP': 'Pacific',
}

# Display league name → master league name
LEAGUE_RENAME = {
    'LCKC': 'LCK CL',
    'LTA N': 'LCS',
    'LTA S': 'CBLOL',
    'LVP SL': 'LES',           # cleaner display name for the Spanish league
}

# Team renames applied across years to match existing master conventions
TEAM_RENAMES = {
    # 2025 LCP: org rebrand from MGN Vikings → MVK
    ('LCP', 2025, 'MGN Vikings Esports'): 'MVK Esports',
    # 2025 LTA S → CBLOL: Isurus Estral → Isurus rebrand
    ('LTA S', 2025, 'Isurus Estral'): 'Isurus',
    # 2023 LCS: CLG → NRG rebrand (kept same key as in original master rename)
    ('LCS', 2023, 'Counter Logic Gaming'): 'NRG',
}


def build_year_slice(per_game_df, league, year):
    """Return the full-year slice of per-game data for a league-year."""
    df = per_game_df[(per_game_df['league'] == league) & (per_game_df['year'] == year)].copy()
    
    # Apply team renames
    rename_key_prefix = (league, year)
    for (l, y, src), dst in TEAM_RENAMES.items():
        if (l, y) == rename_key_prefix:
            df.loc[df['teamname'] == src, 'teamname'] = dst
    
    return df


# Explicit team rosters for 2026 leagues where qualifier/promotion games pollute
# the per-game data. Games are kept only if BOTH teams are in this list.
# Other league-years use the GP-threshold filter (min_team_gp) which works fine.
LEAGUE_TEAM_WHITELIST_2026 = {
    'LCS': {
        'Team Liquid', 'Cloud9', 'LYON', 'Sentinels', 'FlyQuest',
        'Disguised', 'Dignitas', 'Shopify Rebellion',
    },
    'CBLOL': {
        'FURIA', 'Vivo Keyd Stars', 'Leviatan', 'RED Canids',
        'LØS', 'LOUD', 'Fluxo W7M', 'paiN Gaming',
    },
    'LEC': {
        # Drop KCB (Karmine Corp Blue) and LR (Los Ratones) — one-off appearances
        'G2 Esports', 'Karmine Corp', 'Movistar KOI', 'Fnatic',
        'Team Vitality', 'GiantX', 'SK Gaming', 'Team Heretics',
        'Natus Vincere', 'Shifters',
    },
}


def build_player_team_for_slice(per_game_df, league, year, gp_floor=GP_FLOOR_DEFAULT,
                                 avg_threshold=AVG_SHARE_THRESHOLD,
                                 min_team_gp=15):
    """
    Run new CAR on a league-year slice, apply GP floor + averaging rule for starters.
    
    Filters out promotion/qualifier teams via either:
      (a) Explicit whitelist if defined for (league, year)
      (b) Min-team-GP threshold otherwise
    
    Returns: (player_rows_df, team_rows_df) ready to merge into master.
    """
    yr_slice = build_year_slice(per_game_df, league, year)
    if len(yr_slice) == 0:
        return None, None
    
    # === Filter teams ===
    if year == 2026 and league in LEAGUE_TEAM_WHITELIST_2026:
        valid_teams = LEAGUE_TEAM_WHITELIST_2026[league]
    else:
        team_gp_counts = (yr_slice[yr_slice['position']=='team']
                          .groupby('teamname').size())
        valid_teams = set(team_gp_counts[team_gp_counts >= min_team_gp].index)
    
    # Keep only games where BOTH teams are valid
    team_rows = yr_slice[yr_slice['position']=='team']
    valid_gameids = (
        team_rows.groupby('gameid')
        .filter(lambda g: len(g) == 2 and g['teamname'].isin(valid_teams).all())
        ['gameid'].unique()
    )
    yr_slice = yr_slice[yr_slice['gameid'].isin(valid_gameids)]
    
    if len(yr_slice) == 0:
        return None, None
    
    player_df, team_df = compute_car_for_slice(yr_slice)
    
    # Apply GP floor for player rows
    player_df_filtered = player_df[player_df['GP'] >= gp_floor].copy()
    
    # Determine display names and region
    display_league = LEAGUE_RENAME.get(league, league)
    region = REGION_OF[league]
    dataset_label = "full year (per-game derived)"
    
    # Player rows: include metadata
    player_df_filtered['Region'] = region
    player_df_filtered['League'] = display_league
    player_df_filtered['Year'] = year
    player_df_filtered['Dataset'] = dataset_label
    
    # === Build team summary with Players string + Team_WAR ===
    starter_rows = []
    for (team, pos), grp in player_df.groupby(['Team', 'Pos']):
        above = grp[grp['GP'] >= gp_floor].sort_values('GP', ascending=False)
        if len(above) >= 2:
            top1, top2 = above.iloc[0], above.iloc[1]
            share = top1['GP'] / (top1['GP'] + top2['GP'])
            if share <= avg_threshold:
                starter_rows.append({
                    'Team': team, 'Pos': pos,
                    'Label': f"{top1['Player']}/{top2['Player']}",
                    'WAR': (top1['WAR'] + top2['WAR']) / 2,
                })
                continue
        if len(above) >= 1:
            s = above.iloc[0]
        else:
            s = grp.sort_values('GP', ascending=False).iloc[0]
        starter_rows.append({
            'Team': team, 'Pos': pos,
            'Label': s['Player'],
            'WAR': float(s['WAR']),
        })
    
    sdf = pd.DataFrame(starter_rows)
    sdf['Pos'] = pd.Categorical(sdf['Pos'], categories=ROLE_ORDER, ordered=True)
    sdf = sdf.sort_values(['Team', 'Pos']).reset_index(drop=True)
    
    team_war = sdf.groupby('Team', observed=True)['WAR'].sum().reset_index(name='Team_WAR')
    players_str = sdf.groupby('Team', observed=True).apply(
        lambda x: ', '.join(x.sort_values('Pos')['Label'].tolist())
    ).reset_index(name='Players')
    
    # Merge with team_df for GP/W/L/W_pct
    team_out = team_df[['Team', 'GP', 'W', 'L']].merge(team_war, on='Team').merge(players_str, on='Team')
    team_out['W_pct'] = (team_out['W'] / team_out['GP']).round(4)
    team_out['Team_WAR'] = team_out['Team_WAR'].round(2)
    team_out['WAR_per_Game'] = (team_out['Team_WAR'] / team_out['GP']).round(3)
    team_out['Region'] = region
    team_out['League'] = display_league
    team_out['Year'] = year
    team_out['Dataset'] = dataset_label
    
    return player_df_filtered, team_out


def run_full_build(per_game_files):
    """Build the new master across all league-year combinations available in the per-game files."""
    # Load and concatenate per-game frames
    frames = []
    for f in per_game_files:
        frames.append(pd.read_csv(f, low_memory=False))
    pg = pd.concat(frames, ignore_index=True)
    print(f"Loaded {len(pg):,} per-game rows across {pg['gameid'].nunique():,} games")
    
    # All (league, year) combos to process
    combos = pg.groupby(['league', 'year']).size().reset_index().drop(columns=0)
    
    all_players = []
    all_teams = []
    
    for _, row in combos.iterrows():
        league, year = row['league'], int(row['year'])
        print(f"  Processing {league} {year}...", end=' ')
        try:
            p_df, t_df = build_player_team_for_slice(pg, league, year)
            if p_df is None:
                print("(no data)")
                continue
            all_players.append(p_df)
            all_teams.append(t_df)
            print(f"{len(p_df)} players, {len(t_df)} teams")
        except Exception as e:
            print(f"FAILED: {e}")
    
    master_p = pd.concat(all_players, ignore_index=True)
    master_t = pd.concat(all_teams, ignore_index=True)
    
    return master_p, master_t


# === Column ordering to match old master ===
PLAYER_OUT_COLS = [
    'Region', 'League', 'Year', 'Dataset',
    'Player', 'Team', 'Pos', 'GP', 'W%', 'CTR%',
    'K', 'D', 'A', 'KDA', 'KP', 'KS%', 'DTH%', 'FB%',
    'GD10', 'XPD10', 'CSD10', 'CSPM', 'CS%P15',
    'DPM', 'DMG%', 'D%P15', 'TDPG', 'EGPM', 'GOLD%',
    'STL', 'WPM', 'CWPM', 'WCPM',
    'CPS', 'WAR', 'WAR_per_Game',
]

TEAM_OUT_COLS = [
    'Region', 'League', 'Year', 'Dataset',
    'Team', 'Team_WAR', 'WAR_per_Game', 'Players',
    'GP', 'W', 'L', 'W_pct',
]


def finalize(master_p, master_t):
    """Sort and select output columns."""
    region_order = ['Korea', 'Europe', 'Americas', 'Pacific']
    league_order = ['LCK', 'LCK CL', 'LEC', 'LCS', 'CBLOL', 'LCP']
    
    master_p['_r'] = master_p['Region'].map({k: i for i, k in enumerate(region_order)})
    master_p['_l'] = master_p['League'].map({k: i for i, k in enumerate(league_order)})
    master_p['_p'] = master_p['Pos'].map({k: i for i, k in enumerate(ROLE_ORDER)})
    master_p = master_p.sort_values(['_r', '_l', 'Year', '_p', 'WAR'],
                                     ascending=[True, True, True, True, False])
    master_p = master_p.drop(columns=['_r', '_l', '_p']).reset_index(drop=True)
    
    master_t['_r'] = master_t['Region'].map({k: i for i, k in enumerate(region_order)})
    master_t['_l'] = master_t['League'].map({k: i for i, k in enumerate(league_order)})
    master_t = master_t.sort_values(['_r', '_l', 'Year', 'Team_WAR'],
                                     ascending=[True, True, True, False])
    master_t = master_t.drop(columns=['_r', '_l']).reset_index(drop=True)
    
    # Select output columns (only those that exist)
    p_cols = [c for c in PLAYER_OUT_COLS if c in master_p.columns]
    t_cols = [c for c in TEAM_OUT_COLS if c in master_t.columns]
    return master_p[p_cols], master_t[t_cols]


if __name__ == '__main__':
    import os as _os
    _BASE = _os.path.dirname(_os.path.abspath(__file__))
    files = [
        _os.path.join(_BASE, 'per_game', f'{y}_per_game_filtered.csv')
        for y in [2023, 2024, 2025, 2026]
    ]
    mp, mt = run_full_build(files)
    mp, mt = finalize(mp, mt)

    mp.to_csv(_os.path.join(_BASE, 'master_players_new.csv'), index=False)
    mt.to_csv(_os.path.join(_BASE, 'master_teams_new.csv'), index=False)
    
    print(f"\n=== FINAL ===")
    print(f"master_players_new: {len(mp)} rows")
    print(f"master_teams_new:   {len(mt)} rows")
    print(f"\nCoverage:")
    print(mt.groupby(['Region','League','Year']).size().reset_index(name='n_teams').to_string(index=False))
