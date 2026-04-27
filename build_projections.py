"""
build_projections.py — Apply Marcels projections to the master CSVs.

Reads master_players_new.csv and master_teams_new.csv, applies the locked
Marcels config (R=60, weights 5/2/1, tier discount on), and writes:
    master_players_new_projected.csv
    master_teams_new_projected.csv

Run this AFTER build_new_master.py refreshes the raw CAR masters.

Usage:
    python build_projections.py
"""
import os
import sys

import pandas as pd
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from marcels import add_projections_to_master
from build_new_master import GP_FLOOR_DEFAULT, AVG_SHARE_THRESHOLD, ROLE_ORDER

# Locked Marcels config (matches team_strength.py)
R              = 60
YEAR_WEIGHTS   = (5, 2, 1)


def projected_team_war(master_p_proj,
                        gp_floor=GP_FLOOR_DEFAULT,
                        avg_threshold=AVG_SHARE_THRESHOLD):
    """
    Sum starter proj_WAR per (Team, League, Year) using build_new_master's
    starter-selection rule (top GP, with averaging if two players share games).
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
            rows.append({
                'Team': team, 'League': league, 'Year': year, 'Pos': pos,
                'proj_WAR': float(grp.sort_values('GP', ascending=False)
                                  .iloc[0]['proj_WAR']),
            })

    if not rows:
        return pd.DataFrame(columns=['Team', 'League', 'Year', 'Projected_Team_WAR'])
    sdf = pd.DataFrame(rows)
    return (sdf.groupby(['Team', 'League', 'Year'])['proj_WAR']
               .sum().round(2).reset_index()
               .rename(columns={'proj_WAR': 'Projected_Team_WAR'}))


def main():
    p_in  = os.path.join(_HERE, 'master_players_new.csv')
    t_in  = os.path.join(_HERE, 'master_teams_new.csv')
    p_out = os.path.join(_HERE, 'master_players_new_projected.csv')
    t_out = os.path.join(_HERE, 'master_teams_new_projected.csv')

    print(f"Loading {os.path.basename(p_in)}...")
    master_p = pd.read_csv(p_in)
    print(f"  {len(master_p)} player-rows")

    print(f"Loading {os.path.basename(t_in)}...")
    master_t = pd.read_csv(t_in)
    print(f"  {len(master_t)} team-rows")

    print(f"\nApplying Marcels (R={R}, weights={YEAR_WEIGHTS}, include_current=True)...")
    master_p_proj = add_projections_to_master(
        master_p, R=R, year_weights=YEAR_WEIGHTS,
        shrinkage_method='median', include_current=True,
    )

    print(f"\nAggregating Projected_Team_WAR per team-year...")
    team_proj = projected_team_war(master_p_proj)
    master_t_proj = master_t.merge(
        team_proj, on=['Team', 'League', 'Year'], how='left'
    )
    master_t_proj['Projected_Team_WAR'] = master_t_proj['Projected_Team_WAR'].fillna(0.0)
    master_t_proj['Proj_WAR_per_Game']  = (
        master_t_proj['Projected_Team_WAR'] / master_t_proj['GP']
    ).round(3)

    master_p_proj.to_csv(p_out, index=False)
    master_t_proj.to_csv(t_out, index=False)

    print(f"\nWrote {os.path.basename(p_out)}: {len(master_p_proj)} rows")
    print(f"Wrote {os.path.basename(t_out)}: {len(master_t_proj)} rows")
    print(f"\nMaster size by GP bucket (player rows):")
    bins = [0, 1, 5, 12, 30, 60, 200]
    print(master_p_proj.groupby(pd.cut(master_p_proj['GP'], bins=bins, right=False))
          .size().to_string())


if __name__ == '__main__':
    main()
