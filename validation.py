"""
validation.py — Player-level validation for projection models.

For each (player, year) row where prior data exists, computes a prediction
using only data from years strictly before that row's year, then compares
to the actually-observed CAR.

Reports MAE, RMSE, R² overall and broken down by role and region.
"""
import pandas as pd
import numpy as np
from marcels import (
    project_car, get_player_history, LEAGUE_TIERS, TIER_DISCOUNT,
    YEAR_WEIGHTS, DEFAULT_R
)


# ============================================================================
# PREDICTION FUNCTIONS (each must return float prediction or np.nan)
# ============================================================================

def predict_marcels(master_df, row, role_medians, R=DEFAULT_R,
                    year_weights=YEAR_WEIGHTS, use_tier_discount=True):
    """Marcels projection using ONLY prior-year data (include_current=False)."""
    player, role, region, league, year = (
        row['Player'], row['Pos'], row['Region'], row['League'], row['Year']
    )
    role_mean = role_medians.get((region, league, year, role), 0.0)
    history = get_player_history(
        master_df, player, role, region, year, n_years=len(year_weights) - 1
    )
    
    tier_dict = LEAGUE_TIERS if use_tier_discount else None
    result = project_car(
        observed_war=np.nan, observed_gp=0,
        history_df=history, role_mean=role_mean,
        R=R, year_weights=year_weights, current_year=year,
        target_league=league if use_tier_discount else None,
        league_tiers=tier_dict, tier_discount=TIER_DISCOUNT,
    )
    return result['proj_war']


def predict_last_year(master_df, row):
    """Naive: predict last year's observed CAR, same region. NaN if no prior."""
    player, role, region, year = row['Player'], row['Pos'], row['Region'], row['Year']
    prior = master_df[
        (master_df['Player'] == player) &
        (master_df['Pos'] == role) &
        (master_df['Region'] == region) &
        (master_df['Year'] < year)
    ].sort_values('Year', ascending=False)
    if len(prior) == 0:
        return np.nan
    return float(prior.iloc[0]['WAR'])


def predict_role_mean(master_df, row, role_medians):
    """Naive: predict role median for the league-year being projected into."""
    key = (row['Region'], row['League'], row['Year'], row['Pos'])
    return role_medians.get(key, 0.0)


# ============================================================================
# EVALUATION HARNESS
# ============================================================================

def evaluate(master_df, predictor_name, predictor_fn, min_year=2024,
             require_history=False, **predictor_kwargs):
    """
    Run a predictor across all valid rows and compute error metrics.
    
    Args:
        master_df:        full master_players DataFrame
        predictor_name:   label for results
        predictor_fn:     callable(master_df, row, **kwargs) → float prediction
        min_year:         skip rows before this year (no prior data possible)
        require_history:  if True, only score rows where player has ≥1 prior year
                          (used to compare Marcels vs last-year on intersection)
        predictor_kwargs: passed to predictor_fn
    
    Returns:
        dict with overall metrics + per-role and per-region breakdowns
    """
    # Pre-compute role medians once
    role_medians = (master_df
                    .groupby(['Region', 'League', 'Year', 'Pos'])['WAR']
                    .median()
                    .to_dict())
    
    rows_eval = master_df[master_df['Year'] >= min_year].copy()
    
    if require_history:
        # Filter to rows where player has at least 1 prior year in same region
        has_prior = rows_eval.apply(
            lambda r: len(master_df[
                (master_df['Player'] == r['Player']) &
                (master_df['Pos'] == r['Pos']) &
                (master_df['Region'] == r['Region']) &
                (master_df['Year'] < r['Year'])
            ]) > 0, axis=1
        )
        rows_eval = rows_eval[has_prior]
    
    predictions = []
    for _, row in rows_eval.iterrows():
        if predictor_fn == predict_marcels:
            pred = predictor_fn(master_df, row, role_medians, **predictor_kwargs)
        elif predictor_fn == predict_role_mean:
            pred = predictor_fn(master_df, row, role_medians)
        else:
            pred = predictor_fn(master_df, row, **predictor_kwargs)
        predictions.append(pred)
    
    rows_eval = rows_eval.assign(prediction=predictions)
    rows_eval = rows_eval.dropna(subset=['prediction'])  # naive last-year drops rookies
    
    rows_eval['error'] = rows_eval['WAR'] - rows_eval['prediction']
    rows_eval['abs_err'] = rows_eval['error'].abs()
    rows_eval['sq_err'] = rows_eval['error'] ** 2
    
    # Overall metrics
    n = len(rows_eval)
    mae = rows_eval['abs_err'].mean()
    rmse = np.sqrt(rows_eval['sq_err'].mean())
    var_y = rows_eval['WAR'].var()
    r2 = 1 - (rows_eval['sq_err'].mean() / var_y) if var_y > 0 else 0
    
    # Per-role
    by_role = rows_eval.groupby('Pos').agg(
        n=('error', 'size'),
        mae=('abs_err', 'mean'),
        rmse=('sq_err', lambda s: np.sqrt(s.mean())),
    ).round(2)
    
    # Per-region
    by_region = rows_eval.groupby('Region').agg(
        n=('error', 'size'),
        mae=('abs_err', 'mean'),
        rmse=('sq_err', lambda s: np.sqrt(s.mean())),
    ).round(2)
    
    return {
        'name': predictor_name,
        'n': n,
        'mae': round(mae, 3),
        'rmse': round(rmse, 3),
        'r2': round(r2, 3),
        'by_role': by_role,
        'by_region': by_region,
        'rows': rows_eval,
    }


def compare_configs(master_df, configs, min_year=2024, require_history=True):
    """
    Run multiple Marcels configurations + naive baselines and compare.
    
    `configs` is a list of dicts, each like:
        {'name': '5/2/1 R40 tiered', 'year_weights': (5,2,1), 'R': 40, 'use_tier_discount': True}
    
    Returns DataFrame summary.
    """
    results = []
    
    # Naive baselines
    res_lyc = evaluate(master_df, 'Naive: last-year CAR', predict_last_year,
                       min_year=min_year, require_history=require_history)
    results.append(res_lyc)
    
    res_rm = evaluate(master_df, 'Naive: role median', predict_role_mean,
                      min_year=min_year, require_history=require_history)
    results.append(res_rm)
    
    # Marcels configs
    for cfg in configs:
        name = cfg['name']
        kwargs = {k: v for k, v in cfg.items() if k != 'name'}
        res = evaluate(master_df, name, predict_marcels,
                       min_year=min_year, require_history=require_history, **kwargs)
        results.append(res)
    
    # Build summary DataFrame
    summary = pd.DataFrame([{
        'predictor': r['name'],
        'n': r['n'],
        'MAE': r['mae'],
        'RMSE': r['rmse'],
        'R²': r['r2'],
    } for r in results])
    
    return summary, results
