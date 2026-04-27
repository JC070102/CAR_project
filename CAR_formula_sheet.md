# CAR — Contribution Above Replacement
## Formula Sheet (current configuration, as implemented in `lol_war.py`)

---

## 1. THE TOP-LEVEL EQUATION

For each player, in their role:

```
WAR = (CPS_player − CPS_replacement) / cps_per_win × WAR_SCALE
```

Where:
- **CPS** = Composite Performance Score (a weighted sum of role-specific z-scored components)
- **CPS_replacement** = the 25th percentile CPS among qualifying players in that role
- **cps_per_win** = how many CPS-units equal one team win (calibrated from regression of team quality → win rate)
- **WAR_SCALE = 10** (display multiplier; ≈10 = solid starter, 20+ = elite, 0 = replacement)

---

## 2. GLOBAL PARAMETERS

| Parameter | Value | Purpose |
|---|---|---|
| `DAMPENING` | 0.20 | Fraction of team-context variance subtracted from raw stat (Type 1 adjustments) |
| `K_CAP` | 100.0 | Maximum gold-per-CTR%-point in CTR_adj_GD10 (top lane only) |
| `MIN_GP_REPLACEMENT` | 10 | Floor for inclusion in replacement-level calculation |
| `REPLACEMENT_QUANTILE` | 0.25 | 25th percentile of qualifying CPS = replacement level |
| `WAR_SCALE` | 10 | Display multiplier for final WAR output |

---

## 3. ROLE-SPECIFIC COMPONENT WEIGHTS (must sum to 1.0 per role)

### ADC (5 components)
| Component | Weight | Description |
|---|---|---|
| `DMG_GOLD_ratio` | 0.225 | DMG% / GOLD% — damage output per gold consumed |
| `CSPM` | 0.15 | Farming rate (creep score per minute) |
| `DPM_adj` | 0.225 | Damage per minute, MLR-adjusted |
| `neg_DTH` | 0.20 | Negative death share (survival) |
| `EGPM_adj` | 0.10 | Earned gold per minute, GD15-adjusted |
| `GD10_adj` | 0.10 | Bot lane gold diff at 10, LNE%-adjusted |

### Middle (8 components)
| Component | Weight | Description |
|---|---|---|
| `DMG_GOLD_ratio` | 0.20 | Damage efficiency |
| `XPD10_adj` | 0.10 | XP lead at 10, EGR-adjusted |
| `DPM_adj` | 0.10 | Damage output, MLR-adjusted |
| `KP_residual` | 0.15 | KP above CKPM expectation (regression residual) |
| `GD10_adj` | 0.15 | Laning gold diff, LNE%-adjusted |
| `KS_pct` | 0.10 | Kill-securing rate (raw KS%) |
| `neg_DTH` | 0.10 | Survival |
| `EGPM_adj` | 0.10 | Earned gold, GPR-adjusted |

### Top (6 components)
| Component | Weight | Description |
|---|---|---|
| `CTR_adj_GD10` | 0.15 | GD10 penalised/rewarded for counterpick rate |
| `TLDPS` | 0.25 | Top Lane Damage-Pressure Score (pre-computed composite) |
| `XPD10_adj` | 0.25 | XP differential at 10, EGR-adjusted |
| `KP_residual` | 0.15 | KP above CKPM expectation |
| `neg_DTH_adj` | 0.10 | Survival, DRG%-normalised (map control correction) |
| `D_P15_adj` | 0.10 | (D%P15 / GOLD%) MLR-adjusted — mid/late damage efficiency |

### Jungle (8 components)
| Component | Weight | Description |
|---|---|---|
| `KP_residual` | 0.20 | KP above CKPM expectation |
| `WCPM_type3` | 0.10 | Wards cleared vs rest-of-team |
| `GD10_adj` | 0.10 | Early pathing efficiency, JNG%-adjusted |
| `EGPM_adj` | 0.20 | Camp+skirmish income, JNG%-adjusted |
| `JSAD` | 0.15 | Jungle Style-Adjusted Damage (pre-computed composite) |
| `CSD10_adj` | 0.15 | CS differential at 10, GD15-adjusted |
| `CWPM_type3` | 0.05 | Control wards vs rest-of-team |
| `neg_DTH_adj` | 0.05 | Survival, DRG%-normalised |

### Support (6 components)
| Component | Weight | Description |
|---|---|---|
| `WCPM_type3` | 0.20 | Vision denial vs rest-of-team |
| `KP_residual` | 0.20 | Fight presence above team pace |
| `WPM_type3` | 0.20 | Vision creation vs rest-of-team |
| `CWPM_type3` | 0.10 | Control ward economy |
| `neg_DTH` | 0.15 | Survival |
| `GD10_adj` | 0.15 | Bot lane phase, combined LNE+EGR driver |

### Post-sum modifiers (added after main weighted sum)
- **Jungle:** `+0.06 × (0.50·tz_FD + 0.30·tz_FBN + 0.20·tz_HLD)` — objective attribution scalar
- **Support:** `+0.08 × (0.55·tz_WCPM + 0.45·tz_WPM)` — vision economy scalar

---

## 4. COMPOSITE & DERIVED STATS (formulas)

### Pre-computed composites (already on z-score scale, skip re-normalisation)

**TLDPS — Top Lane Damage-Pressure Score**
```
TLDPS = 0.45 × z(DMG%/GOLD%) + 0.55 × z(TDPG × tower_conv)
        where tower_conv = 0.5·FT% + 0.5·F3T%
```

**JSAD — Jungle Style-Adjusted Damage**
```
JSAD = 0.50 × z(DMG%/GOLD%) + 0.50 × z(EGPM)
```

### Base derived stats (computed for all players)
- `DMG_GOLD_ratio = DMG% / GOLD%`
- `neg_DTH = −DTH%` (so higher = better survival)
- `KS_pct = KS%`
- `tower_conv = 0.5·FT% + 0.5·F3T%`
- `D_P15_adj_raw = D%P15 / GOLD%`

### Top-lane CTR adjustment
```
CTR_adj_GD10 = GD10 − K × CTR%
where K = min(slope from linreg(CTR%, GD10) on top laners, K_CAP)
```

### KP residual (per role)
```
expected_KP = slope·CKPM + intercept   (from linreg of CKPM vs KP within role)
KP_residual = KP − expected_KP
```

---

## 5. ADJUSTMENT TYPES

### Type 1 — Team-context dampening
Subtracts a fraction of team-context z-score from the raw stat:
```
adj = stat − DAMPENING × std(stat) × tz_team_context
```
Where `tz_team_context` is a team-level z-score (MLR, EGR, GD15, LNE%, JNG%, GPR).

| Role | Stat | Team-context z |
|---|---|---|
| ADC | DPM | tz_MLR |
| ADC | EGPM | tz_GD15 |
| ADC | GD10 | tz_LNE |
| Middle | DPM | tz_MLR |
| Middle | XPD10 | tz_EGR |
| Middle | GD10 | tz_LNE |
| Middle | EGPM | tz_GPR |
| Top | XPD10 | tz_EGR |
| Top | D_P15_adj_raw | tz_MLR |
| Jungle | GD10 | tz_JNG |
| Jungle | EGPM | tz_JNG |
| Jungle | CSD10 | tz_GD15 |
| Support | GD10 | tz_LNE_EGR (= 0.5·tz_LNE + 0.5·tz_EGR) |

### Type 1-inverted — DTH% normalisation (Top, Jungle)
```
neg_DTH_adj = neg_DTH + DAMPENING × std(neg_DTH) × tz_DRG
```
(Sign flipped because high map control inflates deaths for these roles.)

### Type 3 — Rest-of-team comparison (vision stats)
```
adj = player_stat − (team_total_stat − player_stat) / 4
    = player_stat − mean(other 4 players' stat)
```
Applied to: WCPM (→ WCPM_type3), WPM (→ WPM_type3), CWPM (→ CWPM_type3).

---

## 6. TEAM Z-SCORES USED

Team-level inputs are z-scored within the league:

| Team stat | z-score column | Used in |
|---|---|---|
| MLR | tz_MLR | DPM_adj, D_P15_adj |
| EGR | tz_EGR | XPD10_adj |
| GD15 | tz_GD15 | EGPM_adj (ADC), CSD10_adj |
| LNE% | tz_LNE | GD10_adj (ADC, Mid) |
| JNG% | tz_JNG | GD10_adj, EGPM_adj (Jungle) |
| CKPM | tz_CKPM | (available, currently unused in main formula) |
| GPR | tz_GPR | EGPM_adj (Mid) |
| FD% | tz_FD | Jungle objective scalar |
| FBN% | tz_FBN | Jungle objective scalar |
| HLD% | tz_HLD | Jungle objective scalar |
| DRG% | tz_DRG | neg_DTH_adj (Top, Jungle) |
| WCPM (team) | tz_WCPM | Support vision scalar |
| WPM (team) | tz_WPM | Support vision scalar |

---

## 7. CPS → WAR CONVERSION

After CPS is computed for all players:

1. **Replacement CPS per role:** 25th percentile of CPS among players with GP ≥ 10 in that role.

2. **Team quality:** GP-weighted average CPS per team:
   ```
   avg_quality_team = Σ (CPS_player × GP_player / GP_team) / N_players
   ```

3. **Cps_per_win regression:**
   ```
   slope_pg = linreg(avg_quality_team, win_rate_team)
   cps_per_win_reg = 5.0 / (|slope_pg| × median_GP)
   ```
   (Five accounts for the five roles; median_GP scales over a season.)

4. **Distribution fallback** (when regression unstable):
   ```
   cps_span = Q90(CPS) − Q25(CPS)   among GP ≥ 10
   cps_per_win_dist = cps_span / 3.0
   ```
   This anchors a Q90 player at ~30 WAR.

5. **Selection:** Use regression if it falls in [0.15, 8.0]; otherwise fallback.

6. **Final WAR:**
   ```
   WAR = (CPS − repl_CPS) / cps_per_win × 10
   ```

---

## 8. AGGREGATION RULES (for multi-split inputs, e.g. full-year datasets)

When combining player stats across multiple Oracle's Elixir split CSVs:

- **Counts** (K, D, A, STL): summed
- **Rates** (W%, KP, KS%, DTH%, FB%, CSPM, DPM, EGPM, GD10, etc.): GP-weighted average
- **KDA**: recomputed from summed K/D/A
- **Team assignment**: highest-GP team (for multi-team-in-year players)
- **Role uniqueness**: keyed on (Player, Pos), so a role-swap creates two separate entries

---

## 9. INPUTS REQUIRED (column-level)

### Player CSV columns the model reads
```
Player, Team, Pos, GP, W%, CTR%, K, D, A, KDA, KP, KS%, DTH%, FB%,
GD10, XPD10, CSD10, CSPM, CS%P15, DPM, DMG%, D%P15, TDPG, EGPM, GOLD%,
STL, WPM, CWPM, WCPM
```

### Team CSV columns the model reads
```
Team, GP, W, L, AGT, K, D, KD, CKPM, GPR, GSPD, EGR, MLR, GD15,
FB%, FT%, F3T%, PPG, HLD%, GRB%, FD%, DRG%, ELD%, FBN%, BN%,
LNE%, JNG%, WPM, CWPM, WCPM
```

### Critical proprietary OE inputs (cannot be reconstructed from per-game data)
- **EGR** (Early Game Rating, team)
- **MLR** (Mid/Late Rating, team)
- **D%P15** (player damage share post-15 minutes)
