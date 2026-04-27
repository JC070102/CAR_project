# Model vs Polymarket — Head-to-Head Brier

_Generated: 2026-04-27T20:54:35.547149Z_

## Overall (matched subset only)

- n = **231**
- model Brier = **0.2149**
- PM Brier (de-vigged) = **0.1097**
- delta (model - PM) = **+0.1052**  _(negative = model better)_
- beat-rate (model_brier < pm_brier) = **17.7%**
- pick accuracy: model **63.2%**, PM **84.0%**
- average vig: **1.11%**

## Per league

| league   |   n |   model_brier |   pm_brier |   beat_rate |   avg_vig |
|:---------|----:|--------------:|-----------:|------------:|----------:|
| LEC      |  57 |        0.2328 |     0.0581 |      0.1053 |    1.7211 |
| PRM      |  49 |        0.2088 |     0.0914 |      0.102  |    2.3663 |
| LCKC     |  42 |        0.2247 |     0.1522 |      0.2143 |    1.6417 |
| LCK      |  38 |        0.2017 |     0.1364 |      0.2105 |   -1.9855 |
| LCP      |  32 |        0.2073 |     0.1402 |      0.375  |    1.1859 |
| LCS      |  13 |        0.1857 |     0.1149 |      0.0769 |    0.8462 |

## Per year

|   year |   n |   model_brier |   pm_brier |   beat_rate |
|-------:|----:|--------------:|-----------:|------------:|
|   2026 | 231 |        0.2149 |     0.1097 |      0.1775 |

## Per (year, league)

|                |   n |   model_brier |   pm_brier |   beat_rate |
|:---------------|----:|--------------:|-----------:|------------:|
| (2026, 'LCK')  |  38 |        0.2017 |     0.1364 |      0.2105 |
| (2026, 'LCKC') |  42 |        0.2247 |     0.1522 |      0.2143 |
| (2026, 'LCP')  |  32 |        0.2073 |     0.1402 |      0.375  |
| (2026, 'LCS')  |  13 |        0.1857 |     0.1149 |      0.0769 |
| (2026, 'LEC')  |  57 |        0.2328 |     0.0581 |      0.1053 |
| (2026, 'PRM')  |  49 |        0.2088 |     0.0914 |      0.102  |

## Sanity / leakage warnings

- none flagged

## How to read this

**Beat-rate interpretation (per the project brief):**
- 30-40% : competitive parity. The model has real signal alongside the market.
- 45-55% : publishable result. Rare for any standalone model.
- 55%+ : either truly exceptional OR overfitting/data leakage. Investigate.

**Selection bias caveat.** This is the matched subset only — every series here is one Polymarket made a market for. That correlates with tier-1 leagues (LCK, LEC, LCS) and high-profile matches. Performance on this subset is *not* representative of model performance on the full validation set; it reflects performance on the games the public also bet on.

**De-vig assumption.** PM's de-vigged probability uses sum-normalization (p1 / (p1+p2)). For binary CLOB markets with vig under ~3%, this is a fine approximation; for legacy AMM markets with wider spreads, it can introduce small bias. The `vig_pct` column lets you filter to only tight markets.

**Closing-line definition.** Snapshot taken `CLOSE_LOOKBACK_MIN` minutes before the market's `endDate` (default 30). Adjusts to the closest available snapshot if 30-min-prior data is missing.
