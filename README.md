# Fantasy-Premier-League-prediction-model

Predict next-gameweek Fantasy Premier League (FPL) points for a player. Project
for the Machine Learning course (MTAT.03.227) at University of Tartu.

## Data

The main dataset is **one row per player per gameweek**, covering seasons
2016-17 → 2026-27 (11 seasons, 37 columns).

| File | Description |
|---|---|
| `cleaned_merged_seasons_FULL.csv` | Full merged dataset (~234k rows, all seasons). |
| `api_current_season.csv` | Live 2026-27 gameweek history pulled from the FPL API. |
| `api_upcoming_fixtures.csv` | GW 10–38 fixtures per player (next opponent, home/away, kickoff). |

Upstream source: https://github.com/vaastav/Fantasy-Premier-League

## Scripts

### `build_full_dataset.py`
Downloads the vaastav data and builds the complete merged dataset. It:

- adds the seasons missing from vaastav's own `cleaned_merged_seasons.csv`
  (2018-19, 2019-20, 2024-25, 2025-26, 2026-27);
- back-fills `team_x` for 2016-17 and 2017-18 (null in the upstream file);
- normalises `position` labels (`GKP` → `GK`, `AM` → `MID`);
- remaps the 2019-20 post-COVID gameweeks `39–47` → `30–38`.

```bash
python build_full_dataset.py        # -> cleaned_merged_seasons_FULL.csv
```

### `refresh_api.py`
Pulls the live current season + upcoming fixtures from the official FPL API and
merges them into the dataset, so the data stays current as the season progresses
(no need to wait for the vaastav repo to update).

```bash
python refresh_api.py               # ~2.5 min, ~670 polite API calls
```

Outputs: `api_current_season.csv`, `api_upcoming_fixtures.csv`, and updates
`cleaned_merged_seasons_FULL.csv`.

## Data notes / gotchas

- `total_points` is **per match**, not per gameweek. In a double gameweek a player
  has two rows for the same `GW`; **sum them** to get the gameweek total.
- `value` is price in 0.1m units (e.g. `50` = £5.0m).
- `element` is the player id; `opponent_team` is the opponent's team id.
- `GW` and `round` are the same thing (gameweek number).
- The modelling target is **next-gameweek points** → build features from *prior*
  gameweeks only (avoid leakage).
