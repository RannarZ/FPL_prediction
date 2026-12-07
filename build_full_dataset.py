#!/usr/bin/env python3
"""
Build a complete FPL player-gameweek dataset by concatenating the missing seasons
into vaastav's cleaned_merged_seasons.csv.

Adds seasons: 2018-19, 2019-20, 2024-25, 2025-26, 2026-27
(the master CSV only has 2016-17, 2017-18, 2020-21 .. 2023-24).

Output schema is identical to cleaned_merged_seasons.csv (37 columns).
"""
import pandas as pd
import numpy as np

TARGET_COLS = [
    'season_x', 'name', 'position', 'team_x', 'assists', 'bonus', 'bps',
    'clean_sheets', 'creativity', 'element', 'fixture', 'goals_conceded',
    'goals_scored', 'ict_index', 'influence', 'kickoff_time', 'minutes',
    'opponent_team', 'opp_team_name', 'own_goals', 'penalties_missed',
    'penalties_saved', 'red_cards', 'round', 'saves', 'selected',
    'team_a_score', 'team_h_score', 'threat', 'total_points',
    'transfers_balance', 'transfers_in', 'transfers_out', 'value',
    'was_home', 'yellow_cards', 'GW',
]

POS_MAP = {'1': 'GK', '2': 'DEF', '3': 'MID', '4': 'FWD', '5': 'AM'}

BASE = 'https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data'


def clean_name(series):
    return (
        series.astype(str)
        .str.replace('_', ' ', regex=False)
        .str.replace(r'\d+', '', regex=True)
        .str.strip()
    )


def build_team_name_map():
    """(season, team_id) -> team_name for all seasons we need."""
    frames = []

    # master_team_list covers 2016-17 .. 2023-24
    mt = pd.read_csv(f'{BASE}/master_team_list.csv')
    mt = mt.rename(columns={'team': 'team_id', 'team_name': 'team_name'})
    mt['season'] = mt['season'].astype(str)
    frames.append(mt[['season', 'team_id', 'team_name']])

    # newer seasons have per-season teams.csv (id -> name)
    for season in ['2024-25', '2025-26', '2026-27']:
        t = pd.read_csv(f'{BASE}/{season}/teams.csv')
        tmp = pd.DataFrame({
            'season': season,
            'team_id': t['id'].astype(int),
            'team_name': t['name'],
        })
        frames.append(tmp)

    out = pd.concat(frames, ignore_index=True)
    out['team_id'] = out['team_id'].astype(int)
    out['team_name'] = out['team_name'].astype(str).str.strip()
    return out.drop_duplicates(subset=['season', 'team_id'])


def load_merged_gw(season):
    """Load a season's merged_gw.csv and drop the columns not in the target schema."""
    enc = 'latin-1' if season == '2018-19' else 'utf-8'
    df = pd.read_csv(f'{BASE}/{season}/gws/merged_gw.csv', encoding=enc, low_memory=False)
    df['season_x'] = season
    return df


def add_position_and_team_old(df, season, team_names):
    """2018-19 / 2019-20 lack 'position' and 'team' in merged_gw; derive from players_raw."""
    enc = 'latin-1' if season == '2018-19' else 'utf-8'
    pr = pd.read_csv(f'{BASE}/{season}/players_raw.csv', encoding=enc, low_memory=False)
    pr['position'] = pr['element_type'].astype(str).map(POS_MAP)
    pr['team_id'] = pr['team'].astype(int)
    pr = pr[['id', 'position', 'team_id']].rename(columns={'id': 'element'})
    pr['element'] = pr['element'].astype(int)

    tn = team_names[team_names['season'] == season].copy()
    pr = pr.merge(tn, on='team_id', how='left')
    pr = pr[['element', 'position', 'team_name']]

    df = df.merge(pr, on='element', how='left')
    df['team_x'] = df['team_name']
    return df


def fill_team_x_for_old_season(df, season, team_names):
    """2016-17 / 2017-18 have position but NULL team_x in the master file;
    back-fill team_x from players_raw (element -> team id -> team name)."""
    enc = 'latin-1'
    pr = pd.read_csv(f'{BASE}/{season}/players_raw.csv', encoding=enc, low_memory=False)
    pr = pr[['id', 'team']].rename(columns={'id': 'element', 'team': 'team_id'})
    pr['element'] = pr['element'].astype(int)
    pr['team_id'] = pr['team_id'].astype(int)
    tn = team_names[team_names['season'] == season][['team_id', 'team_name']]
    pr = pr.merge(tn, on='team_id', how='left')[['element', 'team_name']]

    mask = (df['season_x'] == season) & (df['team_x'].isna())
    m = df.loc[mask, ['element']].copy()
    m['element'] = m['element'].astype(int)
    m = m.merge(pr, on='element', how='left')
    df.loc[mask, 'team_x'] = m['team_name'].values
    return df


def build_season(season, team_names):
    df = load_merged_gw(season)

    if season in ('2018-19', '2019-20'):
        df = add_position_and_team_old(df, season, team_names)
    else:
        # 2024-25+ already have position and team (team is the name string)
        df['team_x'] = df['team'].astype(str).str.strip()

    # opponent team name: (season, opponent_team id) -> name
    tn = team_names[team_names['season'] == season].copy()
    tn = tn.rename(columns={'team_id': 'opponent_team', 'team_name': 'opp_team_name'})
    df['opponent_team'] = df['opponent_team'].astype(int)
    df = df.merge(tn, on='opponent_team', how='left')

    # clean player name (same as vaastav)
    df['name'] = clean_name(df['name'])

    # only keep target columns, in exact order
    missing = [c for c in TARGET_COLS if c not in df.columns]
    if missing:
        raise ValueError(f'{season}: missing columns {missing}')
    df = df[TARGET_COLS]

    # drop rows with no position (players who don't exist in a season snapshot)
    df = df[df['position'].notnull()]
    return df


def normalize_season_quirks(df):
    """Small data-cleanliness fixes that are part of producing a consistent table.
    - 2019-20 (COVID season): vaastav labels the post-restart gameweeks 39-47
      instead of the official 30-38. Remap to 30-38.
    - Normalise inconsistent position labels (GKP->GK, AM->MID).
    """
    m = df['season_x'] == '2019-20'
    remap = {39 + i: 30 + i for i in range(9)}  # 39..47 -> 30..38
    df.loc[m, 'round'] = df.loc[m, 'round'].replace(remap)
    df.loc[m, 'GW'] = df.loc[m, 'GW'].replace(remap)

    df['position'] = df['position'].replace({'GKP': 'GK', 'AM': 'MID'})
    return df


def main():
    team_names = build_team_name_map()

    # existing master file
    existing = pd.read_csv(f'{BASE}/cleaned_merged_seasons.csv', low_memory=False)

    # fix pre-existing team_x gaps in the master file
    for season in ['2016-17', '2017-18']:
        existing = fill_team_x_for_old_season(existing, season, team_names)

    new = []
    for season in ['2018-19', '2019-20', '2024-25', '2025-26', '2026-27']:
        print(f'building {season} ...')
        new.append(build_season(season, team_names))

    full = pd.concat([existing] + new, ignore_index=True)

    full = normalize_season_quirks(full)

    # ensure key numeric columns are numeric
    for c in ['element', 'fixture', 'opponent_team', 'round', 'GW', 'total_points',
              'minutes', 'value', 'selected']:
        full[c] = pd.to_numeric(full[c], errors='coerce')

    # sort by season then gameweek (keep stable, tidy output)
    full = full.sort_values(['season_x', 'GW', 'element']).reset_index(drop=True)

    # drop any fully-duplicate rows
    before = len(full)
    full = full.drop_duplicates().reset_index(drop=True)
    print(f'rows: {before} -> {len(full)} (after dedupe)')

    full.to_csv('cleaned_merged_seasons_FULL.csv', index=False)
    print('saved cleaned_merged_seasons_FULL.csv')

    # summary
    print('\nrows per season:')
    print(full['season_x'].value_counts().sort_index().to_string())
    print('\nany nulls in key cols:')
    print(full[['total_points', 'minutes', 'value', 'position', 'team_x',
                'opp_team_name']].isna().sum().to_string())


if __name__ == '__main__':
    main()
