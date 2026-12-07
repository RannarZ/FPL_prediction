#!/usr/bin/env python3
"""
Refresh the current FPL season from the official API and merge it into the dataset.

Why: the vaastav GitHub repo lags the live game (it only has GW 1-6 for 2026-27,
while the API is already at GW 9+). This pulls the authoritative current-season
gameweek history + upcoming fixtures so the model can (a) use the latest gameweeks
and (b) know each player's next opponent.

Outputs:
  api_current_season.csv      -> current season, one row per player per gameweek (37-col schema)
  api_upcoming_fixtures.csv   -> GW 10-38 fixtures per player (for the "next GW" features)
  cleaned_merged_seasons_FULL.csv -> updated full dataset (2026-27 replaced with API data)

Re-run any time to refresh. ~600 small requests; polite 50ms delay between calls.
"""
import json
import sys
import time
import urllib.request

import pandas as pd

BASE = 'https://fantasy.premierleague.com/api'
SEASON = '2026-27'
SLEEP = 0.05  # seconds between requests (be polite to the API)

POS = {'1': 'GK', '2': 'DEF', '3': 'MID', '4': 'FWD'}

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


def get_json(url, retries=3):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode('utf-8'))
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(1.0 * (attempt + 1))


def main():
    print('fetching bootstrap-static ...')
    boot = get_json(f'{BASE}/bootstrap-static/')

    teams = {t['id']: t['name'].strip() for t in boot['teams']}
    players = {}
    for e in boot['elements']:
        players[e['id']] = {
            'name': f"{e['first_name']} {e['second_name']}".strip(),
            'position': POS.get(str(e['element_type']), 'MID'),
            'team_id': e['team'],
        }
    print(f'{len(players)} players, {len(teams)} teams')

    rows = []
    upcoming = []
    failed = []

    for i, (pid, meta) in enumerate(sorted(players.items()), 1):
        try:
            es = get_json(f'{BASE}/element-summary/{pid}/')
        except Exception as e:
            failed.append((pid, str(e)))
            continue

        for h in es.get('history', []):
            rnd = h.get('round')
            if rnd is None:
                continue
            rows.append({
                'season_x': SEASON,
                'name': meta['name'],
                'position': meta['position'],
                'team_x': teams.get(meta['team_id'], ''),
                'assists': h.get('assists'),
                'bonus': h.get('bonus'),
                'bps': h.get('bps'),
                'clean_sheets': h.get('clean_sheets'),
                'creativity': h.get('creativity'),
                'element': pid,
                'fixture': h.get('fixture'),
                'goals_conceded': h.get('goals_conceded'),
                'goals_scored': h.get('goals_scored'),
                'ict_index': h.get('ict_index'),
                'influence': h.get('influence'),
                'kickoff_time': h.get('kickoff_time'),
                'minutes': h.get('minutes'),
                'opponent_team': h.get('opponent_team'),
                'opp_team_name': teams.get(h.get('opponent_team'), ''),
                'own_goals': h.get('own_goals'),
                'penalties_missed': h.get('penalties_missed'),
                'penalties_saved': h.get('penalties_saved'),
                'red_cards': h.get('red_cards'),
                'round': rnd,
                'saves': h.get('saves'),
                'selected': h.get('selected'),
                'team_a_score': h.get('team_a_score'),
                'team_h_score': h.get('team_h_score'),
                'threat': h.get('threat'),
                'total_points': h.get('total_points'),
                'transfers_balance': h.get('transfers_balance'),
                'transfers_in': h.get('transfers_in'),
                'transfers_out': h.get('transfers_out'),
                'value': h.get('value'),
                'was_home': h.get('was_home'),
                'yellow_cards': h.get('yellow_cards'),
                'GW': rnd,
            })

        for f in es.get('fixtures', []):
            if f.get('event') is None:
                continue
            # element-summary fixtures use team_h/team_a, not opponent_team.
            # the player's opponent is the other team in the fixture.
            opp_id = f.get('team_a') if f.get('is_home') else f.get('team_h')
            upcoming.append({
                'season_x': SEASON,
                'element': pid,
                'name': meta['name'],
                'position': meta['position'],
                'team_x': teams.get(meta['team_id'], ''),
                'GW': f.get('event'),
                'opponent_team': opp_id,
                'opp_team_name': teams.get(opp_id, ''),
                'was_home': f.get('is_home'),
                'kickoff_time': f.get('kickoff_time'),
                'difficulty': f.get('difficulty'),
            })

        if i % 100 == 0:
            print(f'  ...{i}/{len(players)} players')
        time.sleep(SLEEP)

    hist = pd.DataFrame(rows, columns=TARGET_COLS)
    hist = hist.sort_values(['GW', 'element']).reset_index(drop=True)

    fix = pd.DataFrame(upcoming).drop_duplicates(subset=['element', 'GW'])

    hist.to_csv('api_current_season.csv', index=False)
    fix.to_csv('api_upcoming_fixtures.csv', index=False)
    print(f'saved api_current_season.csv ({len(hist)} rows, GW {hist["GW"].min()}-{hist["GW"].max()})')
    print(f'saved api_upcoming_fixtures.csv ({len(fix)} rows, GW {fix["GW"].min()}-{fix["GW"].max()})')
    if failed:
        print(f'failed players: {len(failed)} -> {failed[:5]}')

    # merge into the full dataset (replace the current season)
    full = pd.read_csv('cleaned_merged_seasons_FULL.csv', low_memory=False)
    full = full[full['season_x'] != SEASON]
    full = pd.concat([full, hist], ignore_index=True)

    for c in ['element', 'fixture', 'opponent_team', 'round', 'GW', 'total_points',
              'minutes', 'value', 'selected']:
        full[c] = pd.to_numeric(full[c], errors='coerce')

    full = full.sort_values(['season_x', 'GW', 'element']).reset_index(drop=True)
    full = full.drop_duplicates().reset_index(drop=True)

    full.to_csv('cleaned_merged_seasons_FULL.csv', index=False)
    print(f'updated cleaned_merged_seasons_FULL.csv -> {len(full)} rows')
    print('2026-27 rows now:', (full['season_x'] == SEASON).sum())
    print('2026-27 GW range:', full[full['season_x'] == SEASON]['GW'].min(),
          '-', full[full['season_x'] == SEASON]['GW'].max())


if __name__ == '__main__':
    main()
