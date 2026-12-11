import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, roc_auc_score, brier_score_loss
from scipy.stats import spearmanr
import xgboost as xgb
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'FPL_prediction' / 'data' / 'raw'
EXT = ROOT / 'FPL_prediction' / 'data' / 'external'

pd.set_option('display.width', 200)
RNG = 0

#The FPL stats
df = pd.read_csv(RAW / 'cleaned_merged_seasons_FULL.csv', low_memory=False)
#Adding betting data
odds = pd.read_csv(EXT / 'odds_table.csv')

# Functions for data processing
def fill_gaps(group):
    element, season_x = group.name

    gw = group['GW'].astype(int)
    full = pd.DataFrame({'GW': range(gw.min(), gw.max() + 1)})
    out = full.merge(group, on='GW', how='left')

    out['element'] = element
    out['season_x'] = season_x

    for c in ['name', 'position', 'team_x']:
        out[c] = out[c].ffill().bfill()

    for c in ['value', 'selected']:
        out[c] = out[c].ffill().bfill()

    zero = SUM_COLS + [
        'odds_win', 'odds_cs', 'odds_over25', 'odds_opp_win'
    ]

    for c in zero:
        if c in out.columns:
            out[c] = out[c].fillna(0.0)

    return out

def add_features(group):
    group['element'], group['season_x'] = group.name
    for c in ['total_points', 'minutes', 'ict_index', 'goals_scored', 'assists',
              'clean_sheets', 'bonus', 'bps', 'saves', 'influence', 'creativity',
              'threat', 'goals_conceded']:
        group[f'{c}_r3'] = group[c].rolling(3, min_periods=1).mean()
    group['minutes_last_gw'] = group['minutes'].shift(1)
    group['started'] = (group['minutes'] >= 60).astype(int)
    group['appeared'] = (group['minutes'] > 0).astype(int)
    group['bench'] = (group['minutes'] == 0).astype(int)
    group['starts_rate_r5'] = group['started'].rolling(5, min_periods=1).mean()
    group['bench_rate_r5'] = group['bench'].rolling(5, min_periods=1).mean()
    group['appearances_r5'] = group['appeared'].rolling(5, min_periods=1).sum()
    group['gws_since_app'] = (group['GW'] - group['GW'].where(group['minutes'] > 0).ffill()).fillna(38)
    group['points_trend'] = group['total_points_r3'] - group['total_points'].rolling(10, min_periods=1).mean()
    group['points_std_r5'] = group['total_points'].rolling(5, min_periods=1).std().fillna(0)
    group['points_max_r5'] = group['total_points'].rolling(5, min_periods=1).max()
    return group


#Data processing
df['team_x'] = df['team_x'].str.strip()
df['opp_team_name'] = df['opp_team_name'].str.strip()
df['m_home'] = np.where(df['was_home'].astype(bool), df['team_x'], df['opp_team_name'])
df['m_away'] = np.where(df['was_home'].astype(bool), df['opp_team_name'], df['team_x'])
df = df.merge(odds[['season_x','home','away','p_home_win','p_away_win','p_cs_home','p_cs_away','p_over25']],
              left_on=['season_x','m_home','m_away'], right_on=['season_x','home','away'], how='left')
df['odds_win'] = np.where(df['was_home'].astype(bool), df['p_home_win'], df['p_away_win'])
df['odds_cs']  = np.where(df['was_home'].astype(bool), df['p_cs_home'], df['p_cs_away'])
df['odds_over25'] = df['p_over25']
df['odds_opp_win'] = np.where(df['was_home'].astype(bool), df['p_away_win'], df['p_home_win'])

# Summing together double gameweek stats
SUM_COLS = ['total_points', 'minutes', 'goals_scored', 'assists', 'clean_sheets',
            'goals_conceded', 'bonus', 'bps', 'saves', 'ict_index', 'influence',
            'creativity', 'threat', 'yellow_cards', 'red_cards', 'own_goals',
            'penalties_missed', 'penalties_saved']
agg = {c: 'sum' for c in SUM_COLS}
agg.update({'name': 'first', 'position': 'first', 'team_x': 'first', 'value': 'max',
            'selected': 'max', 'odds_win': 'mean', 'odds_cs': 'mean',
            'odds_over25': 'mean', 'odds_opp_win': 'mean'})
g = df.groupby(['season_x', 'element', 'GW'], as_index=False).agg(agg).sort_values(['element', 'season_x', 'GW'])
# Filling the gaps between gameweeks
g = g.groupby(['element', 'season_x'], group_keys=False).apply(fill_gaps).reset_index(drop=True)

# Adding features
g = g.groupby(['element', 'season_x'], group_keys=False).apply(add_features).reset_index(drop=True)
g['target'] = g.groupby(['element', 'season_x'])['total_points'].shift(-1)
g = g.dropna(subset=['target'])

pos_dummies = pd.get_dummies(g['position'], prefix='pos').astype(int)
FORM3 = ['total_points_r3', 'minutes_r3', 'ict_index_r3', 'goals_scored_r3', 'assists_r3',
         'clean_sheets_r3', 'bonus_r3', 'bps_r3', 'saves_r3', 'influence_r3', 'creativity_r3',
         'threat_r3', 'goals_conceded_r3']
AVAIL = ['minutes_last_gw', 'starts_rate_r5', 'bench_rate_r5', 'appearances_r5', 'gws_since_app']
TREND = ['points_trend', 'points_std_r5', 'points_max_r5']
ODDS = ['odds_win', 'odds_cs', 'odds_over25', 'odds_opp_win']
BASE = ['value', 'selected'] + FORM3 + AVAIL + TREND + ODDS
X = pd.concat([pos_dummies, g[BASE]], axis=1).fillna(0.0)
y = g['target'].astype(float)

seasons = ['2016-17','2017-18','2018-19','2019-20','2020-21','2021-22','2022-23','2023-24','2024-25','2025-26','2026-27']
tr = g['season_x'].isin(seasons[:8]); va = g['season_x'] == '2024-25'; te = g['season_x'] == '2025-26'
yte = y[te].values

print('\n=== LightGBM ===')

iterations = 10
allMAES = []
allSpearmen = []
estimators = [2300, 2200, 2100, 2000, 1900, 1800, 1700, 1600, 1500]
stats = []
leaves = [120]
for estimator in estimators:
    for leaf in leaves: 
        maes = []
        spearmen = []
        print(f"Number of leaves: {leaf}")
        for i in range(iterations):
            print(f"Training LightGBM regressor iteration {i + 1}")
            lm = lgb.LGBMRegressor(n_estimators=estimator, learning_rate=0.02, num_leaves=leaf, min_child_samples=20,
                                subsample=0.7, colsample_bytree=0.7, n_jobs=-1, random_state=RNG,
                                objective='quantile', alpha=0.5, verbose=-1)
            lm.fit(X[tr].values, np.clip(y[tr].values, 0, None),
                eval_X= (X[va].values),
                eval_y= np.clip(y[va].values, 0, None),
                callbacks=[lgb.early_stopping(100, verbose=False)])
            p_lgb = lm.predict(X[te].values)

            mae = mean_absolute_error(yte, p_lgb)
            spearman = spearmanr(yte, p_lgb).statistic
            maes.append(mae)
            spearmen.append(spearman)

        meanMAEs = sum(maes) / len(maes)
        meanSpearmen = sum(spearmen) / len(spearmen)
        allMAES.append(meanMAEs)
        allSpearmen.append(meanSpearmen)
        stats.append((estimator, leaf))
        #Calculating MAE and Spearman (measures the "ordering" of predictions by player)
        print(f'LightGBM median (leaves: {leaf}, estimators: {estimator}): MAE {meanMAEs:.4f}  Spearman {meanSpearmen:.3f}')
for i in range(len(stats)):
    print(f"Estimators: {stats[i][0]}; Leaves: {stats[i][1]}; MAE: {allMAES[i]:.4f}; Spearman: {allSpearmen[i]:.3f}")
