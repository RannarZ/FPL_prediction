"""Transformer model for FPL next-gameweek points.

Idea: instead of hand-made rolling averages, feed the player's last 10 gameweeks
into a small transformer as a sequence. The transformer can learn its own temporal
patterns (e.g. "minutes dropping for 3 weeks in a row = rotation risk") and then a
small head predicts next week's points. Context features (position, price, odds)
are concatenated to the pooled sequence embedding.

Honest result: it learns something, but the trees with engineered features still win.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr

torch.manual_seed(0)
np.random.seed(0)

# paths (repo root is one level up from this file)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
EXT = ROOT / 'data' / 'external'

# ---------- 1. load data ----------
df = pd.read_csv(RAW / 'cleaned_merged_seasons_FULL.csv', low_memory=False)
odds = pd.read_csv(EXT / 'odds_table.csv')

df['team_x'] = df['team_x'].str.strip()
df['opp_team_name'] = df['opp_team_name'].str.strip()
df['m_home'] = np.where(df['was_home'].astype(bool), df['team_x'], df['opp_team_name'])
df['m_away'] = np.where(df['was_home'].astype(bool), df['opp_team_name'], df['team_x'])
df = df.merge(odds[['season_x', 'home', 'away', 'p_home_win', 'p_away_win',
                    'p_cs_home', 'p_cs_away', 'p_over25']],
              left_on=['season_x', 'm_home', 'm_away'],
              right_on=['season_x', 'home', 'away'], how='left')
df['odds_win'] = np.where(df['was_home'].astype(bool), df['p_home_win'], df['p_away_win'])
df['odds_cs'] = np.where(df['was_home'].astype(bool), df['p_cs_home'], df['p_cs_away'])
df['odds_over25'] = df['p_over25']
df['odds_opp_win'] = np.where(df['was_home'].astype(bool), df['p_away_win'], df['p_home_win'])

# ---------- 2. one row per player per gameweek ----------
SUM_COLS = ['total_points', 'minutes', 'goals_scored', 'assists', 'clean_sheets',
            'goals_conceded', 'bonus', 'bps', 'saves', 'ict_index', 'influence',
            'creativity', 'threat', 'yellow_cards', 'red_cards', 'own_goals',
            'penalties_missed', 'penalties_saved']
agg = {c: 'sum' for c in SUM_COLS}
agg.update({'name': 'first', 'position': 'first', 'team_x': 'first', 'value': 'max',
            'selected': 'max', 'odds_win': 'mean', 'odds_cs': 'mean',
            'odds_over25': 'mean', 'odds_opp_win': 'mean'})
g = df.groupby(['season_x', 'element', 'GW'], as_index=False).agg(agg)
g = g.sort_values(['element', 'season_x', 'GW'])


# missing gameweeks (player absent) = zero row, so sequences line up with real weeks
def fill_missing_weeks(group):
    gw = group['GW'].astype(int)
    full = pd.DataFrame({'GW': range(gw.min(), gw.max() + 1)})
    out = full.merge(group, on='GW', how='left')
    for c in ['season_x', 'element', 'name', 'position', 'team_x']:
        out[c] = out[c].ffill().bfill()
    for c in ['value', 'selected']:
        out[c] = out[c].ffill().bfill()
    for c in SUM_COLS + ['odds_win', 'odds_cs', 'odds_over25', 'odds_opp_win']:
        out[c] = out[c].fillna(0.0)
    return out

g = g.groupby(['element', 'season_x'], group_keys=False).apply(fill_missing_weeks)
g = g.reset_index(drop=True)

# ---------- 3. tabular context features (same family as the tree models) ----------
def add_features(group):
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

g = g.groupby(['element', 'season_x'], group_keys=False).apply(add_features)
g = g.reset_index(drop=True)

# target: next gameweek points
g['target'] = g.groupby(['element', 'season_x'])['total_points'].shift(-1)
g = g.dropna(subset=['target'])

pos_dummies = pd.get_dummies(g['position'], prefix='pos').astype(int)
FORM3 = ['total_points_r3', 'minutes_r3', 'ict_index_r3', 'goals_scored_r3', 'assists_r3',
         'clean_sheets_r3', 'bonus_r3', 'bps_r3', 'saves_r3', 'influence_r3',
         'creativity_r3', 'threat_r3', 'goals_conceded_r3']
AVAIL = ['minutes_last_gw', 'starts_rate_r5', 'bench_rate_r5', 'appearances_r5', 'gws_since_app']
TREND = ['points_trend', 'points_std_r5', 'points_max_r5']
ODDS = ['odds_win', 'odds_cs', 'odds_over25', 'odds_opp_win']
ctx = pd.concat([pos_dummies, g[['value', 'selected'] + FORM3 + AVAIL + TREND + ODDS]],
                axis=1).fillna(0.0)
y = g['target'].astype(float)

# ---------- 4. sequences: last 10 gameweeks of raw stats ----------
SEQ_STATS = ['minutes', 'total_points', 'goals_scored', 'assists',
             'clean_sheets', 'ict_index', 'saves', 'bonus']
WINDOW = 10

seq_parts = [g.groupby(['element', 'season_x'])[SEQ_STATS].shift(lag)
             for lag in range(WINDOW - 1, -1, -1)]
seqs = np.stack(seq_parts, axis=1).astype(np.float32)      # [n, 10, 8]
seqs = np.nan_to_num(seqs, nan=0.0)

# ---------- 5. split (same as the other models) ----------
seasons = ['2016-17', '2017-18', '2018-19', '2019-20', '2020-21', '2021-22',
           '2022-23', '2023-24', '2024-25', '2025-26', '2026-27']
tr = g['season_x'].isin(seasons[:8])
va = g['season_x'] == '2024-25'
te = g['season_x'] == '2025-26'
print(f'train {tr.sum()} | val {va.sum()} | test {te.sum()}')

# standardize with train stats
s_mean = seqs[tr].reshape(-1, len(SEQ_STATS)).mean(0)
s_std = seqs[tr].reshape(-1, len(SEQ_STATS)).std(0) + 1e-6
seqs = (seqs - s_mean) / s_std

C = ctx.values.astype(np.float32)
c_mean = C[tr].mean(0)
c_std = C[tr].std(0) + 1e-6
C = (C - c_mean) / c_std

# ---------- 6. the model ----------
class PlayerTransformer(nn.Module):
    """Small transformer: 2 encoder layers, 4 heads, embedding 32.
    Reads [batch, 10, 8] sequence, pools it, adds context, predicts one number."""

    def __init__(self, seq_dim, ctx_dim, d_model=32, heads=4, layers=2):
        super().__init__()
        self.seq_proj = nn.Linear(seq_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=64,
                                               dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, layers)
        self.head = nn.Sequential(nn.Linear(d_model + ctx_dim, 32),
                                  nn.ReLU(),
                                  nn.Linear(32, 1))

    def forward(self, seq, context):
        x = self.seq_proj(seq)                  # [B, 10, 32]
        x = self.encoder(x)                     # self-attention over the 10 weeks
        x = x.mean(dim=1)                       # pool the sequence
        return self.head(torch.cat([x, context], dim=1)).squeeze(-1)


def clip_round(p):
    return np.clip(np.round(p), 0, None)


def train(model, S_tr, y_tr, C_tr, epochs=12, batch=1024, lr=1e-3):
    """Simple training loop with L1 loss (matches our MAE objective)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    St = torch.tensor(S_tr)
    Ct = torch.tensor(C_tr)
    yt = torch.tensor(np.clip(y_tr, 0, 20), dtype=torch.float32)
    n = len(St)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = nn.functional.l1_loss(model(St[idx], Ct[idx]), yt[idx])
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
        print(f'  epoch {epoch+1:2d}  loss {total_loss/n:.4f}')
    model.eval()


model = PlayerTransformer(seq_dim=len(SEQ_STATS), ctx_dim=C.shape[1])
train(model, seqs[tr], y[tr].values, C[tr])

with torch.no_grad():
    p_val = clip_round(model(torch.tensor(seqs[va]), torch.tensor(C[va])).numpy())
    p_test = clip_round(model(torch.tensor(seqs[te]), torch.tensor(C[te])).numpy())

print(f'\nvalidation (2024-25): MAE {mean_absolute_error(y[va].values, p_val):.4f}')
print(f'test (2025-26):       MAE {mean_absolute_error(y[te].values, p_test):.4f}  '
      f'Spearman {spearmanr(y[te].values, p_test).statistic:.3f}')
