# Transformer model — summary (Mattias)

## What it is

A small transformer that reads a player's last 10 gameweeks as a sequence and
predicts next week's points. Instead of hand-made rolling averages, the model
learns its own temporal patterns from the sequence itself.

## Results

| Set | MAE | Spearman |
|---|---|---|
| Validation (2024-25) | 0.9235 | — |
| Test (2025-26) | 0.8756 | 0.700 |

## Main components

- **Sequence input:** last 10 gameweeks × 8 stats (minutes, points, goals,
  assists, clean sheets, ICT, saves, bonus), zero-padded when a player was absent.
- **Architecture:** 2 transformer encoder layers, 4 attention heads, embedding
  size 32, mean-pooling over the sequence.
- **Context:** position one-hot, price, ownership, rolling form features and
  bookmaker odds — concatenated to the pooled sequence embedding.
- **Training:** L1 loss (matches the MAE objective), Adam, 12 epochs, batch 1024.

## Takeaway

It clearly learns (MAE 0.88 vs the 1.06 form baseline), but it does **not** beat
the tree models (LightGBM 0.862, Tweedie ~0.93 val). That is the expected and
useful finding: for this tabular problem, engineered features + gradient boosting
win over learned sequence representations. Kept in the comparison as the
deep-learning alternative.
