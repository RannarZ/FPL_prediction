# Project plan — FPL Points Prediction

**Project name:** FPL Points Prediction (predicting next-gameweek points for Fantasy Premier League players)

**Project members:**
- Rannar Zirk — team lead
- Mattias Daum
- Kaarel Lusmägi
- Mohoshena Akhter

Roles: we haven't split things too rigidly yet. The plan is that everyone works on the data and models together, with one person mainly responsible for the data pipeline and one for the final report/presentations. We'll sort the exact split in the first meetings.

---

**Problem statement:**
Fantasy Premier League is a game where you pick real Premier League players and earn points each gameweek based on what they do (goals, assists, clean sheets, minutes and so on). A player's weekly score is usually somewhere between 0 and 20 points.

Our project is about predicting how many points a player will score in the *next* gameweek. The idea is to help answer the kind of questions every FPL manager has: who should I start, who should I transfer in, and who should I captain this week. It's a nice problem because the data is free and clean, and even a small improvement over a simple rule like "just pick whoever scored the most last week" is actually useful in practice.

---

**Objectives:**
We want to train a regression model that predicts a player's points in the next gameweek, and then use those predictions to rank players.

The realistic goal is not to predict exact scores, because points are really noisy (one goal swings a score by a lot). Instead we want to:
- beat a simple baseline (a player's own rolling average, or the global mean) by roughly 5–10% in MAE;
- land somewhere around 2.5–3.5 points MAE per player per gameweek;
- produce rankings that are actually useful, which we'll measure with rank correlation rather than just error.

As a stretch goal we'd like to put a simple captain/transfer recommendation view on top of the predictions.

---

**Data:**
We already have the data sources picked out and have checked that they're accessible.

The main dataset is historical gameweek-by-gameweek data from the vaastav/Fantasy-Premier-League GitHub repo. There's a merged CSV (`cleaned_merged_seasons.csv`) with around 126k player–gameweek rows covering 2016/17 up to 2026/27, and it has the columns we need: total points, minutes, goals, assists, clean sheets, value (price), home/away, opponent team, ICT index and so on.

For the latest season and team/fixture info we'll use the official FPL API (`fantasy.premierleague.com/api/bootstrap-static/`), which returns all players, teams and gameweeks.

The main steps are: download and merge everything into one clean player–gameweek table, build features using only past gameweeks (to avoid leakage), join in opponent and home/away info, and split the data by time so we always test on the most recent weeks.

---

**Methodology:**
This is a regression task. We'll start with a couple of simple baselines so we have something to compare against: the global mean, a player's own rolling average, and just repeating last week's score.

After that we'll try models roughly in this order: Ridge/Lasso, Random Forest, and XGBoost (which will probably end up being the main model). If there's time we might also try a small neural net.

The general approach is to build a solid feature set first, tune hyperparameters with cross-validation on the training period only, and then evaluate once on the held-out recent gameweeks.

---

**Evaluation:**
The main metric is MAE (we'll also look at RMSE), evaluated on a time-based holdout of the most recent gameweeks that the model never saw during training or tuning. We'll compare against the baselines and report the improvement in percent.

Because the target is noisy, we won't chase a high R². We'll also report ranking quality: Spearman correlation between predicted and actual points, plus a "top-N hit rate" (how often a player we predicted in the top 10 actually finishes in the top 10).

---

**Expected challenges:**
- **Noisy target.** One goal changes a score a lot, so we won't get great absolute accuracy. We'll focus on beating baselines and on ranking instead.
- **Data leakage.** It's easy to accidentally use future info (like a player's full-season stats). We'll build every feature from gameweeks strictly before the one being predicted, and use a time-based split.
- **Opponent/team strength.** We need opponent defensive strength, but it has to be computed only from prior gameweeks, otherwise it leaks.
- **Rotation and injuries.** A player might not even play. We'll include minutes/availability features and look at how the model does on starters vs bench players.
- **Data wrangling.** Merging the seasons and API into one clean table is a bit of work. We'll start from the merged CSV and write a script so it's reproducible.

---

**Resources and tools:**
Python 3 with pandas, NumPy, scikit-learn, XGBoost and matplotlib/seaborn. We'll use Google Colab (or local) for experiments and GitHub for shared code. We'll keep track of tasks with the course project-management spreadsheet. No paid APIs or special hardware needed.

---

**Questions for further guidance:**
- Is a time-based split (train on past seasons, test on the latest season's last few gameweeks) the evaluation setup you'd expect, or would you do it differently?
- Do you care more about ranking quality or raw MAE for judging success?
- Is it fine to frame the main contribution as "beating strong baselines and producing useful rankings", since points are inherently noisy?

---

## Milestones and timeline

| WEEK | DATE (end of week) | MILESTONES OR PLANNED ACTIVITIES |
|---|---|---|
| Week 3 | September 28 | — |
| Week 4 | October 4 (teams formed, project chosen) | Team formed, topic chosen, kickoff meeting |
| Week 5 | October 11 | Research the problem domain; explore both data sources; check what fields we have |
| Week 6 | October 18 (project plan deadline) | Submit project plan; set up shared repo and environment; download and merge the data |
| Week 7 | October 25 | Data cleaning, exploratory analysis, decide on the feature set (leakage-safe) |
| Week 8 | November 1 | Feature engineering v1; baseline models; evaluation pipeline with time split |
| Week 9 | November 8 | Ridge/Lasso + Random Forest, compare against baselines |
| Week 10 | November 15 | XGBoost + hyperparameter tuning; ranking metrics (Spearman, top-N) |
| Week 11 | November 22 (intermediate presentations Nov 16–18) | Intermediate presentation; slides and first results |
| Week 12 | November 29 | Improve the model; feature importance and error analysis |
| Week 13 | December 6 | Finalize experiments, lock in results and figures, start the report |
| Week 14 | December 13 | Final presentation prep (slides, demo, rehearsal) |
| Week 15 | December 20 (final presentations Dec 14–16 + team evaluation) | Final presentation; submit team evaluation |
