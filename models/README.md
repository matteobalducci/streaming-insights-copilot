# Predictive model — skip prediction

`train_skip_model.py` trains a classifier to answer **"will this stream be
skipped?"** — the ML backbone of a recommender. If you can predict skips, you
can stop serving tracks a user is about to abandon.

- **Model:** `HistGradientBoostingClassifier` in a scikit-learn `Pipeline`
  (one-hot encoding for categoricals), with **balanced class weights** because
  skips are the ~30% minority class.
- **Features:** discovery source, device type, connection type, genre,
  subscription plan, listen hour, and audio features (energy, valence,
  danceability) — joined from the user and track dimensions.
- **Evaluation (100k-row sample, held-out 25%):** ROC-AUC ≈ **0.63**; the model
  catches ~**55%** of skips (recall on the minority class) after balancing.
  Permutation importance shows **stream source** is by far the dominant signal
  (0.11) with device type second (0.01) — the same finding the analytics layer
  and the Power BI Key Influencers surface (algorithmic discovery is skipped
  ~42% vs ~22% for user-driven sources).

```bash
python models/train_skip_model.py            # runs on the sample
python models/train_skip_model.py --fact data/F_Streams.csv   # full data
```

At streaming scale this task runs on Spark / BigQuery ML / a feature store;
scikit-learn is the right tool to prove the modeling approach in a portfolio.
