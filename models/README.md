# Predictive model — skip prediction

`train_skip_model.py` trains a classifier to answer **"will this stream be
skipped?"** — the ML backbone of a recommender. If you can predict skips, you
can stop serving tracks a user is about to abandon.

- **Model:** `HistGradientBoostingClassifier` in a scikit-learn `Pipeline`
  (one-hot encoding for categoricals), with **balanced class weights** because
  skips are the ~25% minority class.
- **Features:** stream source, genre, listen hour, subscriber flag, frontline
  flag, weekend flag.
- **Evaluation (100k-row sample, held-out 25%):** ROC-AUC ≈ **0.66**;
  the model catches ~**64%** of skips (recall on the minority class) after
  balancing. Permutation importance shows **stream source** is the dominant
  signal — the same finding the analytics layer surfaces (algorithmic
  discovery is skipped far more than user-driven sources).

```bash
python models/train_skip_model.py            # runs on the sample
python models/train_skip_model.py --fact data/F_Streams.csv   # full data
```

At streaming scale this task runs on Spark / BigQuery ML / a feature store;
scikit-learn is the right tool to prove the modeling approach in a portfolio.
