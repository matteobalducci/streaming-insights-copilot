"""Predictive baseline: will this stream be skipped?

A skip-prediction model is the ML backbone of a recommender — if you can predict
skips, you can stop serving tracks a user is about to abandon. This trains a
gradient-boosting classifier on the listening events and reports honest metrics
(ROC-AUC + a classification report) on a held-out set.

    python models/train_skip_model.py

Runs on the committed 100k sample; point --fact at the full file for more data.
At streaming scale this same task runs on Spark / BigQuery ML / a feature store —
scikit-learn is the right tool to prove the modeling approach.
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))


def load(fact: str | None) -> pd.DataFrame:
    data = os.path.join(ROOT, "data")
    if not fact:
        full = os.path.join(data, "F_Streams.csv")
        fact = full if os.path.exists(full) else os.path.join(data, "sample", "F_Streams_sample.csv")
    streams = pd.read_csv(fact)
    tracks = pd.read_csv(os.path.join(data, "D_Tracks.csv"))
    df = streams.merge(tracks[["track_id", "main_genre", "is_frontline"]], on="track_id", how="left")
    df["is_weekend"] = pd.to_datetime(df["listen_date"]).dt.dayofweek >= 5
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fact", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = load(args.fact)
    print(f"loaded {len(df):,} events  |  baseline skip rate: {df['is_skipped'].mean():.1%}\n")

    categorical = ["stream_source", "main_genre"]
    numeric = ["listen_hour", "is_subscriber", "is_frontline", "is_weekend"]
    X = df[categorical + numeric].copy()
    for col in numeric:
        X[col] = X[col].astype(int)
    y = df["is_skipped"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=args.seed, stratify=y
    )

    model = Pipeline([
        ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), categorical)], remainder="passthrough")),
        ("clf", HistGradientBoostingClassifier(random_state=args.seed)),
    ])
    # Balance the classes: skips are the minority (~25%), so weight them up or the
    # model just predicts "played" for everything.
    weights = compute_sample_weight("balanced", y_train)
    model.fit(X_train, y_train, clf__sample_weight=weights)

    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print(f"ROC-AUC on held-out set: {auc:.3f}\n")
    print(classification_report(y_test, (proba >= 0.5).astype(int), target_names=["played", "skipped"]))

    # Which signals drive skips? Permutation importance works on any estimator.
    from sklearn.inspection import permutation_importance

    perm = permutation_importance(model, X_test, y_test, n_repeats=3, random_state=args.seed, scoring="roc_auc")
    order = np.argsort(perm.importances_mean)[::-1][:6]
    print("Top skip predictors (permutation importance):")
    for i in order:
        print(f"  {X.columns[i]:<20} {perm.importances_mean[i]:.3f}")


if __name__ == "__main__":
    main()
