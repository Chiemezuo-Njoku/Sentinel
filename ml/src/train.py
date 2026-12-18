"""
train.py: train Sentinel's fraud model.

Run from the ml/ folder:
    python src/train.py               # full training data
    python src/train.py --sample 0.2  # quick run on 20% of cards (for testing)

What it does:
  1. Loads data/fraudTrain.csv and builds features with features.py.
  2. Splits by TIME: the earliest 80% of payments for training, the latest 20% for
     validation. (A random split would let the model peek at the future.)
  3. Trains two models with class weighting (fraud is only ~0.58% of payments):
       - Logistic regression (simple baseline)
       - Gradient boosting (can learn ranges, like "fraud is mostly $250-$1,400")
  4. Keeps the one with the better PR-AUC on validation.
  5. Picks the "review" and "block" thresholds on validation.
  6. Saves models/model.joblib and reports/train_metrics.json.

data/fraudTest.csv is NOT touched here. evaluate.py uses it for the final, honest score.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURE_COLUMNS, build_features, prepare_kaggle  # noqa: E402

ML_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Threshold targets (chosen on validation data):
REVIEW_TARGET_RECALL = 0.90     # "review" should catch at least 90% of fraud
BLOCK_TARGET_PRECISION = 0.90   # "block" should be right at least 90% of the time
VALIDATION_FRACTION = 0.20
RANDOM_STATE = 42


def load_data(path, sample):
    print(f"Loading {path} ...")
    raw = pd.read_csv(path)
    df = prepare_kaggle(raw)
    if sample < 1.0:
        # Sample whole cards, so each card's history stays complete.
        cards = df["card_id"].drop_duplicates().sample(frac=sample, random_state=RANDOM_STATE)
        df = df[df["card_id"].isin(cards)]
    print(f"  {len(df):,} payments, {df['card_id'].nunique():,} cards, "
          f"fraud rate {df['is_fraud'].mean():.2%}")
    return df


def time_split(df, fraction):
    """Earliest payments for training, latest for validation."""
    cutoff = df["timestamp"].quantile(1 - fraction)
    train = df[df["timestamp"] < cutoff]
    valid = df[df["timestamp"] >= cutoff]
    print(f"  Train: {len(train):,} payments before {cutoff:%Y-%m-%d}")
    print(f"  Valid: {len(valid):,} payments from {cutoff:%Y-%m-%d} on")
    return train, valid


def candidate_models():
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            class_weight="balanced",
            max_iter=300,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
        ),
    }


def pick_thresholds(y_true, scores):
    """
    review: highest threshold that still catches >= 90% of fraud.
    block:  lowest threshold where flagged payments are >= 90% fraud.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]  # line up with thresholds

    ok_recall = np.where(recall >= REVIEW_TARGET_RECALL)[0]
    review = float(thresholds[ok_recall[-1]]) if len(ok_recall) else float(thresholds[0])

    ok_precision = np.where(precision >= BLOCK_TARGET_PRECISION)[0]
    block = float(thresholds[ok_precision[0]]) if len(ok_precision) else 1.0

    block = max(block, review)  # "block" must never be easier to trigger than "review"
    return {"review": review, "block": block}


def summarize(y_true, scores, thresholds):
    """Precision and recall at each threshold, in plain numbers."""
    out = {}
    for name, t in thresholds.items():
        flagged = scores >= t
        tp = int((flagged & (y_true == 1)).sum())
        out[name] = {
            "threshold": round(t, 4),
            "flagged": int(flagged.sum()),
            "precision": round(tp / max(flagged.sum(), 1), 4),
            "recall": round(tp / max((y_true == 1).sum(), 1), 4),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join(ML_DIR, "data", "fraudTrain.csv"))
    parser.add_argument("--sample", type=float, default=1.0,
                        help="fraction of cards to use (e.g. 0.2 for a quick run)")
    args = parser.parse_args()

    df = load_data(args.data, args.sample)

    print("Building features ...")
    df = build_features(df)
    train, valid = time_split(df, VALIDATION_FRACTION)
    X_train, y_train = train[FEATURE_COLUMNS], train["is_fraud"].values
    X_valid, y_valid = valid[FEATURE_COLUMNS], valid["is_fraud"].values

    results, fitted = {}, {}
    for name, model in candidate_models().items():
        print(f"Training {name} ...")
        model.fit(X_train, y_train)
        scores = model.predict_proba(X_valid)[:, 1]
        results[name] = round(float(average_precision_score(y_valid, scores)), 4)
        fitted[name] = (model, scores)
        print(f"  Validation PR-AUC: {results[name]}")

    best_name = max(results, key=results.get)
    best_model, best_scores = fitted[best_name]
    thresholds = pick_thresholds(y_valid, best_scores)
    print(f"Best model: {best_name}")
    print(f"Thresholds: review >= {thresholds['review']:.3f}, block >= {thresholds['block']:.3f}")

    # Save the model plus everything the backend needs to use it correctly.
    os.makedirs(os.path.join(ML_DIR, "models"), exist_ok=True)
    os.makedirs(os.path.join(ML_DIR, "reports"), exist_ok=True)
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "thresholds": thresholds,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    model_path = os.path.join(ML_DIR, "models", "model.joblib")
    joblib.dump(bundle, model_path)

    metrics = {
        "data": os.path.basename(args.data),
        "sample": args.sample,
        "train_rows": len(train),
        "valid_rows": len(valid),
        "fraud_rate": round(float(df["is_fraud"].mean()), 5),
        "validation_pr_auc": results,
        "best_model": best_name,
        "thresholds_on_validation": summarize(y_valid, best_scores, thresholds),
        "sklearn_version": sklearn.__version__,
    }
    metrics_path = os.path.join(ML_DIR, "reports", "train_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    size_mb = os.path.getsize(model_path) / 1e6
    print(f"Saved {model_path} ({size_mb:.1f} MB)")
    print(f"Saved {metrics_path}")
    print(json.dumps(metrics["thresholds_on_validation"], indent=2))


if __name__ == "__main__":
    main()