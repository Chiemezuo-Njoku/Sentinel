"""
evaluate.py: the final, honest score for Sentinel's model.

Run from the ml/ folder (after train.py):
    python src/evaluate.py

What it does:
  1. Loads models/model.joblib (the model + thresholds chosen in train.py).
  2. Scores data/fraudTest.csv: later payments the model has never seen.
  3. Reports PR-AUC, and precision/recall at the "review" and "block" thresholds.
  4. Shows which features mattered most.
  5. Saves reports/test_metrics.json and reports/pr_curve.png.

Thresholds are NOT re-tuned here. Tuning them on the test set would make the
results look better than they really are.

Why we also load fraudTrain.csv: the test payments come right after the training
period. To calculate features like "payments in the last hour" or "average past
spend" for the first test payments, we need the cards' earlier history. Features
only ever look backward in time, so this is not leakage. Only test rows are scored.
"""

import argparse
import json
import os
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts to files; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, prepare_kaggle  # noqa: E402

ML_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IMPORTANCE_SAMPLE = 50_000
RANDOM_STATE = 42


def load_bundle(path):
    bundle = joblib.load(path)
    if bundle["sklearn_version"] != sklearn.__version__:
        warnings.warn(
            f"Model was trained with scikit-learn {bundle['sklearn_version']} "
            f"but you have {sklearn.__version__}. Scores may differ."
        )
    return bundle


def build_test_features(train_path, test_path):
    """Build features using train history + test payments, then keep only test rows."""
    print("Loading data ...")
    train = prepare_kaggle(pd.read_csv(train_path)).assign(split="train")
    test = prepare_kaggle(pd.read_csv(test_path)).assign(split="test")
    both = pd.concat([train, test], ignore_index=True)
    print(f"  Test: {len(test):,} payments, fraud rate {test['is_fraud'].mean():.2%}")

    print("Building features (with earlier history) ...")
    both = build_features(both)
    return both[both["split"] == "test"].reset_index(drop=True)


def results_at(y, scores, amounts, threshold):
    flagged = scores >= threshold
    fraud = y == 1
    tp = int((flagged & fraud).sum())
    fp = int((flagged & ~fraud).sum())
    fn = int((~flagged & fraud).sum())
    return {
        "threshold": round(float(threshold), 4),
        "flagged": int(flagged.sum()),
        "flagged_pct": round(float(flagged.mean()), 4),
        "fraud_caught": tp,
        "fraud_missed": fn,
        "false_alarms": fp,
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "fraud_dollars_caught": round(float(amounts[flagged & fraud].sum()), 2),
        "fraud_dollars_total": round(float(amounts[fraud].sum()), 2),
    }


def feature_importance(model, X, y):
    """How much PR-AUC drops when each feature is shuffled (on a sample, for speed)."""
    if len(X) > IMPORTANCE_SAMPLE:
        idx = np.random.default_rng(RANDOM_STATE).choice(len(X), IMPORTANCE_SAMPLE, replace=False)
        X, y = X.iloc[idx], y[idx]
    result = permutation_importance(
        model, X, y, scoring="average_precision", n_repeats=3, random_state=RANDOM_STATE
    )
    order = np.argsort(result.importances_mean)[::-1]
    return {X.columns[i]: round(float(result.importances_mean[i]), 4) for i in order}


def plot_pr_curve(y, scores, thresholds, pr_auc, baseline, path):
    precision, recall, _ = precision_recall_curve(y, scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f"Sentinel (PR-AUC {pr_auc:.2f})")
    ax.axhline(baseline, linestyle="--", color="gray", label=f"Random guessing ({baseline:.3f})")
    for name, marker in [("review", "o"), ("block", "s")]:
        r = thresholds[name]
        ax.scatter(r["recall"], r["precision"], marker=marker, s=60, zorder=3,
                   label=f"{name}: {r['recall']:.0%} recall, {r['precision']:.0%} precision")
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of flags that are fraud)")
    ax.set_title("Precision-recall on unseen test data")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.path.join(ML_DIR, "models", "model.joblib"))
    parser.add_argument("--train", default=os.path.join(ML_DIR, "data", "fraudTrain.csv"))
    parser.add_argument("--test", default=os.path.join(ML_DIR, "data", "fraudTest.csv"))
    args = parser.parse_args()

    bundle = load_bundle(args.model)
    model, cols, thr = bundle["model"], bundle["feature_columns"], bundle["thresholds"]
    print(f"Model: {bundle['model_name']} (trained {bundle['trained_at']})")

    test = build_test_features(args.train, args.test)
    X, y, amounts = test[cols], test["is_fraud"].values, test["amount"].values

    print("Scoring ...")
    scores = model.predict_proba(X)[:, 1]
    pr_auc = float(average_precision_score(y, scores))
    baseline = float(y.mean())

    at = {name: results_at(y, scores, amounts, t) for name, t in thr.items()}

    print("Measuring feature importance ...")
    importance = feature_importance(model, X, y)

    os.makedirs(os.path.join(ML_DIR, "reports"), exist_ok=True)
    plot_path = os.path.join(ML_DIR, "reports", "pr_curve.png")
    plot_pr_curve(y, scores, at, pr_auc, baseline, plot_path)

    metrics = {
        "model": bundle["model_name"],
        "test_rows": len(test),
        "test_fraud_rate": round(baseline, 5),
        "pr_auc": round(pr_auc, 4),
        "pr_auc_vs_random": round(pr_auc / baseline, 1),
        "review": at["review"],
        "block": at["block"],
        "feature_importance": importance,
    }
    metrics_path = os.path.join(ML_DIR, "reports", "test_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    r, b = at["review"], at["block"]
    print("\n=== Test results (unseen data) ===")
    print(f"PR-AUC: {pr_auc:.3f}  (random guessing: {baseline:.4f}, {pr_auc / baseline:.0f}x better)")
    print(f"Review: catches {r['recall']:.0%} of fraud, {r['precision']:.0%} of flags are fraud, "
          f"flags {r['flagged_pct']:.1%} of payments")
    print(f"Block:  catches {b['recall']:.0%} of fraud, {b['precision']:.0%} of flags are fraud")
    print(f"Fraud $ caught at review: ${r['fraud_dollars_caught']:,.0f} "
          f"of ${r['fraud_dollars_total']:,.0f}")
    print("Top features:", ", ".join(list(importance)[:3]))
    print(f"\nSaved {metrics_path}")
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()