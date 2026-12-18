"""
features.py: the feature calculations for Sentinel.

Used in two places:
  1. Training (ml/src/train.py): build_features() runs on the whole Kaggle dataset.
  2. Live scoring (backend, Phase 3): features_for_payment() runs on one new Stripe payment.

Both call the same core function (_compute), so training and live scoring can never
calculate a feature differently ("training-serving skew").

Leakage rule: every feature uses ONLY payments that happened strictly BEFORE the
payment being scored. Nothing from the future, and not the payment itself.

Note on location: the Kaggle dataset is US-only (no country column), so there is no
country-mismatch feature in the model. Country mismatch is handled later as a rule.
"""

import numpy as np
import pandas as pd

# The exact columns the model is trained on, in order.
# train.py and the backend should both use this list.
FEATURE_COLUMNS = [
    "amount",          # payment amount in dollars
    "hour",            # hour of day, 0-23 (local time)
    "is_night",        # 1 if hour is 22-23 or 0-3 (the high-fraud hours we found)
    "txns_last_10m",   # this card's payments in the previous 10 minutes
    "txns_last_1h",    # this card's payments in the previous hour
    "amt_vs_avg",      # amount / this card's average past amount (1.0 if no history)
    "has_history",     # 1 if the card has at least one earlier payment
    "is_new_card",     # 1 if this is one of the card's first 3 payments
]

NIGHT_HOURS = {22, 23, 0, 1, 2, 3}
NEW_CARD_LIMIT = 3


# ---------------------------------------------------------------------------
# Core calculation (shared by training and live scoring)
# ---------------------------------------------------------------------------
def _compute(past_times, past_amounts, times, amounts, hours):
    """
    Compute features for one card.

    past_times / past_amounts: that card's history, sorted by time.
    times / amounts / hours:   the payment(s) we want features for.

    Times are int64 nanoseconds so the math is exact.
    """
    past_times = np.asarray(past_times, dtype="int64")
    past_amounts = np.asarray(past_amounts, dtype="float64")
    times = np.asarray(times, dtype="int64")
    amounts = np.asarray(amounts, dtype="float64")
    hours = np.asarray(hours, dtype="int64")

    ten_min = np.int64(10 * 60 * 1_000_000_000)
    one_hour = np.int64(60 * 60 * 1_000_000_000)

    # How many past payments happened strictly before each payment.
    # side="left" means a payment at the exact same time is NOT counted.
    n_before = np.searchsorted(past_times, times, side="left")

    # Velocity: payments in [t - window, t)
    txns_10m = n_before - np.searchsorted(past_times, times - ten_min, side="left")
    txns_1h = n_before - np.searchsorted(past_times, times - one_hour, side="left")

    # Average of earlier amounts, using a running total (prefix sum).
    prefix_sum = np.concatenate([[0.0], np.cumsum(past_amounts)])
    sum_before = prefix_sum[n_before]
    with np.errstate(divide="ignore", invalid="ignore"):
        avg_before = np.where(n_before > 0, sum_before / n_before, np.nan)
        amt_vs_avg = np.where(n_before > 0, amounts / avg_before, 1.0)  # 1.0 = "normal" when no history

    return pd.DataFrame({
        "amount": amounts,
        "hour": hours,
        "is_night": np.isin(hours, list(NIGHT_HOURS)).astype(int),
        "txns_last_10m": txns_10m,
        "txns_last_1h": txns_1h,
        "amt_vs_avg": amt_vs_avg,
        "has_history": (n_before > 0).astype(int),
        "is_new_card": (n_before < NEW_CARD_LIMIT).astype(int),
    })


# ---------------------------------------------------------------------------
# 1) Training: the whole dataset
# ---------------------------------------------------------------------------
def prepare_kaggle(df):
    """Rename the Kaggle columns into Sentinel's standard names."""
    out = pd.DataFrame({
        "card_id": df["cc_num"].astype(str),
        "timestamp": pd.to_datetime(df["trans_date_trans_time"]),
        "amount": df["amt"].astype(float),
    })
    if "is_fraud" in df.columns:
        out["is_fraud"] = df["is_fraud"].astype(int)
    return out


def build_features(df):
    """
    df needs columns: card_id, timestamp, amount (plus is_fraud for training).
    Returns the same rows (same order and index) with the feature columns added.
    """
    df = df.copy()
    pieces = []
    for _, card in df.groupby("card_id", sort=False):
        card = card.sort_values("timestamp", kind="stable")
        t = card["timestamp"].values.astype("datetime64[ns]").astype("int64")
        feats = _compute(
            past_times=t,
            past_amounts=card["amount"].values,
            times=t,
            amounts=card["amount"].values,
            hours=card["timestamp"].dt.hour.values,
        )
        feats.index = card.index
        pieces.append(feats.drop(columns="amount"))
    features = pd.concat(pieces).loc[df.index]
    return pd.concat([df, features], axis=1)


# ---------------------------------------------------------------------------
# 2) Live scoring: one new Stripe payment (used by the backend)
# ---------------------------------------------------------------------------
def features_for_payment(amount, timestamp, past_timestamps, past_amounts):
    """
    amount:          the new payment's amount in dollars
    timestamp:       when it happened, converted to the customer's LOCAL time
                     (Stripe sends UTC: convert first, or late-night hours will be wrong)
    past_timestamps: this customer's earlier payment times (any order)
    past_amounts:    their amounts, same order as past_timestamps

    Returns a one-row DataFrame with columns in FEATURE_COLUMNS order.
    """
    ts = pd.Timestamp(timestamp)
    past = pd.DataFrame({
        "t": pd.to_datetime(pd.Series(list(past_timestamps), dtype="object")),
        "a": pd.Series(list(past_amounts), dtype="float64"),
    }).sort_values("t", kind="stable")

    feats = _compute(
        past_times=past["t"].values.astype("datetime64[ns]").astype("int64"),
        past_amounts=past["a"].values,
        times=[ts.value],
        amounts=[amount],
        hours=[ts.hour],
    )
    return feats[FEATURE_COLUMNS]