"""
Tests for ml/src/features.py

Run from the ml/ folder:   pytest tests/ -v
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

# Let the tests import features.py from ml/src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from features import (  # noqa: E402
    FEATURE_COLUMNS,
    build_features,
    features_for_payment,
    prepare_kaggle,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_payments(rows):
    """rows = list of (card_id, "YYYY-MM-DD HH:MM", amount)."""
    return pd.DataFrame(rows, columns=["card_id", "timestamp", "amount"]).assign(
        timestamp=lambda d: pd.to_datetime(d["timestamp"])
    )


@pytest.fixture
def sample():
    # Card A: three $20 payments, then a $400 payment at 11:10 PM.
    # Card B: one payment, to make sure cards don't mix.
    return make_payments([
        ("A", "2026-12-01 10:00", 20.0),
        ("A", "2026-12-04 22:30", 20.0),
        ("A", "2026-12-04 23:05", 20.0),
        ("A", "2026-12-04 23:10", 400.0),
        ("B", "2026-12-04 23:07", 75.0),
    ])


# ---------------------------------------------------------------------------
# 1. Leakage: the most important tests
# ---------------------------------------------------------------------------
def test_future_payment_does_not_change_earlier_features(sample):
    """Adding a LATER payment must not change any earlier payment's features."""
    before = build_features(sample)

    with_future = pd.concat(
        [sample, make_payments([("A", "2026-12-04 23:15", 999.0)])],
        ignore_index=True,
    )
    after = build_features(with_future)

    pd.testing.assert_frame_equal(
        before[FEATURE_COLUMNS],
        after.loc[before.index, FEATURE_COLUMNS],
    )


def test_payment_does_not_count_itself(sample):
    """A card's very first payment has zero history, even though it's in the data."""
    feats = build_features(sample)
    first = feats.iloc[0]
    assert first["txns_last_1h"] == 0
    assert first["has_history"] == 0


def test_same_time_payments_are_not_counted():
    """Two payments at the exact same moment: neither counts the other (strictly 'before')."""
    df = make_payments([
        ("A", "2026-12-04 12:00", 10.0),
        ("A", "2026-12-04 12:00", 10.0),
    ])
    feats = build_features(df)
    assert (feats["txns_last_1h"] == 0).all()


# ---------------------------------------------------------------------------
# 2. Each feature gives the right number (hand-checked example)
# ---------------------------------------------------------------------------
def test_hand_checked_example(sample):
    """$400 at 11:10 PM; earlier: 11:05 PM, 10:30 PM, and Dec 1, all $20."""
    feats = build_features(sample)
    row = feats.iloc[3]

    assert row["amount"] == 400.0
    assert row["hour"] == 23
    assert row["is_night"] == 1
    assert row["txns_last_10m"] == 1    # only 11:05
    assert row["txns_last_1h"] == 2     # 11:05 and 10:30
    assert row["amt_vs_avg"] == pytest.approx(20.0)  # 400 / average of 20
    assert row["has_history"] == 1
    assert row["is_new_card"] == 0      # 4th payment, not in the first 3


def test_cards_do_not_mix(sample):
    """Card B's payment at 11:07 PM must not count Card A's payments."""
    feats = build_features(sample)
    b = feats[feats["card_id"] == "B"].iloc[0]
    assert b["txns_last_1h"] == 0
    assert b["has_history"] == 0


@pytest.mark.parametrize("hour,expected", [
    (21, 0), (22, 1), (23, 1), (0, 1), (3, 1), (4, 0), (12, 0),
])
def test_is_night(hour, expected):
    feats = features_for_payment(50.0, f"2026-12-04 {hour:02d}:30", [], [])
    assert feats["is_night"].iloc[0] == expected


def test_no_history_defaults():
    """A brand-new card (like in the Stripe sandbox) gets safe defaults, not errors."""
    feats = features_for_payment(50.0, "2026-12-04 14:00", [], []).iloc[0]
    assert feats["amt_vs_avg"] == 1.0
    assert feats["has_history"] == 0
    assert feats["is_new_card"] == 1
    assert feats["txns_last_10m"] == 0
    assert feats["txns_last_1h"] == 0
    assert not feats.isna().any()


def test_new_card_limit():
    """is_new_card is 1 for the first 3 payments and 0 from the 4th."""
    df = make_payments([("A", f"2026-12-0{d} 12:00", 10.0) for d in range(1, 6)])
    feats = build_features(df)
    assert list(feats["is_new_card"]) == [1, 1, 1, 0, 0]


# ---------------------------------------------------------------------------
# 3. Training and live scoring must agree (no training-serving skew)
# ---------------------------------------------------------------------------
def test_live_scoring_matches_training(sample):
    """features_for_payment must give the same numbers as build_features."""
    feats = build_features(sample)
    for i, row in sample.iterrows():
        history = sample[(sample["card_id"] == row["card_id"]) & (sample.index != i)]
        live = features_for_payment(
            row["amount"], row["timestamp"], history["timestamp"], history["amount"]
        )
        np.testing.assert_allclose(
            live.iloc[0].astype(float).values,
            feats.loc[i, FEATURE_COLUMNS].astype(float).values,
        )


def test_history_order_does_not_matter():
    """The backend might load past payments in any order; results must be the same."""
    times = ["2026-12-04 23:05", "2026-12-04 22:30", "2026-12-01 10:00"]
    amounts = [20.0, 20.0, 20.0]
    a = features_for_payment(400.0, "2026-12-04 23:10", times, amounts)
    b = features_for_payment(400.0, "2026-12-04 23:10", times[::-1], amounts[::-1])
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------------------
# 4. Output shape
# ---------------------------------------------------------------------------
def test_build_features_keeps_row_order(sample):
    shuffled = sample.sample(frac=1, random_state=0)
    feats = build_features(shuffled)
    assert list(feats.index) == list(shuffled.index)


def test_live_columns_match_model_columns():
    feats = features_for_payment(50.0, "2026-12-04 14:00", [], [])
    assert list(feats.columns) == FEATURE_COLUMNS


def test_prepare_kaggle_renames_columns():
    raw = pd.DataFrame({
        "cc_num": [1234],
        "trans_date_trans_time": ["2019-01-01 00:00:18"],
        "amt": [4.97],
        "is_fraud": [0],
    })
    out = prepare_kaggle(raw)
    assert list(out.columns) == ["card_id", "timestamp", "amount", "is_fraud"]
    assert out["card_id"].iloc[0] == "1234"