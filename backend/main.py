"""
main.py: Sentinel's FastAPI backend.

Endpoints:
  POST /webhooks/stripe  — receives Stripe events, scores payments, saves results
  GET  /payments         — returns all scored payments, newest first (for the dashboard)

Run locally:
  uvicorn main:app --reload --port 8000

Then in a second terminal:
  stripe listen --forward-to localhost:8000/webhooks/stripe
"""

import json
import os
import sqlite3
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import stripe
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response

# ---------------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------------

load_dotenv()

stripe.api_key = os.environ["STRIPE_SECRET_KEY"]
WEBHOOK_SECRET = os.environ["STRIPE_WEBHOOK_SECRET"]

# The model lives in ml/models/model.joblib, one level up from backend/.
BACKEND_DIR = Path(__file__).parent
ML_DIR = BACKEND_DIR.parent / "ml"
MODEL_PATH = ML_DIR / "models" / "model.joblib"
DB_PATH = BACKEND_DIR / "sentinel.db"

# Add ml/src to the path so we can import features.py directly.
# This is the right approach: one implementation, no copies.
sys.path.insert(0, str(ML_DIR / "src"))
from features import features_for_payment  # noqa: E402

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def get_db() -> sqlite3.Connection:
    """Open a database connection with row_factory so columns are accessible by name."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    # WAL mode: safe concurrent reads while a write is happening.
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db():
    """Create tables if they don't exist. Safe to call on every startup."""
    conn = get_db()
    conn.executescript("""
        -- events: one row per Stripe event ID.
        -- The UNIQUE constraint (PRIMARY KEY) gives us idempotency:
        -- inserting a duplicate event ID raises IntegrityError, so we skip it.
        CREATE TABLE IF NOT EXISTS events (
            event_id   TEXT PRIMARY KEY,
            created_at TEXT NOT NULL
        );

        -- payments: one row per scored payment.
        -- Features stored as individual columns (queryable) not a JSON blob.
        CREATE TABLE IF NOT EXISTS payments (
            payment_intent_id  TEXT PRIMARY KEY,
            customer_id        TEXT,
            amount             REAL NOT NULL,
            stripe_created_at  TEXT NOT NULL,    -- UTC ISO string, as Stripe sent it
            local_hour         INTEGER NOT NULL,  -- local hour used for scoring (US Central)
            score              REAL NOT NULL,
            decision           TEXT NOT NULL,     -- "allow", "review", or "block"
            -- The 8 feature columns (same order as FEATURE_COLUMNS in features.py)
            feat_amount        REAL NOT NULL,
            feat_hour          INTEGER NOT NULL,
            feat_is_night      INTEGER NOT NULL,
            feat_txns_last_10m INTEGER NOT NULL,
            feat_txns_last_1h  INTEGER NOT NULL,
            feat_amt_vs_avg    REAL NOT NULL,
            feat_has_history   INTEGER NOT NULL,
            feat_is_new_card   INTEGER NOT NULL,
            saved_at           TEXT NOT NULL
        );
    """)
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model() -> dict:
    """Load the model bundle saved by ml/src/train.py."""
    bundle = joblib.load(MODEL_PATH)
    print(f"Loaded model: {bundle['model_name']} "
          f"(sklearn {bundle['sklearn_version']}, trained {bundle['trained_at']})")
    print(f"Thresholds — review: {bundle['thresholds']['review']:.4f}, "
          f"block: {bundle['thresholds']['block']:.4f}")
    return bundle


# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup: initialise the DB and load the model into app.state."""
    init_db()
    app.state.model_bundle = load_model()
    yield  # server runs here


app = FastAPI(title="Sentinel", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

# Stripe sends UTC timestamps. The Kaggle dataset was US-only and the model
# learned local-time hours. We assume US Central (UTC-6) for the demo.
# This is a known simplification, documented in the README.
UTC_OFFSET_HOURS = -6


def to_local(utc_dt: datetime) -> datetime:
    """Shift a UTC datetime to US Central local time (fixed -6h offset)."""
    local_hour = (utc_dt.hour + UTC_OFFSET_HOURS) % 24
    return utc_dt.replace(hour=local_hour, tzinfo=None)


def decide(score: float, thresholds: dict) -> str:
    """Map a fraud score to a decision using the trained thresholds."""
    if score >= thresholds["block"]:
        return "block"
    if score >= thresholds["review"]:
        return "review"
    return "allow"


def fetch_customer_history(conn: sqlite3.Connection, customer_id: str) -> tuple:
    """
    Load all past payments for a customer from the DB.
    Returns (past_timestamps, past_amounts) as plain lists.
    """
    rows = conn.execute(
        "SELECT stripe_created_at, amount FROM payments WHERE customer_id = ?",
        (customer_id,),
    ).fetchall()
    return [r["stripe_created_at"] for r in rows], [r["amount"] for r in rows]


def score_payment(bundle: dict, amount: float, local_dt: datetime,
                  past_timestamps: list, past_amounts: list) -> tuple:
    """
    Compute features and run the model.
    Returns (score, decision, feature_dict).
    """
    feats = features_for_payment(amount, local_dt, past_timestamps, past_amounts)
    score = float(bundle["model"].predict_proba(feats)[0, 1])
    decision = decide(score, bundle["thresholds"])
    return score, decision, feats.iloc[0].to_dict()


# ---------------------------------------------------------------------------
# POST /webhooks/stripe
# ---------------------------------------------------------------------------

@app.post("/webhooks/stripe")
async def stripe_webhook(request: Request):
    payload = await request.body()
    sig_header = request.headers.get("stripe-signature", "")

    # 1. Verify the signature — rejects anything not signed by Stripe.
    try:
        event = stripe.Webhook.construct_event(payload, sig_header, WEBHOOK_SECRET)
    except stripe.error.SignatureVerificationError:
        raise HTTPException(status_code=400, detail="Invalid Stripe signature")

    # 2. Only handle payment_intent.succeeded; ignore the v1. prefixed duplicate
    #    and all other event types.
    if event["type"] != "payment_intent.succeeded":
        return Response(status_code=200)

    event_id = event["id"]
    # Parse pi from the raw payload so we get a plain dict (StripeObject doesn't support .get()).
    pi = json.loads(payload)["data"]["object"]

    conn = get_db()
    try:
        # 3. Idempotency: insert the event ID. Duplicate raises IntegrityError → skip.
        try:
            conn.execute(
                "INSERT INTO events (event_id, created_at) VALUES (?, ?)",
                (event_id, datetime.now(timezone.utc).isoformat()),
            )
        except sqlite3.IntegrityError:
            print(f"Duplicate event {event_id} — skipping.")
            return Response(status_code=200)

        # 4. Extract fields from the PaymentIntent.
        payment_intent_id = pi["id"]
        customer_id = pi.get("customer")  # None for guest checkouts
        amount = pi["amount"] / 100.0     # Stripe stores amounts in cents
        utc_dt = datetime.fromtimestamp(pi["created"], tz=timezone.utc)
        stripe_created_at = utc_dt.isoformat()

        # 5. Convert to local time for hour-based features.
        local_dt = to_local(utc_dt)

        # 6. Fetch this customer's past payments for velocity / average features.
        past_timestamps, past_amounts = fetch_customer_history(conn, customer_id)

        # 7. Score.
        bundle = request.app.state.model_bundle
        score, decision, feat = score_payment(
            bundle, amount, local_dt, past_timestamps, past_amounts
        )

        # 8. Save payment and commit — atomic with the event insert above.
        conn.execute(
            """
            INSERT OR IGNORE INTO payments (
                payment_intent_id, customer_id, amount, stripe_created_at, local_hour,
                score, decision,
                feat_amount, feat_hour, feat_is_night,
                feat_txns_last_10m, feat_txns_last_1h,
                feat_amt_vs_avg, feat_has_history, feat_is_new_card,
                saved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payment_intent_id, customer_id, amount, stripe_created_at, local_dt.hour,
                score, decision,
                feat["amount"], feat["hour"], feat["is_night"],
                feat["txns_last_10m"], feat["txns_last_1h"],
                feat["amt_vs_avg"], feat["has_history"], feat["is_new_card"],
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()

        print(f"[{decision.upper()}] {payment_intent_id}  "
              f"amount=${amount:.2f}  score={score:.4f}")

    finally:
        conn.close()

    # 9. Always return 200. If we let an exception propagate, Stripe would retry.
    return Response(status_code=200)


# ---------------------------------------------------------------------------
# GET /payments
# ---------------------------------------------------------------------------

@app.get("/payments")
def get_payments():
    """Return all scored payments, newest first. Used by the React dashboard."""
    conn = get_db()
    rows = conn.execute(
        """
        SELECT payment_intent_id, customer_id, amount, stripe_created_at,
               score, decision, saved_at
        FROM payments
        ORDER BY stripe_created_at DESC
        """
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]
