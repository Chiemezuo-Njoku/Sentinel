"""
Tests for the Sentinel webhook backend.

Run from backend/ with the venv active:
  pytest tests/ -v

These tests use FastAPI's TestClient, which lets us call endpoints in-process
without needing a real HTTP server or Stripe connection.
"""

import hashlib
import hmac
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

# Point to backend/ so imports resolve correctly.
sys.path.insert(0, str(Path(__file__).parent.parent))

# Set dummy env vars before importing main (main reads them at module load).
os.environ.setdefault("STRIPE_SECRET_KEY", "sk_test_dummy")
os.environ.setdefault("STRIPE_WEBHOOK_SECRET", "whsec_dummy_test_secret_32charslong!!")

import main  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_stripe_signature(payload: bytes, secret: str, timestamp: int = None) -> str:
    """
    Build a valid Stripe-Signature header.
    Stripe uses HMAC-SHA256 over "timestamp.payload".
    """
    if timestamp is None:
        timestamp = int(time.time())
    signed = f"{timestamp}.{payload.decode()}"
    mac = hmac.new(secret.encode(), signed.encode(), hashlib.sha256).hexdigest()
    return f"t={timestamp},v1={mac}"


def payment_intent_event(pi_id: str = "pi_test_001",
                         customer_id: str = "cus_test_001",
                         amount_cents: int = 5000,
                         created: int = None) -> dict:
    """Build a minimal payment_intent.succeeded event payload."""
    return {
        "id": f"evt_{pi_id}",
        "type": "payment_intent.succeeded",
        "data": {
            "object": {
                "id": pi_id,
                "customer": customer_id,
                "amount": amount_cents,
                "created": created or int(time.time()),
            }
        },
    }


def post_event(client: TestClient, event: dict, secret: str) -> any:
    """POST a Stripe event with a valid signature header."""
    payload = json.dumps(event).encode()
    sig = make_stripe_signature(payload, secret)
    return client.post(
        "/webhooks/stripe",
        content=payload,
        headers={"stripe-signature": sig, "content-type": "application/json"},
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client(tmp_path):
    """
    TestClient with an isolated in-memory-style DB (temp file) per test.
    We patch DB_PATH so tests don't share state or touch the real sentinel.db.
    """
    db_file = tmp_path / "test_sentinel.db"
    with patch.object(main, "DB_PATH", db_file):
        main.init_db()
        with TestClient(main.app) as c:
            yield c


WEBHOOK_SECRET = os.environ["STRIPE_WEBHOOK_SECRET"]


# ---------------------------------------------------------------------------
# 1. Signature verification
# ---------------------------------------------------------------------------

def test_invalid_signature_returns_400(client):
    """A request with a bad signature must be rejected with 400."""
    payload = json.dumps(payment_intent_event()).encode()
    resp = client.post(
        "/webhooks/stripe",
        content=payload,
        headers={"stripe-signature": "t=0,v1=invalidsig", "content-type": "application/json"},
    )
    assert resp.status_code == 400


def test_valid_signature_accepted(client):
    """A correctly signed event must return 200."""
    event = payment_intent_event()
    resp = post_event(client, event, WEBHOOK_SECRET)
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# 2. Idempotency
# ---------------------------------------------------------------------------

def test_duplicate_event_is_skipped(client):
    """Sending the same event twice must save exactly one payment row."""
    event = payment_intent_event(pi_id="pi_idem_test")
    post_event(client, event, WEBHOOK_SECRET)
    post_event(client, event, WEBHOOK_SECRET)  # duplicate

    resp = client.get("/payments")
    payments = resp.json()
    ids = [p["payment_intent_id"] for p in payments]
    assert ids.count("pi_idem_test") == 1


# ---------------------------------------------------------------------------
# 3. Event type filtering
# ---------------------------------------------------------------------------

def test_other_event_types_ignored(client):
    """Non-payment events (e.g. charge.succeeded) must be silently ignored."""
    event = {"id": "evt_other", "type": "charge.succeeded", "data": {"object": {}}}
    payload = json.dumps(event).encode()
    sig = make_stripe_signature(payload, WEBHOOK_SECRET)
    resp = client.post(
        "/webhooks/stripe",
        content=payload,
        headers={"stripe-signature": sig, "content-type": "application/json"},
    )
    assert resp.status_code == 200
    # Nothing saved to payments
    assert client.get("/payments").json() == []


def test_v1_prefixed_event_ignored(client):
    """v1.payment_intent.succeeded (Stripe's duplicate) must be ignored."""
    event = {
        "id": "evt_v1_test",
        "type": "v1.payment_intent.succeeded",
        "data": {"object": {}},
    }
    payload = json.dumps(event).encode()
    sig = make_stripe_signature(payload, WEBHOOK_SECRET)
    resp = client.post(
        "/webhooks/stripe",
        content=payload,
        headers={"stripe-signature": sig, "content-type": "application/json"},
    )
    assert resp.status_code == 200
    assert client.get("/payments").json() == []


# ---------------------------------------------------------------------------
# 4. Scoring path
# ---------------------------------------------------------------------------

def test_payment_is_scored_and_saved(client):
    """A valid payment must be saved with a score, decision, and correct amount."""
    event = payment_intent_event(pi_id="pi_score_test", amount_cents=10000)  # $100
    post_event(client, event, WEBHOOK_SECRET)

    payments = client.get("/payments").json()
    assert len(payments) == 1
    p = payments[0]
    assert p["payment_intent_id"] == "pi_score_test"
    assert p["amount"] == pytest.approx(100.0)
    assert p["decision"] in {"allow", "review", "block"}
    assert 0.0 <= p["score"] <= 1.0


def test_get_payments_newest_first(client):
    """GET /payments must return rows sorted newest stripe_created_at first."""
    now = int(time.time())
    post_event(client, payment_intent_event("pi_old", created=now - 3600), WEBHOOK_SECRET)
    post_event(client, payment_intent_event("pi_new", created=now), WEBHOOK_SECRET)

    payments = client.get("/payments").json()
    ids = [p["payment_intent_id"] for p in payments]
    assert ids[0] == "pi_new"
    assert ids[1] == "pi_old"
