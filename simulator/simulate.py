"""
simulate.py: creates Stripe test payments to populate the Sentinel dashboard.

Creates two kinds of customers:
  - Normal customers: a few payments at moderate amounts, spread out over time.
  - Suspicious customers: a burst of payments at high amounts in quick succession.
    This drives up txns_last_10m and txns_last_1h, which the model watches for.

Requirements:
  - uvicorn must be running:       cd backend && .venv/Scripts/uvicorn main:app --reload
  - stripe listen must be running: stripe listen --forward-to localhost:8000/webhooks/stripe
                                   --events payment_intent.succeeded

Run from the repo root:
  python simulator/simulate.py
"""

import os
import random
import time
from pathlib import Path

import stripe
from dotenv import load_dotenv

# Load the same .env the backend uses so we share the same Stripe secret key.
load_dotenv(Path(__file__).parent.parent / "backend" / ".env")
stripe.api_key = os.environ["STRIPE_SECRET_KEY"]

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NORMAL_CUSTOMERS = [
    {"name": "Alice Johnson",  "num_payments": 3, "amount_range": (10,  150)},
    {"name": "Bob Martinez",   "num_payments": 4, "amount_range": (20,  200)},
    {"name": "Carol Williams", "num_payments": 2, "amount_range": (50,  180)},
]

SUSPICIOUS_CUSTOMERS = [
    {"name": "Dave Suspicious",  "num_payments": 6, "amount_range": (300, 800)},
    {"name": "Eve HighRoller",   "num_payments": 5, "amount_range": (500, 1000)},
]

# How long to wait between payments for the same customer (seconds).
# Normal customers have a longer gap; suspicious ones fire in rapid bursts.
NORMAL_DELAY    = 2.0
SUSPICIOUS_DELAY = 0.5

# ---------------------------------------------------------------------------
# Stripe helpers
# ---------------------------------------------------------------------------

def create_customer(name: str) -> tuple:
    """
    Create a Stripe Customer and attach a test Visa card to them.
    Returns (customer_id, payment_method_id).

    tok_visa is Stripe's built-in test token — it represents a valid Visa card
    in test mode so we never need real card details.
    """
    customer = stripe.Customer.create(name=name)

    # Create a PaymentMethod from the test token and attach it to the customer.
    pm = stripe.PaymentMethod.create(
        type="card",
        card={"token": "tok_visa"},
    )
    stripe.PaymentMethod.attach(pm.id, customer=customer.id)

    print(f"  Created customer {name} ({customer.id})")
    return customer.id, pm.id


def fire_payment(customer_id: str, pm_id: str, amount: float) -> str:
    """
    Create and immediately confirm a PaymentIntent.
    This is what triggers Stripe to send the webhook to the backend.

    Returns the PaymentIntent ID.
    """
    pi = stripe.PaymentIntent.create(
        amount=int(amount * 100),   # Stripe stores amounts in cents
        currency="usd",
        customer=customer_id,
        payment_method=pm_id,
        confirm=True,
        # required by Stripe API version 2026-11-18 — older tutorials use
        # payment_method_types which this version rejects.
        automatic_payment_methods={"enabled": True, "allow_redirects": "never"},
    )
    return pi.id


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def run_customer(config: dict, delay: float, label: str):
    """
    Create one customer and fire all their payments, with a short delay between each.
    The delay matters for the suspicious case: payments close together
    drive up txns_last_10m and txns_last_1h.
    """
    name = config["name"]
    lo, hi = config["amount_range"]

    print(f"\n[{label}] {name}")
    customer_id, pm_id = create_customer(name)

    for i in range(config["num_payments"]):
        amount = round(random.uniform(lo, hi), 2)
        pi_id = fire_payment(customer_id, pm_id, amount)
        print(f"  Payment {i+1}: ${amount:.2f}  →  {pi_id}")

        # Wait between payments. For suspicious customers, the short delay means
        # the backend will see many payments within the last 10 minutes,
        # which the model treats as a velocity signal.
        if i < config["num_payments"] - 1:
            time.sleep(delay)


def main():
    print("=" * 55)
    print("Sentinel simulator")
    print("Make sure uvicorn and stripe listen are both running.")
    print("=" * 55)

    # Normal customers first.
    for config in NORMAL_CUSTOMERS:
        run_customer(config, delay=NORMAL_DELAY, label="NORMAL")

    # Then suspicious customers — burst payments at high amounts.
    for config in SUSPICIOUS_CUSTOMERS:
        run_customer(config, delay=SUSPICIOUS_DELAY, label="SUSPICIOUS")

    print("\nDone. Check http://localhost:8000/payments for results.")


if __name__ == "__main__":
    main()
