# CLAUDE.md: Sentinel

## What this project is
**Sentinel** is a real-time fraud-scoring service for Stripe payments. Stripe test-mode payments
arrive through signature-verified webhooks, each one is scored by an ML model, and a decision
(allow / review / block) is saved and shown on a dashboard.

It's a portfolio project for a **Stripe Software Engineering Intern** application, so code
quality matters as much as features: idempotency, tests, clear commits, and a README written
like a design doc. The owner must be able to explain every line in an interview, so **keep code
readable and commented, and explain design choices** instead of just producing code.

## ⚠️ This is a learning project: we build it together
The goal is for me to **understand and own the engineering**, not just end up with working code.
Claude writes most of the code, but I make the key decisions and jump in to write parts myself
from time to time.

**Key decisions are mine**
- Before any meaningful design choice (database schema, endpoint shape, libraries, error
  handling, thresholds), **lay out 2–3 options with tradeoffs and a recommendation, then wait
  for me to choose.** Small, routine choices (naming, formatting, boilerplate) you can just make.
- If I choose something you think is wrong, say so plainly and explain why, then respect my call.

**Writing code: mostly Claude, sometimes me**
- By default, go ahead and write the code once the approach is agreed.
- When I say I want to take a part ("I'll write this one"), switch to guide mode: explain what
  it needs to do, give hints or a skeleton with `# TODO` gaps, and review what I write.
- Occasionally suggest a good piece for me to write myself, e.g. something small and central
  to the project (like the idempotency check) that's worth knowing cold for interviews.
- Don't rewrite or refactor code I wrote without asking first.

**Explain as we go**
- After writing code, briefly explain what it does and why it's built that way, so I can
  explain it in an interview. Keep explanations short unless I ask for more.
- Explain the concept behind important choices (e.g. why idempotency matters, how webhook
  signatures work) and point me to docs (Stripe, FastAPI, scikit-learn) when worth learning.

**Review my work like a senior engineer**
- When I write code, review it honestly: bugs, edge cases, security issues, readability, tests.
- Now and then, ask me a question an interviewer might ask ("What happens if Stripe sends this
  twice?").

## Tech stack
- **ML:** Python, pandas, NumPy, scikit-learn (HistGradientBoosting), joblib, pytest
- **Backend:** Python, FastAPI, SQLite, `stripe` Python library, python-dotenv
- **Frontend:** React
- **Tools:** Stripe CLI, GitHub Actions (later), Render (deploy)
- **Dev machine:** Windows, VS Code, PowerShell. Python virtual environments in `.venv/`.

## The MVP
The smallest end-to-end version that can be demoed:
> **A Stripe test payment comes in → gets a fraud score → shows up on a page.**

**In the MVP:**
1. Stripe test mode → webhook → FastAPI backend
2. Webhook signature verification + idempotency (duplicate events skipped)
3. Trained model scores each payment (features computed from Stripe data + past payments)
4. Decision from thresholds: allow / review / block
5. SQLite storage of payments, features, scores, decisions
6. Simulator script that creates normal + suspicious test payments
7. Basic React table: amount, score, decision, time (color-coded)
8. Deployed on Render with a short README

**Not in the MVP (later):** plain-language merchant rules + "why flagged" explanations, rules
page, charts, full CI test suite, optional Java rules service, demo video, full design-doc README.

## Phases and status

### ✅ Phase 1: Setup (done)
- Repo with `ml/`, `backend/`, `frontend/`
- Stripe sandbox; keys in `backend/.env` (`STRIPE_SECRET_KEY`, `STRIPE_WEBHOOK_SECRET`)
- Stripe CLI installed; `stripe listen` receives events

### ✅ Phase 2: Model (done)
- Dataset: Kaggle "Credit Card Transactions Fraud Detection" (`fraudTrain.csv`, `fraudTest.csv`)
- Exploration notebook: `ml/notebooks/01_explore.ipynb`
- `ml/src/features.py`: 8 leak-safe features (shared by training and live scoring)
- `ml/tests/test_features.py`: 19 tests, all passing
- `ml/src/train.py`: time-based split, logistic regression vs gradient boosting, picks thresholds
- `ml/src/evaluate.py`: final score on unseen test data
- Saved model: `ml/models/model.joblib` (0.4 MB, committed)

### ⏭️ Phase 3: Webhook backend (NEXT, ~2–3 hrs)
- FastAPI `POST /webhooks/stripe` with signature verification using `STRIPE_WEBHOOK_SECRET`
- SQLite tables:
  - `events`: Stripe event ID with a UNIQUE constraint (idempotency)
  - `payments`: payment ID, customer ID, amount, timestamp, features, score, decision
- Handle **only** `payment_intent.succeeded` (see gotchas below)
- On each event: skip if already seen → load this customer's past payments → call
  `features_for_payment()` → score with the model bundle → apply thresholds → save
- Return 200 to Stripe quickly
- `GET /payments` endpoint for the frontend (newest first)
- Local testing: `stripe listen --forward-to localhost:8000/webhooks/stripe`
- **Done when:** a test payment is scored and saved exactly once, even if the event is resent

### Phase 4: Simulator (~1 hr)
- Script using the Stripe API to create normal payments and suspicious ones:
  bursts from one customer, amounts in the **$300–$1,000** range, late-night timing, new customers
- One Stripe Customer per fake customer
- **Done when:** one command fills the database and suspicious payments score higher

### Phase 5: Basic dashboard (~1–2 hrs)
- React table: amount, score, decision, time; green/yellow/red for allow/review/block
- **Done when:** running the simulator makes scored payments appear on the page

### Phase 6: Deploy + README (~1–2 hrs)
- Deploy backend and frontend on Render
- Create a webhook endpoint in the Stripe dashboard (gives a **new** `whsec_` for production)
- README: what it does, architecture, model choice + metrics, idempotency, limitations, how to run
- **Done when:** there's a live link to send a recruiter

### After the MVP
- Plain-language merchant rules (e.g. "review if amount > 500 and is_new_card"), including
  country mismatch as a rule (not in the model)
- "Why flagged" reasons on each decision
- Rules page + charts on the dashboard
- Full test suite + GitHub Actions CI; PR-based workflow
- Optional: rules engine as a small Java service
- Demo GIF/video; update resume bullet with live link

## Model results (on 555,719 unseen test payments)
- Model: gradient boosting (logistic regression baseline: validation PR-AUC 0.29)
- **PR-AUC 0.593** (random guessing = 0.0039, about 154x better)
- **Review** (score ≥ ~0.727): catches 88% of fraud, 11% of flags are fraud, flags 3.0% of payments
- **Block** (score ≥ ~0.997): catches 28% of fraud, 87% of flags are fraud
- **97% of fraud dollars caught** at review ($1,098,433 of $1,133,325)
- Top features: amount, is_night, hour (velocity mattered less than expected)
- Thresholds were chosen on validation data in `train.py`, never re-tuned on the test set

## Features (from `ml/src/features.py`)
`FEATURE_COLUMNS` = `amount`, `hour`, `is_night` (22:00–03:59), `txns_last_10m`, `txns_last_1h`,
`amt_vs_avg` (1.0 when no history), `has_history`, `is_new_card` (first 3 payments)

- `build_features(df)`: whole dataset (training)
- `features_for_payment(amount, timestamp, past_timestamps, past_amounts)`: one live payment
- Both call the same `_compute()` core, so training and live scoring can't drift apart

## Key decisions and gotchas (read before writing code)
- **No data leakage:** features use only payments strictly *before* the one being scored.
  Never change this. `test_features.py` enforces it.
- **One feature implementation:** the backend must import `ml/src/features.py`, not reimplement it.
- **Stripe API version is 2026-11-18.** It **rejects `payment_method_types`**. Use
  `automatic_payment_methods` (e.g. `enabled=true`, `allow_redirects=never`) when creating
  PaymentIntents. Older tutorials use the old parameter, so don't copy them blindly.
  `stripe trigger payment_intent.succeeded` fails for this reason; create test payments from the
  dashboard (card 4242 4242 4242 4242) or the API instead.
- **Duplicate events:** each payment arrives as both `payment_intent.succeeded` (`evt_3...`) and
  `v1.payment_intent.succeeded`. Handle only the regular one; ignore `v1.` events.
- **Events arrive out of order** (`succeeded` can arrive before `created`). Don't depend on order.
- **Time zones:** Stripe timestamps are UTC; the model learned local-time hours. Convert to the
  customer's local time (assume US Central for the demo) before computing features. Document it.
- **Velocity identity:** Stripe test cards may share a fingerprint, so track history by
  **Stripe Customer ID**, not card.
- **Cold start:** sandbox customers have little or no history. `features_for_payment` already
  returns safe defaults (`amt_vs_avg = 1.0`, `has_history = 0`, `is_new_card = 1`).
- **Scores aren't true probabilities** (class weighting pushes them up). Compare to thresholds only.
- **Post-payment scoring:** Sentinel scores after Stripe processes a payment, so decisions mean
  "flag for review / refund." Stripe Radar scores before the charge. State this in the README.
- **Model bundle** (`model.joblib`) contains: `model`, `model_name`, `feature_columns`,
  `thresholds` (`review`, `block`), `sklearn_version`, `trained_at`. The backend must use the
  **same scikit-learn version** as training; pin it in both requirements files.
- **Dataset is synthetic and US-only:** no country field, so country mismatch is a future rule.

## Project structure
```
sentinel/
├── .gitignore            # .env, .venv/, data/, __pycache__/, *.csv, node_modules/, *.db
├── README.md
├── CLAUDE.md
├── ml/
│   ├── data/             # gitignored: fraudTrain.csv, fraudTest.csv
│   ├── notebooks/01_explore.ipynb
│   ├── src/features.py, train.py, evaluate.py
│   ├── models/model.joblib
│   ├── reports/train_metrics.json, test_metrics.json, pr_curve.png
│   ├── tests/test_features.py
│   └── requirements.txt
├── backend/
│   ├── .env              # never commit
│   ├── .env.example      # placeholders, committed
│   └── requirements.txt
└── frontend/
```

## Commands
Run ML commands from `ml/` with the virtual environment active (`.venv\Scripts\Activate.ps1`):
```
pip install -r requirements.txt
pytest tests/ -v
python src/train.py --sample 0.2   # quick run
python src/train.py                # full training
python src/evaluate.py             # final test-set score
```
Stripe CLI (two terminals):
```
stripe listen                                              # print events
stripe listen --forward-to localhost:8000/webhooks/stripe  # Phase 3+
```

## How to work on this repo
- **I make the key decisions; Claude writes most of the code; I write parts when I choose to**
  (see the learning-project section at the top).
- Work **one phase at a time**, in small steps that can each be tested.
- Commit after each phase with a clear message.
- Never commit secrets (`.env`, keys, `whsec_`). Never print keys in logs.
- Write tests alongside new logic (idempotency, signature rejection, scoring path).
- Prefer simple, readable code with comments over clever code.
- When making a design choice, explain the tradeoff so it can go in the README.
