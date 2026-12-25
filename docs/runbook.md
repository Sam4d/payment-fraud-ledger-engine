# Run the payment pipeline

Use a dedicated test environment with Python 3.11+, Docker Compose v2 and Bash. The training and load tests generate data and write to the local services. If you already installed the project, start at the Compose command.

## Local Service Endpoints

*(Host ports `5433`, `6380`, and `8020` are mapped so the stack runs cleanly alongside any pre-existing local PostgreSQL, Redis, or web servers.)*

| Service | Local Address | Role |
|---|---|---|
| **FastAPI Scoring Service** | `http://127.0.0.1:8020` (`/docs`, `/health`, `/metrics`) | Real-time scoring & interactive OpenAPI docs |
| **PostgreSQL 16** | `127.0.0.1:5433` (`fraud_engine` / `mlflow`) | Authorizations, Outbox & Double-Entry Ledger |
| **Redis 7.4** | `127.0.0.1:6380` | Real-time ZSET sliding-window velocity store |
| **Redpanda Broker** | `127.0.0.1:19092` | Kafka-compatible streaming broker |
| **Redpanda Console** | `http://127.0.0.1:8080` | Topic, partition, consumer lag & DLQ UI |
| **MLflow Tracking** | `http://127.0.0.1:5000` (or `sqlite:///mlflow.db`) | Experiment tracking & `@champion` registry |

## Step 1. Clone, Install Dependencies & Boot Infrastructure

```bash
git clone https://github.com/Sam4d/payment-fraud-ledger-engine.git
cd payment-fraud-ledger-engine

python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

docker compose -f infra/docker-compose.yml up -d --build

# Verify Postgres schema, Redpanda topics, and Redis connectivity
docker exec fraud_postgres psql -U fraud_user -d fraud_engine -c "\dt"
docker exec fraud_redpanda rpk topic list
docker exec fraud_redis redis-cli ping
```

For an existing PostgreSQL volume, back up the database and review [the migration](../src/common/db_migrate.py) before running `python -m src.common.db_migrate`. It updates the ledger and reconciliation constraints and removes duplicate outbox rows before creating the unique index. Fresh volumes use the updated schema automatically.

## Step 2. Generate 90-Day Dataset, Build ASOF Features & Train Champion

```bash
# 1. Synthesize 600,000 transactions (1:400 fraud + 30d chargeback lag + Day 75 concept drift)
python -m src.simulator.generate_dataset

# 2. Compute 22 point-in-time offline features via DuckDB RANGE window joins
python -m src.features.offline_asof

# 3. Train calibrated LightGBM vs. MLP baseline, compute EML savings & save champion bundle
MLFLOW_HTTP_REQUEST_TIMEOUT=5 python -m src.ml.train
```

## Step 3. Run the Full Automated Test Suite

Use a dedicated test stack. The integration tests write payment events and ledger entries. To check retry handling, chargeback currency and broker failures without Docker or a trained model, run `python -m pytest -q tests/test_payment_integrity.py`.

```bash
python -m pytest -v --tb=short
```

## Step 4. Start the FastAPI Scoring Engine & Score Live Payments

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8020 --workers 4 --loop uvloop --http httptools --no-access-log
```

In a second terminal, activate the same virtual environment from the repository root. Then send a **high-risk cross-border quasi-cash/crypto request** (`MCC 6051`, `$850.00`, CNP):

```bash
curl -s -X POST http://127.0.0.1:8020/v1/score \
  -H "Content-Type: application/json" \
  -d '{
    "txn_id": "550e8400-e29b-41d4-a716-446655440000",
    "card_token": "card_demo_01",
    "merchant_id": "merch_demo_01",
    "mcc": "6051",
    "amount_cents": 85000,
    "currency": "USD",
    "card_present": false,
    "country_code": "NG",
    "event_ts_ms": 1790000000000
  }' | python -m json.tool
```

The response includes the decision, estimated probability, both expected losses in cents and the most influential features. The model and recent activity affect the result.

Send a **low-risk domestic chip-present grocery transaction** (`MCC 5411`, `$42.50`, US):

```bash
curl -s -X POST http://127.0.0.1:8020/v1/score \
  -H "Content-Type: application/json" \
  -d '{
    "txn_id": "550e8400-e29b-41d4-a716-446655440001",
    "card_token": "card_demo_02",
    "merchant_id": "merch_grocery_01",
    "mcc": "5411",
    "amount_cents": 4250,
    "currency": "USD",
    "card_present": true,
    "country_code": "US",
    "event_ts_ms": 1790000005000
  }' | python -m json.tool
```

The API records an authorization. A settlement or chargeback requires a separate event. The [integration tests](../tests/test_review_fixes.py) show both event formats.

## Step 5. Relay Outbox Events, Post Double-Entry Ledger & Reconcile

```bash
# Drain PENDING outbox_events from PostgreSQL into Redpanda
python -m src.streaming.outbox_relay --once

# Consume Redpanda events into idempotent double-entry ledger_entries
python -m src.streaming.consumers

# Verify balanced DEBIT/CREDIT totals and check for settlement discrepancies
python -m src.streaming.reconciler
```

## Step 6. Run 500 req/s Load Test & Drift/Promotion Pipeline

```bash
# Target 500 req/s (50 FastHttpUsers * 10 req/s each for 30s)
locust -f tests/load/locustfile.py --headless --host http://127.0.0.1:8020 -u 50 -r 25 -t 30s --only-summary

# Execute Evidently drift report + automated MLflow Challenger/Champion promotion gate
python -m src.mlops.drift_monitor
python -m src.mlops.promotion_gate
```

## Stop the services

```bash
docker compose -f infra/docker-compose.yml down
```

This keeps the database volume for the next run.
