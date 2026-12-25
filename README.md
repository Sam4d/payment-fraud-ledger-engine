# Payment fraud scoring and ledger reconciliation

A checkout service decides whether to approve a card payment, ask for extra verification, or decline it. A separate worker checks that the money recorded at settlement matches the original authorization.

![Score → Decide → Reconcile](docs/workflow.svg)

## A $100 decision

At 7% fraud risk, approving costs **$8.75** on average. Declining costs **$9.30**. Those estimates are close enough for the service to ask for verification. Change the probability to see where the decision changes.

## Run locally

Use Python 3.11+ on Linux or macOS. This example uses fixed probabilities and needs no model or Docker services.

```bash
git clone https://github.com/Sam4d/payment-fraud-ledger-engine.git
cd payment-fraud-ledger-engine
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python - <<'PY'
from src.ml.expected_loss import decide_transaction

for risk in (0.01, 0.07, 0.12):
    action, approve, decline = decide_transaction(risk, 10_000)
    print(f"{risk:.0%} {action.value} {approve / 100:.2f} {decline / 100:.2f}")
PY
python -m pytest -q tests/test_payment_integrity.py
```

Expect `APPROVE`, `CHALLENGE` and `DECLINE`, in that order. The numbers show the expected cost in dollars for approval and decline.

## What the tests cover

- **Historical accuracy.** [Redis and DuckDB](tests/test_feature_parity.py) compute the same 22 features over 10,000 replayed payments. Neither uses information from later payments.
- **Safe retries.** The [API](src/api/main.py) saves the decision and a pending event together. A relay publishes that event. [Ledger entries](src/streaming/consumers.py) have stable keys so processing the same event twice cannot double the posting.
- **Recovery.** [Broker failure tests](tests/test_payment_integrity.py) check that a failed delivery stays pending and a failed quarantine message can be retried.

## Results

On **99,691 simulated payments**, the amount-aware policy reduced modeled loss by **$1,500.97** compared with a fixed 14% threshold. The simulation assumes a $25 chargeback fee, 2% margin and $8 customer churn cost. Real costs vary by issuer and merchant.

![Modeled loss fell from $2,046.18 to $545.21](docs/loss.svg)

The share of fraudulent payments caught rose from **97.0% to 98.7%** in the same simulation.

The Docker test run passed **20 tests in 62.71 seconds** with Python 3.14.4. [Run the full stack](docs/runbook.md) for model training, the scoring API, event delivery, reconciliation and load testing.

[Decision policy](src/ml/expected_loss.py) · [Training](src/ml/train.py) · [Drift monitoring](src/mlops/drift_monitor.py) · [Model promotion](src/mlops/promotion_gate.py) · [MIT license](LICENSE)
