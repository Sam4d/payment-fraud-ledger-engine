# Payment fraud scoring and ledger reconciliation

A Python service scores card payments at checkout and checks the ledger when money moves. On **99,691 simulated payments**, changing the decision policy cut modeled loss from **$2,046.18 to $545.21** using the same fraud probabilities.

[Architecture](#architecture) · [Results](#results) · [Run locally](#run-locally) · [Design FAQ](#design-faq) · [Roadmap](#roadmap)

## The gap

A model might give a $10 purchase and a $1,000 purchase the same fraud probability. A fixed threshold treats them alike, even though the money at risk differs by a factor of 100. A second problem appears after checkout. If a broker delivers a settlement twice, a correct fraud decision can still produce an incorrect balance.

| Use case | What to inspect |
| --- | --- |
| Choose a checkout action | Compare the expected cost of approving fraud with the cost of losing a legitimate sale. |
| Investigate a disputed payment | Follow the transaction ID from authorization to the hold, release, settlement and chargeback. |
| Evaluate a new model | Compare loss, ranking quality, probability accuracy and inference time before promotion. |

## Architecture

![Checkout writes the decision and event together. A separate relay delivers events for ledger posting.](docs/architecture.svg)

1. **Build the history.** The [API](src/api/main.py) requests card and merchant activity from [Redis](src/features/lua/velocity.lua). It counts earlier transactions over one minute, one hour and 24 hours. A payment at the same millisecond is excluded so the current purchase cannot count itself.
2. **Estimate risk.** LightGBM combines 22 inputs. A calibration step maps the raw score to an estimated fraud probability. [TreeSHAP](src/ml/explain.py) identifies features that influenced the prediction. They explain the model’s output without establishing whether fraud occurred.
3. **Commit the decision.** PostgreSQL saves the authorization and an event in the same transaction. This is the **transactional outbox** pattern. If the broker is unavailable, the pending event stays in the database for the [relay](src/streaming/outbox_relay.py) to retry.
4. **Balance the books.** [Consumers](src/streaming/consumers.py) post equal debits and credits. A transaction-level lock coordinates holds and settlements arriving together. The [reconciler](src/streaming/reconciler.py) flags unbalanced entries, missing holds, outstanding holds after settlement and amount mismatches.

## How it works

For a $100 purchase at 7% risk, the [policy](src/ml/expected_loss.py) compares two possible losses.

| Action | Calculation | Expected loss |
| --- | --- | ---: |
| Approve | 7% × ($100 purchase + $25 chargeback fee) | $8.75 |
| Decline | 93% × ($2 margin + $8 churn cost) | $9.30 |

The two costs are equal at **7.41%** risk. The policy asks for verification within 25% of that crossover, roughly 5.56% to 9.26%. That explains the `CHALLENGE` result at 7%. The service recommends verification. A payment provider would perform it.

### What happens to an approved $50 payment?

The ledger posts two $50 hold entries. If the network settles $55, the consumer posts both sides of the $55 settlement and reverses both sides of the original $50 hold. All six entries balance, yet the merchant payable is $5 higher than authorized. The [replay test](tests/test_ledger_chaos.py) deliberately introduces this case. It shows why checking both the accounting totals and the business amounts matters.

## Results

The [training script](src/ml/train.py) uses days 0–39 to fit the model, 40–49 for calibration, 50–59 for validation and 60–74 for the final comparison. The test period contains **234 fraud cases**. Days 75–89 are reserved for changes in the simulated fraud patterns.

![Modeled loss fell from $2,046.18 to $545.21](docs/loss.svg)

| Policy on the same test payments | Fraud captured | Decline rate | Modeled loss |
| --- | ---: | ---: | ---: |
| Fixed 14% threshold selected on validation data | 97.0% | 0.24% | $2,046.18 |
| Amount-aware policy | 98.7% | 0.27% | $545.21 |

The second policy declined slightly more payments and reduced modeled loss by **$1,500.97**. Its challenge rate rounded to 0.00%, so this run provides little evidence about verification friction. These figures depend on synthetic data and the stated cost assumptions.

### LightGBM versus a neural network

| Model | Average precision | Single-row p99 |
| --- | ---: | ---: |
| Calibrated LightGBM | 0.9819 | 0.209 ms |
| Neural network with 64 and 32 hidden units | 0.9719 | 0.433 ms |

Average precision measures how well the model puts fraud cases near the top of a ranked list. The 99th percentile, or **p99**, is the time at or below which 99% of the 1,000 timed predictions completed. LightGBM timing covers the tree prediction only. Feature retrieval, calibration, HTTP and database writes are outside it. Explanation generation measured 1.606 ms separately.

[Recorded benchmark output](docs/benchmark.txt) · [Reproduce training and load tests](docs/runbook.md)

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

### What the integration tests establish

The full Docker run passed **20 tests in 62.71 seconds** with Python 3.14.4.

- [Feature parity](tests/test_feature_parity.py) compares 22 Redis and DuckDB features across 10,000 historical payments with a maximum allowed difference below `1e-6`.
- [Ledger replay](tests/test_ledger_chaos.py) checks 51 transactions, 306 ledger entries, zero additional postings on replay and one deliberately mismatched settlement.
- [Recovery and retries](tests/test_review_fixes.py) cover a missing authorization, a future timestamp, repeated scoring and settlement arriving before the hold.

## Design FAQ

**Why LightGBM over the neural network?**

On these tabular features it ranked fraud better and ran faster in the single-row test. Both models saw the same training period. Only LightGBM received a separate calibration step, so the comparison measures the two configured pipelines. A fair follow-up would tune and calibrate both across several time periods.

**Why calibrate a good classifier?**

The dollar calculation depends on the probability itself. A model can rank payments correctly yet overestimate risk. Calibration reduced the average gap across probability bins from 0.000116 to 0.000094. The Brier score, the mean squared probability error, worsened slightly from 0.000143 to 0.000148. I would check the decision boundary separately before deploying.

**Can a crash cause a duplicate payment event?**

Yes. The broker can accept a batch just before the relay crashes. A retry can publish it again. Each ledger leg has a stable key built from transaction ID, entry type, direction and sequence number. A unique constraint prevents a replay from adding the same leg twice.

**How would you handle a change in fraud patterns?**

The [monitor](src/mlops/drift_monitor.py) checks whether input distributions and losses have shifted. The [promotion gate](src/mlops/promotion_gate.py) requires lower modeled loss, average precision within 0.005 of the current model or better, calibration error below 0.005 and p99 below 5 ms. The running API loads its model at startup, so rollout remains a separate step.

## Roadmap

1. **Label availability.** Rebuild each training snapshot from chargebacks known on that date. The current split uses simulated fraud labels directly, which can overstate what a live team would know.
2. **Verification outcomes.** Measure abandonment and successful challenges across purchase sizes before tuning the band.
3. **Operational testing.** Publish end-to-end latency and error rates under sustained traffic, then repeat with Redis unavailable and a broker restart.

[API source](src/api/main.py) · [Database schema](infra/postgres/init/01_schema.sql) · [Full runbook](docs/runbook.md) · [MIT license](LICENSE)
