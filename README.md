# Payment fraud scoring and ledger reconciliation

This project simulates card payments from authorization through settlement. A LightGBM model estimates fraud risk, and the decision engine weighs the expected cost of fraud against the cost of declining a legitimate purchase.

Two failure cases drive the design. Training on future information can make a model look better than it is, so historical features use only data available at authorization time. Replaying a payment event can double-count money, so the PostgreSQL ledger records each posting only once.

[Explore the architecture](#02-system-architecture--data-flow) · [Review test results](#10-verified-test-bench--benchmark-results) · [Run locally](#12-complete-runbook-setup-inference-streaming--load-tests)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-111827?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM%20%2B%20C%2B%2B%20TreeSHAP-D92B2B?style=flat-square)](https://lightgbm.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/Serving-FastAPI%20%2B%20uvloop-111827?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Feature Store](https://img.shields.io/badge/Features-Redis%20Lua%20%2B%20DuckDB%20ASOF-111827?style=flat-square&logo=redis&logoColor=white)](https://redis.io/)
[![Streaming](https://img.shields.io/badge/Streaming-Redpanda%20%2B%20Outbox-111827?style=flat-square)](https://redpanda.com/)
[![Ledger](https://img.shields.io/badge/Ledger-PostgreSQL%2016%20ACID-111827?style=flat-square&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![MLOps](https://img.shields.io/badge/MLOps-MLflow%20%2B%20Evidently-111827?style=flat-square)](https://mlflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-6B7280?style=flat-square)](LICENSE)

---

## Contents

- [01. Problem Statement & Design Objectives](#01-problem-statement--design-objectives)
- [02. System Architecture & Data Flow](#02-system-architecture--data-flow)
- [03. Technology Stack & Engineering Rationale](#03-technology-stack--engineering-rationale)
- [04. Point-in-Time Feature Store & Training-Serving Parity](#04-point-in-time-feature-store--training-serving-parity)
- [05. Payment Stream Simulation, 1:400 Imbalance & 30-Day Label Lag](#05-payment-stream-simulation-1400-imbalance--30-day-label-lag)
- [06. Expected Monetary Loss (EML) Decisioning & TreeSHAP Reason Codes](#06-expected-monetary-loss-eml-decisioning--treeshap-reason-codes)
- [07. Low-Latency FastAPI Scoring Engine](#07-low-latency-fastapi-scoring-engine)
- [08. Transactional Outbox, Redpanda Streaming & Double-Entry Ledger](#08-transactional-outbox-redpanda-streaming--double-entry-ledger)
- [09. Drift Detection & Automated MLflow Promotion Gates](#09-drift-detection--automated-mlflow-promotion-gates)
- [10. Verified Test Bench & Benchmark Results](#10-verified-test-bench--benchmark-results)
- [11. Repository Structure](#11-repository-structure)
- [12. Complete Runbook (Setup, Inference, Streaming & Load Tests)](#12-complete-runbook-setup-inference-streaming--load-tests)
- [13. Production Trade-Offs & Future Roadmap](#13-production-trade-offs--future-roadmap)

---

## 01. Problem Statement & Design Objectives

When a cardholder taps a physical card or submits an online checkout, a payment processor faces two coupled engineering problems at the same instant:

1. **The Real-Time Fraud Decision (Milliseconds):** Within a few dozen milliseconds, the authorization service must decide whether to approve the transaction, trigger a 3-D Secure step-up challenge, or decline it. Blocking legitimate customers costs interchange revenue and causes customer churn; approving stolen credentials results in principal loss plus card-network chargeback fees weeks later.
2. **The Financial Ledger Problem (Accounting Integrity):** Approved authorizations place holds on funds that later clear and settle through the card network, or reverse via a dispute up to 30 to 45 days later. Under worker crashes, network timeouts, or broker packet redeliveries, the ledger must prevent duplicate postings, dropped events, and unbalanced accounts.

Static notebook classifiers rarely survive contact with production payment traffic. Real fraud systems degrade when **online sliding-window features diverge from offline SQL training queries**, **uncalibrated tree scores distort dollar-value cost thresholds**, **30-day chargeback delays contaminate recent training negatives**, or **direct dual-writes between PostgreSQL and Kafka fall out of sync**.

`payment-fraud-ledger-engine` implements the transactional scoring and MLOps pipeline across three core pillars:

- **Point-in-Time Feature Parity & Sub-38 ms Latency Target:** Computes atomic sliding-window velocity features (`1m`, `1h`, `24h` card and merchant aggregates) in Redis Sorted Sets via server-side Lua scripts, mirrored offline by DuckDB `RANGE` window joins (`max_abs_diff < 1e-6` across 10,000 chronologically replayed events). Single-threaded calibrated LightGBM inference plus native C++ TreeSHAP runs in `2.558 ms` P99 per row on our local test bench.
- **Delayed Labels, Probability Calibration & Expected-Loss Optimization:** Models a realistic `1:400` (`0.25%`) fraud base rate and a right-skewed 30-day chargeback maturation lag using chronological splits, out-of-time Isotonic Regression (`ECE = 0.000094`), amount-aware Expected Monetary Loss (EML) decisioning, and human-readable reason codes (`RC01` to `RC18`).
- **Crash-Safe Double-Entry Ledger & Automated Drift Governance:** Avoids database-to-broker dual-write race conditions via the PostgreSQL Transactional Outbox pattern (`FOR UPDATE SKIP LOCKED`), enforces idempotent double-entry postings (`DEBIT` and `CREDIT`) via deterministic SHA-256 keys, routes malformed payloads to a Dead-Letter Queue (`payments.dlq`), reconciles authorized versus settled amounts, and runs Evidently PSI and concept-drift monitors wired to 4-stage MLflow `@champion` / `@challenger` promotion gates.

---

## 02. System Architecture & Data Flow

The system separates the **synchronous authorization hot path** from the **asynchronous streaming ledger** and **scheduled MLOps lifecycle**, keeping downstream clearing, reconciliation, and drift jobs off the live payment approval path.

```mermaid
flowchart LR
    classDef hot fill:#111827,stroke:#111827,color:#FFFFFF,stroke-width:1.5px;
    classDef red fill:#D92B2B,stroke:#D92B2B,color:#FFFFFF,stroke-width:1.5px;
    classDef cold fill:#F9FAFB,stroke:#111827,color:#111827,stroke-width:1.2px;
    classDef store fill:#E5E7EB,stroke:#111827,color:#111827,stroke-width:1.2px;

    subgraph HOT["01. SYNCHRONOUS HOT PATH (< 38 ms P99 TARGET)"]
        GW["Payment Gateway / Locust"]:::cold -->|"POST /v1/score"| API["FastAPI + uvloop"]:::hot
        API <-->|"1x Pipelined EVALSHA<br/>Card + Merchant ZSETs"| REDIS[("Redis 7.4<br/>Velocity Store")]:::store
        API -->|"NumPy float64[22]"| ML["Calibrated LightGBM<br/>+ C++ TreeSHAP + EML"]:::red
    end

    subgraph COLD["02. ASYNCHRONOUS LEDGER & RECONCILIATION PATH"]
        ML -->|"Single ACID Txn:<br/>authorizations + outbox"| PG[("PostgreSQL 16<br/>Ledger & Outbox")]:::store
        PG -->|"FOR UPDATE SKIP LOCKED"| RELAY["Outbox Relay Worker"]:::cold
        RELAY -->|"Idempotent Producer<br/>acks=all"| RP{{"Redpanda (Kafka)<br/>6-Partition Topics"}}:::cold
        RP -->|"Manual Offset Commit"| CONS["Idempotent Ledger<br/>Consumers"]:::cold
        RP -.->|"Schema / JSON Errors"| DLQ[("payments.dlq")]:::store
        CONS -->|"ON CONFLICT (sha256)<br/>DO NOTHING"| PG
        PG <-->|"Check DEBIT == CREDIT<br/>& Auth vs. Settled"| RECON["Reconciliation Worker"]:::cold
    end

    subgraph MLOPS["03. DRIFT & GOVERNANCE LIFECYCLE"]
        PG -->|"30-Day Matured<br/>Chargeback Labels"| DRIFT["Evidently PSI &<br/>Concept Drift Monitor"]:::cold
        DRIFT -->|"PSI > 0.20 or<br/>EML Loss +15%"| GATE["Recency Retrain +<br/>4-Stage Promotion Gate"]:::red
        GATE -->|"Promote @champion"| MLF[("MLflow Registry")]:::store
        MLF -.->|"Artifact Reload"| API
    end
```

### End-to-End Transaction Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Client as Payment Gateway
    participant API as FastAPI (/v1/score)
    participant Redis as Redis 7 (Lua ZSET)
    participant PG as PostgreSQL 16
    participant Relay as Outbox Relay
    participant RP as Redpanda Broker
    participant Cons as Ledger Consumer

    Client->>API: POST /v1/score (AuthRequest JSON)
    API->>Redis: Pipelined EVALSHA (card_token + merchant_id)
    Note over Redis: Evict >24h, aggregate [ts-W, ts-1],<br/>ZADD current txn, EXPIRE 25h
    Redis-->>API: 1m / 1h / 24h counts, sums & unique counterparties
    Note over API: Build 22-feature NumPy vector<br/>LightGBM -> Isotonic -> EML -> C++ TreeSHAP
    API->>PG: BEGIN; INSERT authorizations; INSERT outbox_events; COMMIT
    API-->>Client: 200 OK (APPROVE / CHALLENGE / DECLINE + Reason Codes)

    loop Poll every 200 ms
        Relay->>PG: SELECT PENDING outbox_events FOR UPDATE SKIP LOCKED
        Relay->>RP: Produce to payments.authorized (enable.idempotence=true)
        Relay->>PG: UPDATE outbox_events SET status = 'PUBLISHED'
    end

    RP->>Cons: Deliver AuthorizedEvent / SettlementEvent / ChargebackEvent
    Cons->>PG: INSERT balanced DEBIT + CREDIT (ON CONFLICT idempotency_key DO NOTHING)
    Cons->>RP: Synchronous offset commit AFTER Postgres commit
```

<details>
<summary><strong>Terminal-Friendly ASCII Data-Flow Blueprint</strong></summary>

```text
+--------------------+      POST /v1/score      +-----------------------------------+
|  Payment Gateway   | -----------------------> |  FastAPI + uvloop (4 Workers)     |
+--------------------+                          +-----------------+-----------------+
                                                                  |
                         1x Pipelined Lua EVALSHA                 |  NumPy float64[22]
                +-------------------------------------------------+-----------------+
                v                                                                   v
+-------------------------------+                                 +---------------------------------+
|  Redis 7 Sorted Sets (ZSET)   |                                 |  LightGBM (num_threads=1)       |
|  - Window: [now - W, now - 1] |                                 |  + Isotonic Calibrator          |
|  - 1m / 1h / 24h aggregates   |                                 |  + Expected Monetary Loss (EML) |
+-------------------------------+                                 |  + Native C++ TreeSHAP          |
                                                                  +-----------------+---------------+
                                                                                    |
                                                  Single PostgreSQL ACID Transaction |
                                                                                    v
+-------------------------------+   SKIP LOCKED   +-------------------------------------------------+
|  Redpanda (Kafka API)         | <-------------- |  PostgreSQL 16                                  |
|  - payments.authorized        |                 |  - authorizations     (scoring audit log)       |
|  - payments.settled           |                 |  - outbox_events      (transactional relay)     |
|  - payments.chargebacks       | --------------> |  - ledger_entries     (SHA-256 double-entry)    |
|  - payments.dlq               |  Manual Commit  |  - chargeback_events  (delayed fraud labels)    |
+-------------------------------+                 |  - reconciliation_discrepancies                 |
                                                  +------------------------+------------------------+
                                                                           |
                                                   Matured 30d Labels +    |
                                                   Feature Distributions   v
                                                  +-------------------------------------------------+
                                                  |  Evidently Drift Monitor -> MLflow Gate         |
                                                  |  - Overall & Fraud-Segment PSI + EML Loss       |
                                                  |  - 4-Gate Check -> Promote @challenger          |
                                                  +-------------------------------------------------+
```

</details>

---

## 03. Technology Stack & Engineering Rationale

Each component addresses a concrete latency, consistency, or operational requirement (actual timings and throughput vary by host CPU, network topology, and disk fsync performance).

| Layer | Technology | Role in System | Engineering Rationale |
|---|---|---|---|
| **Inference API** | **FastAPI + Uvicorn (`uvloop`, `httptools`, `orjson`)** | Serves `/v1/score`, `/health`, and `/metrics` | FastAPI serializes the scoring response through its response model. The service uses `orjson` for stored reason codes. |
| **Online Features** | **Redis 7.4 Sorted Sets + Lua (`EVALSHA`)** | Computes real-time `1m`, `1h`, and `24h` card and merchant velocity | Running eviction, window reads, aggregation, and insertion inside one server-side Lua script keeps per-key updates atomic in a single round-trip. |
| **Offline Features** | **DuckDB (`RANGE` Window SQL)** | Materializes historical point-in-time training matrices from Parquet | Vectorized C++ analytical engine computes 14 rolling temporal windows across 600,000 rows in `5.09s` locally without distributed cluster setup. |
| **Primary Model** | **LightGBM 4.x** | Tabular fraud log-odds estimator | Outperforms the 3-layer MLP baseline on PR-AUC (`0.9819` vs `0.9719`) while running `4.8x` faster at single-row P99 (`0.231 ms` vs `1.115 ms`). |
| **Calibration** | **Scikit-Learn `IsotonicRegression`** | Maps raw tree scores to empirical fraud probabilities | Non-parametric monotonic fit calibrates skewed `1:400` base-rate scores (`ECE = 0.000094`), supporting direct dollar-value EML comparisons. |
| **Explainability** | **LightGBM C++ `TreeSHAP` (`pred_contrib=True`)** | Computes exact per-feature SHAP values on each request | Native C++ tree traversal runs in `2.558 ms` P99 per row locally, avoiding Python wrapper overhead on live traffic. |
| **OLTP & Ledger** | **PostgreSQL 16 (`asyncpg` + `psycopg3`)** | Persists authorizations, outbox queue, and double-entry ledger | Provides ACID transactions, `FOR UPDATE SKIP LOCKED` concurrent polling, and unique constraints on 64-character SHA-256 idempotency keys. |
| **Event Broker** | **Redpanda v24.2 (Kafka API)** | Streams `authorized`, `settled`, `chargebacks`, and `dlq` topics | C++ Kafka-compatible broker runs without JVM or ZooKeeper overhead while supporting idempotent producers and manual-commit consumer groups. |
| **Model Registry** | **MLflow (`@champion` / `@challenger`)** | Tracks runs, model artifacts, and alias promotions | Separates candidate retraining from live serving via versioned model aliases and local SQLite fallback. |
| **Drift Monitoring** | **Evidently + Custom Segment PSI** | Audits feature shift, score shift, and matured EML degradation | Generates interactive HTML drift reports alongside machine-readable JSON triggers for automated retraining. |
| **Load & Metrics** | **Prometheus Client + Locust (`FastHttpUser`)** | Exports latency histograms and drives 500 req/s load tests | `gevent`-backed `FastHttpUser` sustains high request rates from a single host without client-side thread contention. |

---

## 04. Point-in-Time Feature Store & Training-Serving Parity

### Why Training-Serving Skew Breaks Velocity Models

Rolling velocity signals (such as *"how many transactions hit this card in the past 60 seconds?"*) carry strong predictive power for payment fraud, yet two subtle mismatches routinely degrade them in production:

1. **Window Boundary Self-Leakage:** Offline SQL queries accidentally include the current transaction (or a sibling event sharing the same millisecond timestamp) in the rolling aggregate, whereas the online API counts only prior arrivals.
2. **Dual-Codebase Drift:** Offline pipelines written in Pandas or Spark diverge in null handling, float division, or window eviction from online microservices rewritten in Python or Go.

### Shared Mathematical Window Contract

**Historical replay.** The parity tests use `enforce_wall_clock=False` in an isolated Redis namespace so Redis and DuckDB use the same event timestamps. Live scoring replaces timestamps more than 24 hours old or more than 5 seconds ahead with the server time.

Both the online Redis Lua script (`src/features/lua/velocity.lua`) and the offline DuckDB query (`src/features/offline_asof.py`) evaluate the same closed millisecond interval strictly prior to event timestamp $t$:

$$[t - W,\; t - 1]$$

for $W \in \{60\,000,\; 3\,600\,000,\; 86\,400\,000\}$ milliseconds (`1m`, `1h`, `24h`), and both feed raw counts into the same vector builder (`build_feature_vector` in `src/features/schema.py`).

```mermaid
flowchart TB
    classDef box fill:#F9FAFB,stroke:#111827,color:#111827,stroke-width:1.2px;
    classDef check fill:#D92B2B,stroke:#D92B2B,color:#FFFFFF,stroke-width:1.5px;

    RAW["Chronological Payment Events<br/>(txn_id, card_token, merchant_id, amount_cents, event_ts_ms)"]:::box
    RAW -->|"Sequential Live Replay"| ON["Online Path: Redis Sorted Sets<br/>velocity.lua: ZRANGEBYSCORE [ts - W, ts - 1]"]:::box
    RAW -->|"Batch Analytical SQL"| OFF["Offline Path: DuckDB Window Query<br/>RANGE BETWEEN W PRECEDING AND 1 PRECEDING"]:::box
    ON --> VEC["Shared Vector Builder (src/features/schema.py)"]:::box
    OFF --> VEC
    VEC --> PARITY["Parity Test Suite (tests/test_feature_parity.py)<br/>Assert max(abs(Online - Offline)) < 1e-6"]:::check
```

### Inside the Atomic Redis Lua Script (`src/features/lua/velocity.lua`)

Each entity key (`vel:card:{card_token}` and `vel:merch:{merchant_id}`) maps to a Redis Sorted Set (`ZSET`) where:
- **`score`** = `event_ts_ms` (epoch milliseconds)
- **`member`** = `"{txn_id}:{amount_cents}:{partner_id}"` (prefixing with `txn_id` prevents two swipes arriving in the same millisecond from overwriting each other in the set)

On each `/v1/score` request, FastAPI pipelines both card and merchant `EVALSHA` calls in **one network round-trip**:
1. **Evict Expired History:** `ZREMRANGEBYSCORE key -inf (now_ms - 86400001)` drops members older than 24 hours.
2. **Fetch Strictly Prior Events:** `ZRANGEBYSCORE key (now_ms - 86400000) (now_ms - 1) WITHSCORES` reads events in the prior 24 hours excluding `now_ms`.
3. **Single-Pass Aggregation:** Iterates once in Lua memory to compute `1m`, `1h`, and `24h` counts and spend sums, plus a Lua table tracking distinct `24h` counterparties (`uniq_24h`).
4. **Append Current Event & TTL:** `ZADD` records the current transaction and `EXPIRE key 90000` sets a 25-hour self-cleaning expiration so inactive keys age out automatically.

**Timeout Fallback:** `AsyncRedisVelocityStore` configures a `10 ms` per-command socket timeout (`1.0s` initial connect timeout). If Redis times out under fault conditions, `/v1/score` increments `redis_fallback_total`, sets `"degraded_features": true`, and scores with zero-velocity defaults so transient cache hiccups do not block live checkout traffic.

### Complete 22-Feature Schema

| # | Feature Name | Category | Definition / Window | Primary Fraud Signal |
|---:|---|---|---|---|
| 1 | `amount_cents` | Transaction Context | Raw payment amount in integer cents | Dollar exposure for tree splits & EML scaling |
| 2 | `log_amount` | Transaction Context | $\ln(1 + \text{amount\_cents})$ | Compresses heavy right-tail ticket sizes |
| 3 | `card_present` | Transaction Context | `1.0` physical chip/tap, `0.0` online CNP | Online card-not-present attacks carry higher base risk |
| 4 | `mcc_code` | Transaction Context | Integer-mapped Merchant Category Code | Separates everyday grocery (`5411`) from crypto/quasi-cash (`6051`) |
| 5 | `country_code_id` | Transaction Context | Integer-mapped ISO country code | Captures cross-border geographic risk |
| 6 | `hour_of_day` | Transaction Context | `(event_ts_ms // 3_600_000) % 24` | Flags off-hours automated bot activity (`02:00-05:00` UTC) |
| 7 | `card_cnt_1m` | Card Velocity | Prior card txns in `[t - 60s, t - 1ms]` | High-frequency card-testing bursts |
| 8 | `card_sum_1m` | Card Velocity | Prior card spend in `[t - 60s, t - 1ms]` | Rapid 60-second balance draining |
| 9 | `card_cnt_1h` | Card Velocity | Prior card txns in `[t - 1h, t - 1ms]` | Sustained multi-attempt card abuse |
| 10 | `card_sum_1h` | Card Velocity | Prior card spend in `[t - 1h, t - 1ms]` | Elevated hourly spend velocity |
| 11 | `card_cnt_24h` | Card Velocity | Prior card txns in `[t - 24h, t - 1ms]` | Daily card activity baseline |
| 12 | `card_sum_24h` | Card Velocity | Prior card spend in `[t - 24h, t - 1ms]` | Cumulative 24-hour card spend |
| 13 | `card_uniq_merch_24h` | Card Velocity | Distinct merchants on card in `24h` | Stolen card tested across multiple merchants |
| 14 | `merch_cnt_1m` | Merchant Velocity | Prior merchant txns in `[t - 60s, t - 1ms]` | Botnet probing stolen card lists on one storefront |
| 15 | `merch_sum_1m` | Merchant Velocity | Prior merchant spend in `[t - 60s, t - 1ms]` | Sudden 1-minute merchant volume spike |
| 16 | `merch_cnt_1h` | Merchant Velocity | Prior merchant txns in `[t - 1h, t - 1ms]` | Sustained 1-hour attack on merchant checkout |
| 17 | `merch_sum_1h` | Merchant Velocity | Prior merchant spend in `[t - 1h, t - 1ms]` | Hourly merchant dollar surge |
| 18 | `merch_cnt_24h` | Merchant Velocity | Prior merchant txns in `[t - 24h, t - 1ms]` | Merchant daily transaction volume baseline |
| 19 | `merch_sum_24h` | Merchant Velocity | Prior merchant spend in `[t - 24h, t - 1ms]` | Merchant daily dollar baseline |
| 20 | `merch_uniq_card_24h` | Merchant Velocity | Distinct cards at merchant in `24h` | Compromised merchant ring cycling distinct cards |
| 21 | `amt_to_card_avg_24h` | Behavioral Ratio | `amount_cents / (card_avg_24h + 100)` | Account Takeover ticket spike vs. card's 24h average |
| 22 | `card_vel_ratio_1m_1h` | Behavioral Ratio | `card_cnt_1m / (card_cnt_1h + 1)` | Sudden burst acceleration relative to hourly pace |

---

## 05. Payment Stream Simulation, 1:400 Imbalance & 30-Day Label Lag

Public anonymized datasets strip out raw card/merchant identifiers, millisecond burst dynamics, and delayed dispute timestamps. To benchmark both ML accuracy and distributed systems invariants, `src/simulator/generate_dataset.py` generates a deterministic **90-day, 600,000-transaction stream** across **25,000 cards** and **2,500 merchants** (`seed=42`, generated in `~3.0s`).

### Traffic Distribution & Three Fraud Archetypes (`0.2500%` Fraud / `1:400` Ratio)

- **Legitimate Traffic (`598,500` txns):** Card and merchant frequencies follow Zipfian power laws ($\alpha_{\text{card}}=0.72$, $\alpha_{\text{merch}}=0.85$) to produce realistic hot-merchant key contention. Timestamps follow a 24-hour diurnal cycle, and each card samples around its own log-normal spend baseline (`~$15 to $180` typical ticket).
- **Fraudulent Traffic (`1,500` txns across 3 behavioral patterns):**

| Archetype | Share | Count | Behavioral Pattern |
|---|---:|---:|---|
| **Card-Testing Bursts** | `45%` | `675` | `4 to 8` rapid CNP attempts spaced `4 to 25` seconds apart; small probe tickets (`$1-$15` in Days `0-74`, shifting to `$25-$95` during concept drift in Days `75-89`). |
| **Account Takeover (ATO)** | `35%` | `525` | High-ticket CNP purchase `5x to 16x` above the cardholder's normal spend (`$150-$4,500`) with elevated cross-border and high-risk MCC exposure. |
| **Compromised Merchant Ring** | `20%` | `300` | Normally quiet merchant experiences a burst of `8 to 17` distinct stolen cards within a `6-hour` window (`$80-$950` tickets). |

### 30-Day Chargeback Maturation Lag & Chronological Partitioning

In live card acquiring, fraud labels rarely arrive at transaction time. Cardholders review statements, contact their issuing bank, and file chargebacks weeks later. Every simulated fraud event receives a `chargeback_ts_ms` offset sampled from a right-skewed $\text{Gamma}(k=3.8, \theta=4.1)$ distribution (**median `14.8` days, P90 `26.7` days, P95 `31.6` days**).

Training naively on unmatured recent days treats pending frauds as clean negatives. We enforce chronological splits with an explicit out-of-time calibration partition and reserve Days `75-89` for post-deployment drift testing:

- **Train (`Days 0-39`):** `266,336` rows (tree fitting)
- **Calibration (`Days 40-49`):** `66,855` rows (out-of-time `IsotonicRegression` fitting)
- **Validation (`Days 50-59`):** `66,890` rows (LightGBM early stopping & static F1 threshold search)
- **Holdout Test (`Days 60-74`):** `99,691` rows (untouched pre-drift benchmark)
- **Drifted Production (`Days 75-89`):** `100,228` rows (Evidently PSI & MLflow promotion gate evaluation)

### Handling `1:400` Imbalance Without SMOTE

Synthetic oversampling (SMOTE) or heavy class reweighting (`scale_pos_weight = 400`) distorts predicted probabilities away from the true `0.25%` base rate, breaking downstream Expected Monetary Loss arithmetic. Instead, LightGBM optimizes `average_precision` (PR-AUC) directly on the natural class distribution and passes raw predictions through **out-of-time Isotonic Calibration**, achieving a post-calibration **Expected Calibration Error (ECE) of `0.000094`** and **Brier Score of `0.000148`**.

![Chargeback Lag and Concept Drift](docs/assets/chargeback_lag_drift.png)
![Isotonic Calibration Reliability Curve](docs/assets/calibration_reliability.png)

---

## 06. Expected Monetary Loss (EML) Decisioning & TreeSHAP Reason Codes

### Why Fixed Probability Thresholds Sub-Optimize Dollar Loss

A static F1-optimal cutoff (`thr = 0.14` on our validation split) ignores transaction size:
- On a **`$2,500` electronics order** with calibrated fraud probability $p = 0.12$, a static `0.14` threshold **approves** the payment despite $0.12 \times (\$2,500 + \$25) = \$303.00$ in expected chargeback loss.
- On a **`$6` cafe purchase** with $p = 0.16$, a static `0.14` threshold **declines** the customer, risking `$8.12` in false-decline churn and lost margin to avoid `$4.96` in expected fraud.

### Amount-Aware Expected-Loss Policy (`src/ml/expected_loss.py`)

Using calibrated probability $p = \hat{P}(\text{fraud} \mid x)$, transaction amount $A$, and configurable unit economics (`src/common/config.py`, modeled here with illustrative card-acquiring assumptions: `$25.00` fixed chargeback fee $C_{\text{cb}}$, `2.0%` interchange/margin rate $\alpha$, `$8.00` false-decline customer churn cost $C_{\text{churn}}$, and `$1.50` 3DS challenge friction $C_{\text{3ds}}$):

$$\mathbb{E}[\text{Loss}_{\text{approve}}] = p \cdot (A + C_{\text{cb}})$$

$$\mathbb{E}[\text{Loss}_{\text{decline}}] = (1 - p) \cdot (\alpha A + C_{\text{churn}})$$

Equating expected approval loss and expected decline loss yields the **amount-dependent indifference probability** $p^*(A)$:

$$p^*(A) = \frac{\alpha A + C_{\text{churn}}}{A(1 + \alpha) + C_{\text{cb}} + C_{\text{churn}}}$$

A $\pm 25\%$ band around $p^*(A)$ routes borderline transactions to **3-D Secure (`CHALLENGE`)**:
- **`APPROVE`** when $p < 0.75 \cdot p^*(A)$
- **`CHALLENGE`** when $0.75 \cdot p^*(A) \le p < 1.25 \cdot p^*(A)$
- **`DECLINE`** when $p \ge 1.25 \cdot p^*(A)$

| Transaction Amount ($A$) | Indifference $p^*(A)$ | `APPROVE` Region | `CHALLENGE` Band (3DS) | `DECLINE` Region |
|---:|---:|---:|---:|---:|
| **$10.00** | `18.98%` | `< 14.24%` | `14.24% to 23.73%` | `>= 23.73%` |
| **$100.00** | `7.41%` | `< 5.56%` | `5.56% to 9.26%` | `>= 9.26%` |
| **$1,000.00** | `2.66%` | `< 1.99%` | `1.99% to 3.32%` | `>= 3.32%` |
| **$4,000.00** | `2.14%` | `< 1.60%` | `1.60% to 2.67%` | `>= 2.67%` |

Under these modeled cost assumptions on the 15-day holdout split (`99,691` transactions), dynamic EML reduces realized loss from **`$2,046.18` to `$545.21`** (**`$1,500.97` net savings, a `73.4%` reduction**) while raising fraud capture from **`97.0%` to `98.7%`**.

![Expected Monetary Loss Comparison](docs/assets/eml_cost_comparison.png)

### Native C++ TreeSHAP Reason Codes (`src/ml/explain.py`)

Risk analysts and adverse-action reviews require transparent explanations rather than a bare score. Every `/v1/score` call runs exact path-dependent **TreeSHAP** inside LightGBM's C++ engine (`pred_contrib=True`, `2.558 ms` single-row P99 locally), sorts positive log-odds contributions, deduplicates correlated amount features (`amount_cents` and `log_amount`), and returns the top 3 standardized reason codes.

<details>
<summary><strong>Expand Full Reason Code Catalog (RC01 to RC18)</strong></summary>

| Reason Code | Source Feature | Explanation |
|---|---|---|
| `RC01_CARD_VEL_1M` | `card_cnt_1m` | High card transaction frequency in last 1 minute |
| `RC02_CARD_SPEND_1M` | `card_sum_1m` | Elevated card spend velocity in last 1 minute |
| `RC03_CARD_VEL_1H` | `card_cnt_1h` | High card transaction count in last 1 hour |
| `RC04_CARD_SPEND_1H` | `card_sum_1h` | Elevated card spend in last 1 hour |
| `RC05_CARD_VEL_24H` | `card_cnt_24h` | Unusual 24-hour card activity volume |
| `RC06_CARD_SPEND_24H` | `card_sum_24h` | High cumulative 24-hour card spend |
| `RC07_CARD_MERCH_SPREAD` | `card_uniq_merch_24h` | Card used across many distinct merchants in 24h |
| `RC08_MERCH_VEL_1M` | `merch_cnt_1m` | Merchant experiencing 1-minute velocity spike |
| `RC09_MERCH_VEL_1H` | `merch_cnt_1h` | Merchant experiencing 1-hour velocity spike |
| `RC10_MERCH_VEL_24H` | `merch_cnt_24h` | Abnormal 24-hour merchant transaction volume |
| `RC11_MERCH_CARD_RING` | `merch_uniq_card_24h` | Spike in distinct cards hitting merchant in 24h |
| `RC12_TICKET_SPIKE` | `amt_to_card_avg_24h` | Transaction amount far exceeds card's 24h average |
| `RC13_BURST_ACCELERATION` | `card_vel_ratio_1m_1h` | Sudden burst acceleration (1m vs 1h ratio) |
| `RC14_HIGH_AMOUNT` | `amount_cents` / `log_amount` | Elevated transaction dollar amount |
| `RC15_CARD_NOT_PRESENT` | `card_present` | Card-not-present (CNP) transaction risk |
| `RC16_HIGH_RISK_MCC` | `mcc_code` | High-risk merchant category code |
| `RC17_CROSS_BORDER` | `country_code_id` | Elevated cross-border / geo risk |
| `RC18_OFF_HOURS` | `hour_of_day` | Unusual transaction hour of day |

</details>

---

## 07. Low-Latency FastAPI Scoring Engine

`src/api/main.py` and `src/api/model_loader.py` target **38 ms end-to-end P99** at **500 req/s**. Measure both figures with Locust on the deployment host. The single-row model benchmark excludes Redis, PostgreSQL and HTTP overhead.

1. **Zero Pandas on the Hot Path:** Building a single-row `pd.DataFrame` per request adds avoidable Python metadata overhead; `build_feature_vector()` populates a pre-typed 22-element `np.float64` vector directly.
2. **Single-Threaded Booster Under Multi-Worker Uvicorn:** Pinning `num_threads = 1` on each LightGBM instance avoids OpenMP thread-pool contention across the 4 Uvicorn worker processes under concurrent load.
3. **Single-Round-Trip Redis Pipeline:** Both card and merchant `EVALSHA` commands execute in one pipelined async socket round-trip (`max_connections=128`).
4. **Binary-Protocol `asyncpg` Pool:** Connection pooling (`min_size=4, max_size=24`) writes `authorizations` and `outbox_events` in a single ACID commit without ORM translation overhead.
5. **Prometheus Instrumentation (`/metrics`):** Exposes `scoring_latency_seconds` (histogram buckets at `5, 10, 15, 20, 30, 38, 50, 100, 250 ms`), `decisions_total{action}`, and `redis_fallback_total`.

**Payment retries.** Reuse the same `txn_id` when retrying a request. A stored authorization returns its original decision. Changing the card token, merchant ID, MCC, amount or currency under that ID returns HTTP `409 Conflict`. Use a fresh UUID to score another payment.

![Hot-Path Latency Budget Waterfall](docs/assets/latency_budget_breakdown.png)

---

## 08. Transactional Outbox, Redpanda Streaming & Double-Entry Ledger

### Avoiding Dual-Write Inconsistency via Transactional Outbox

Publishing directly to Kafka/Redpanda inside an HTTP handler after committing to PostgreSQL introduces a dual-write race condition: if the worker crashes between the database commit and broker acknowledgment, the authorization exists in Postgres while downstream settlement and ledger consumers miss the event.

In `src/api/main.py` and `src/streaming/outbox_relay.py`:
1. `/v1/score` writes both `authorizations` and a `PENDING` row in `outbox_events` inside **one PostgreSQL ACID transaction**.
2. `outbox_relay.py` claims batches of pending rows using `SELECT ... FOR UPDATE SKIP LOCKED` (backed by a partial index `WHERE status = 'PENDING'`), allowing multiple relay instances to poll concurrently without row lock contention.
3. The relay marks a batch `PUBLISHED` only after every delivery callback reports success. If a delivery fails or times out, the batch stays `PENDING`. Restart the relay to retry it. Some messages may arrive twice.

### Idempotent Double-Entry Accounting (`src/streaming/consumers.py`)

Each financial event posts **two balanced legs** (`DEBIT` and `CREDIT` of identical `amount_cents`) into `ledger_entries`:

| Source Topic | Entry Type | `DEBIT` Account | `CREDIT` Account | Accounting Meaning |
|---|---|---|---|---|
| `payments.authorized` (`APPROVE`) | `AUTH_HOLD` | `card_hold:{card_token}` | `merch_pending:{merchant_id}` | Places authorization hold on cardholder funds |
| `payments.settled` | `SETTLEMENT` | `network_clearing` | `merch_payable:{merchant_id}` | Clears settled funds into merchant payable |
| Hold and settlement received in either order | `AUTH_RELEASE` | `merch_pending:{merchant_id}` | `card_hold:{card_token}` | Releases the original hold once, even for a partial settlement |
| `payments.chargebacks` | `CHARGEBACK` | `merchant_chargeback_loss` | `card_issuer_recovery` | Posts the disputed amount in the authorization currency |

To prevent duplicate postings during at-least-once broker redeliveries or consumer restarts:
- Automatic offset commits are disabled (`enable.auto.commit = False`).
- Each ledger leg derives a deterministic 64-character SHA-256 hex key:
  $$\text{idempotency\_key} = \text{SHA256}(\texttt{"\{txn\_id\}:\{entry\_type\}:\{direction\}:\{sequence\_no\}"})$$
- Ledger writes execute `INSERT INTO ledger_entries ... ON CONFLICT (idempotency_key) DO NOTHING` inside a PostgreSQL transaction.
- Malformed JSON or schema-invalid payloads are caught and published to `payments.dlq` with source topic, partition, offset, error details, and raw payload.
- Redpanda offsets are committed **synchronously only after** the PostgreSQL transaction commits or Redpanda acknowledges the message on `payments.dlq`. A failed DLQ delivery stops the consumer and leaves the source offset uncommitted.

### Automated Reconciliation Worker (`src/streaming/reconciler.py`)

`run_reconciliation()` audits `ledger_entries` and records open exceptions in `reconciliation_discrepancies`:
- **`UNBALANCED_DOUBLE_ENTRY`:** Detects any `(txn_id, entry_type)` where `SUM(DEBIT) != SUM(CREDIT)`.
- **`AMOUNT_MISMATCH`:** Detects settled amounts that differ from the original authorized hold (such as partial captures or over-settlements).
- **`SETTLEMENT_WITHOUT_AUTH`:** Detects orphan settlement entries lacking a prior `AUTH_HOLD`.
- **`UNRELEASED_HOLD_AFTER_SETTLEMENT`** flags a remaining hold balance after settlement.

---

## 09. Drift Detection & Automated MLflow Promotion Gates

Adversaries adapt quickly once static rules or models block their initial pattern. Starting at Day `75` in our dataset, card-testing bots increase mean probe amounts from **`$8.09` to `$61.38`** and shift into previously quiet Merchant Category Codes (`4829` wire transfer, `5967` direct marketing, `5944` jewelry).

```mermaid
stateDiagram-v2
    [*] --> Monitor: Scheduled Evaluation Window
    Monitor --> Healthy: Max PSI <= 0.20 & EML Loss Within +15%
    Healthy --> [*]
    Monitor --> Retrain: Max PSI > 0.20 or Matured EML Loss > +15%
    Retrain --> GateCheck: Recency-Weighted LightGBM + Isotonic Fit
    GateCheck --> Promoted: All 4 Gates Pass
    GateCheck --> Rejected: Any Gate Fails (Retain @champion)
    Promoted --> [*]: Alias @champion Updated in MLflow
    Rejected --> [*]: Candidate Logged as @challenger Only
```

1. **Drift Detection (`src/mlops/drift_monitor.py`):**
   - **Immediate Proxy Drift (Label-Free):** Computes **Population Stability Index (PSI)** across monitored features and calibrated scores (both overall and fraud-segment distributions to detect `1:400` minority-class shifts) and exports an Evidently HTML report (`artifacts/drift_report.html`).
   - **Matured-Label Concept Drift:** Once 30-day chargeback labels mature, compares realized EML portfolio loss against the pre-drift reference window.
2. **Recency-Weighted Retraining & 4-Gate Promotion (`src/mlops/promotion_gate.py`):**
   - Trains a Challenger LightGBM model up-weighting recent post-drift data (`weight = 4.0` on Days `>= 75`), fits a new out-of-time Isotonic Calibrator, registers the candidate in MLflow as `@challenger`, and promotes it to `@champion` **only when all four gates pass**:
     1. `eml_loss_improved`: Challenger EML dollar loss `<` Champion EML dollar loss on the post-drift evaluation split.
     2. `pr_auc_non_regression`: Challenger PR-AUC `>=` Champion PR-AUC `- 0.005`.
     3. `calibration_ece_ok`: Challenger Expected Calibration Error `< 0.005`.
     4. `latency_p99_ok`: Challenger single-row inference P99 `< 5.0 ms`.

---

## 10. Verified Test Bench & Benchmark Results

*Test bench context: Measured locally on Ubuntu Linux (`x86_64`, Python `3.14`, LightGBM `4.7`, DuckDB `2.0`, Dockerized PostgreSQL `16`, Redis `7.4`, Redpanda `v24.2`). Dollar loss figures reflect the modeled EML unit economics in Section 06 over the 15-day holdout split (`99,691` transactions, `1:400` fraud ratio); exact latencies vary across hardware.*

### 10.1. Model Quality & Single-Row Latency Comparison

| Model Architecture | PR-AUC | ROC-AUC | Single-Row P99 | TreeSHAP P99 | Serving Role |
|---|---:|---:|---:|---:|---|
| **Calibrated LightGBM (`num_threads=1`)** | **0.9819** | **1.0000** | **0.231 ms** | **2.558 ms** | **Production `@champion`** |
| Deep Tabular MLP (`StandardScaler + 64x32`) | 0.9719 | 0.9999 | 1.115 ms | N/A | Offline Baseline (`4.8x` slower) |

![Model Accuracy vs Latency Benchmark](docs/assets/model_latency_benchmark.png)

### 10.2. Probability Calibration Metrics (Holdout Days 60-74)

| Calibration Stage | Expected Calibration Error (ECE) | Brier Score | Relative ECE Change |
|---|---:|---:|---|
| Raw Uncalibrated LightGBM | `0.000116` | `0.000143` | Baseline |
| **Post-Isotonic Calibration** | **`0.000094`** | **`0.000148`** | **`-19.0%` ECE reduction** |

### 10.3. Financial Decision Policy Comparison (15-Day Holdout)

| Decision Policy | Realized Loss (USD) | Fraud Capture | Decline Rate | 3DS Challenge Rate* | Net Savings vs. Static F1 |
|---|---:|---:|---:|---:|---:|
| Static F1 Threshold (`thr = 0.14`) | `$2,046.18` | `97.0%` | `0.24%` | `0.00%` | Baseline |
| **Dynamic Expected-Loss (EML)** | **`$545.21`** | **`98.7%`** | **`0.27%`** | **`0.00%`** | **`+$1,500.97 (-73.4%)`** |

*\*Note: On this pre-drift holdout split, isotonic-calibrated probabilities separated cleanly outside the narrow `+-25%` indifference band; widening `challenge_band_ratio` in `EMLConfig` expands 3DS step-up routing on noisier traffic.*

### 10.4. Automated Verification & Chaos Test Suite (`pytest -v`)

| Test Case | Scenario & Injected Faults | Expected Assertion |
|---|---|---|
| `test_edge_cases_exact_parity` | Cold start, same-millisecond timestamp ties, exact `60,000 ms` and `86,400,001 ms` window eviction boundaries | `max(abs(redis - duckdb)) < 1e-6` |
| `test_10k_chronological_replay_parity` | Sequential replay of 10,000 transactions across all 22 features | `max(abs(redis - duckdb)) < 1e-6` |
| `test_idempotent_duplicate_replay_and_dlq_quarantine` | 51 txns + `20%` duplicate Redpanda deliveries + 5 malformed JSON poison pills + full second consumer-group replay + 1 settlement mismatch | `0` duplicate ledger rows (`306` rows including hold releases), `SUM(DEBIT) == SUM(CREDIT)`, `>= 5` DLQ messages, `1/1` mismatch flagged |
| `test_drift_triggers_retrain_and_promotion_gate` | Drifted Days `75-89` evaluated via Evidently + recency-weighted retrain + 4-stage MLflow promotion gate | `retrain_triggered == True`, HTML report generated, Challenger passes all 4 gates and promotes to `@champion` |

---

## 11. Repository Structure

```text
payment-fraud-ledger-engine/
├── Dockerfile                          # Multi-worker production FastAPI container image
├── LICENSE                             # MIT License
├── README.md                           # System architecture, benchmarks & runbook
├── pyproject.toml                      # Dependencies, build config & pytest settings
├── infra/
│   ├── docker-compose.yml              # PostgreSQL 16, Redis 7.4, Redpanda, Console & MLflow
│   ├── mlflow/Dockerfile               # MLflow tracking server image with PostgreSQL driver
│   └── postgres/init/
│       ├── 00_create_mlflow_db.sql     # Dedicated MLflow metadata database init
│       └── 01_schema.sql               # DDL: authorizations, outbox_events, ledger_entries,
│                                       #      chargeback_events, reconciliation_discrepancies
├── src/
│   ├── common/
│   │   ├── config.py                   # Environment settings & EML cost parameters
│   │   └── schemas.py                  # Frozen Pydantic v2 contracts & SHA-256 idempotency key
│   ├── simulator/
│   │   └── generate_dataset.py         # 90-day, 600k-txn 1:400 generator + 30d lag + drift
│   ├── features/
│   │   ├── schema.py                   # 22-feature ordering, encodings & NumPy vector builder
│   │   ├── lua/velocity.lua            # Atomic Redis Sorted Set 1m/1h/24h velocity script
│   │   ├── online_redis.py             # Sync & async pipelined EVALSHA Redis feature stores
│   │   └── offline_asof.py             # DuckDB RANGE BETWEEN W PRECEDING AND 1 PRECEDING joins
│   ├── ml/
│   │   ├── calibration.py              # Out-of-time IsotonicRegression, ECE & Brier metrics
│   │   ├── expected_loss.py            # Amount-aware EML cost matrix & indifference threshold
│   │   ├── explain.py                  # Native C++ TreeSHAP -> RC01..RC18 reason code mapper
│   │   └── train.py                    # LightGBM vs. MLP benchmark, calibration & MLflow logger
│   ├── api/
│   │   ├── model_loader.py             # Single-threaded LightGBM + calibrator hot-path engine
│   │   └── main.py                     # FastAPI /v1/score, Redis fallback, ACID outbox & metrics
│   ├── streaming/
│   │   ├── outbox_relay.py             # FOR UPDATE SKIP LOCKED polling relay -> Redpanda
│   │   ├── consumers.py                # Manual-commit idempotent double-entry consumer + DLQ
│   │   └── reconciler.py               # Double-entry balance & auth-vs-settled audit job
│   └── mlops/
│       ├── drift_monitor.py            # Evidently HTML report + overall/fraud-segment PSI
│       └── promotion_gate.py           # Recency-weighted retraining & 4-gate MLflow promoter
├── scripts/
│   └── generate_docs_charts.py         # Renders Swiss-style high-DPI PNG charts in docs/assets/
├── docs/assets/                        # Generated benchmark, calibration, latency & drift charts
└── tests/
    ├── test_feature_parity.py          # Edge-case + 10,000-row online/offline parity tests
    ├── test_payment_integrity.py       # Retry conflicts, chargeback currency & broker delivery
    ├── test_review_fixes.py            # Integration tests for retries, holds, DLQ & clock skew
    ├── test_ledger_chaos.py            # Duplicate replay, poison-pill DLQ & reconciliation tests
    ├── test_mlops_lifecycle.py         # Drift detection & automated MLflow promotion gate test
    └── load/locustfile.py              # 500 req/s target FastHttpUser load generator
```

---

## 12. Complete Runbook (Setup, Inference, Streaming & Load Tests)

### Local Service Endpoints

*(Host ports `5433`, `6380`, and `8020` are mapped so the stack runs cleanly alongside any pre-existing local PostgreSQL, Redis, or web servers.)*

| Service | Local Address | Role |
|---|---|---|
| **FastAPI Scoring Service** | `http://127.0.0.1:8020` (`/docs`, `/health`, `/metrics`) | Real-time scoring & interactive OpenAPI docs |
| **PostgreSQL 16** | `127.0.0.1:5433` (`fraud_engine` / `mlflow`) | Authorizations, Outbox & Double-Entry Ledger |
| **Redis 7.4** | `127.0.0.1:6380` | Real-time ZSET sliding-window velocity store |
| **Redpanda Broker** | `127.0.0.1:19092` | Kafka-compatible streaming broker |
| **Redpanda Console** | `http://127.0.0.1:8080` | Topic, partition, consumer lag & DLQ UI |
| **MLflow Tracking** | `http://127.0.0.1:5000` (or `sqlite:///mlflow.db`) | Experiment tracking & `@champion` registry |

### Step 1. Clone, Install Dependencies & Boot Infrastructure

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

For an existing PostgreSQL volume, back up the database and review [the migration](src/common/db_migrate.py) before running `python -m src.common.db_migrate`. It updates the ledger and reconciliation constraints and removes duplicate outbox rows before creating the unique index. Fresh volumes use the updated schema automatically.

### Step 2. Generate 90-Day Dataset, Build ASOF Features & Train Champion

```bash
# 1. Synthesize 600,000 transactions (1:400 fraud + 30d chargeback lag + Day 75 concept drift)
python -m src.simulator.generate_dataset

# 2. Compute 22 point-in-time offline features via DuckDB RANGE window joins
python -m src.features.offline_asof

# 3. Train calibrated LightGBM vs. MLP baseline, compute EML savings & save champion bundle
MLFLOW_HTTP_REQUEST_TIMEOUT=5 python -m src.ml.train
```

### Step 3. Run the Full Automated Test Suite

Use a dedicated test stack. The integration tests write payment events and ledger entries. To check retry handling, chargeback currency and broker failures without Docker or a trained model, run `python -m pytest -q tests/test_payment_integrity.py`.

```bash
python -m pytest -v
```

### Step 4. Start the FastAPI Scoring Engine & Score Live Payments

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8020 --workers 4 --loop uvloop --http httptools --no-access-log
```

In a second terminal, send a **high-risk cross-border quasi-cash/crypto request** (`MCC 6051`, `$850.00`, CNP):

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

<details>
<summary><strong>Sample JSON Response: High-Risk Payment (DECLINE + Reason Codes)</strong></summary>

```json
{
  "schema_version": "1.0",
  "txn_id": "550e8400-e29b-41d4-a716-446655440000",
  "decision": "DECLINE",
  "raw_score": 0.999412,
  "calibrated_prob": 1.0,
  "expected_loss_approve_cents": 87500.0,
  "expected_loss_decline_cents": 0.0,
  "model_version": "lgbm_v1_champion",
  "reason_codes": [
    {
      "code": "RC16_HIGH_RISK_MCC",
      "feature": "mcc_code",
      "shap_value": 5.5807,
      "description": "High-risk merchant category code"
    },
    {
      "code": "RC17_CROSS_BORDER",
      "feature": "country_code_id",
      "shap_value": 4.2198,
      "description": "Elevated cross-border / geo risk"
    },
    {
      "code": "RC14_HIGH_AMOUNT",
      "feature": "amount_cents",
      "shap_value": 2.3705,
      "description": "Elevated transaction dollar amount"
    }
  ],
  "degraded_features": false,
  "latency_ms": 9.42
}
```

</details>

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

### Step 5. Relay Outbox Events, Post Double-Entry Ledger & Reconcile

```bash
# Drain PENDING outbox_events from PostgreSQL into Redpanda
python -m src.streaming.outbox_relay --once

# Consume Redpanda events into idempotent double-entry ledger_entries
python -m src.streaming.consumers

# Verify balanced DEBIT/CREDIT totals and check for settlement discrepancies
python -m src.streaming.reconciler
```

### Step 6. Run 500 req/s Load Test & Drift/Promotion Pipeline

```bash
# Target 500 req/s (50 FastHttpUsers * 10 req/s each for 30s)
locust -f tests/load/locustfile.py --headless --host http://127.0.0.1:8020 -u 50 -r 25 -t 30s --only-summary

# Execute Evidently drift report + automated MLflow Challenger/Champion promotion gate
python -m src.mlops.drift_monitor
python -m src.mlops.promotion_gate
```

---

## 13. Production Trade-Offs & Future Roadmap

- **SQL Outbox Polling vs. WAL Change-Data-Capture (CDC):** Polling `outbox_events` with `FOR UPDATE SKIP LOCKED` requires no external connectors and typically adds around `200 ms` relay lag on the async ledger path. At higher sustained write throughput, tailing PostgreSQL's Write-Ahead Log via Debezium CDC removes polling queries from the primary database.
- **Exact Sorted Sets vs. Bucketed Counters for Mega-Merchants:** Per-entity Redis Sorted Sets give exact millisecond window parity for cards and mid-size merchants, whereas a mega-merchant processing millions of daily transactions would create a large hot ZSET. Scaling further splits merchant windows into **1-minute ring-buffer hash buckets** (`HINCRBY`) paired with **HyperLogLog** (`PFADD`) for `merch_uniq_card_24h` across a sharded Redis Cluster.
- **30-Day Maturation Embargo vs. Delayed-Feedback Survival Models:** Holding out unmatured recent days avoids false-negative label contamination at the cost of delaying adaptation until either proxy PSI triggers or labels mature. Incorporating **importance-weighted delayed-feedback likelihood** (survival-adjusted loss weighting) allows partial gradient updates from recent transactions while accounting for remaining chargeback arrival probability.
- **Graph Fraud Rings Across Shared Devices & IPs:** `merch_uniq_card_24h` captures single-merchant card testing rings; adding heterogeneous **Graph Neural Network (GNN)** or streaming connected-component embeddings over shared device fingerprints, IP subnets, and billing addresses extends detection to coordinated multi-merchant rings.

---

## License

Released under the [MIT License](LICENSE).
