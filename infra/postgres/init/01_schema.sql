CREATE TABLE IF NOT EXISTS authorizations (
    txn_id              UUID PRIMARY KEY,
    card_token          TEXT NOT NULL,
    merchant_id         TEXT NOT NULL,
    mcc                 VARCHAR(4) NOT NULL,
    amount_cents        BIGINT NOT NULL CHECK (amount_cents > 0),
    currency            CHAR(3) NOT NULL DEFAULT 'USD',
    event_ts_ms         BIGINT NOT NULL,
    decision            VARCHAR(16) NOT NULL CHECK (decision IN ('APPROVE', 'CHALLENGE', 'DECLINE')),
    raw_score           DOUBLE PRECISION NOT NULL,
    calibrated_prob     DOUBLE PRECISION NOT NULL CHECK (calibrated_prob >= 0.0 AND calibrated_prob <= 1.0),
    expected_loss_cents DOUBLE PRECISION NOT NULL,
    model_version       TEXT NOT NULL,
    reason_codes        JSONB NOT NULL DEFAULT '[]'::jsonb,
    degraded_features   BOOLEAN NOT NULL DEFAULT FALSE,
    latency_ms          DOUBLE PRECISION NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_auth_event_ts ON authorizations (event_ts_ms);
CREATE INDEX idx_auth_card_ts ON authorizations (card_token, event_ts_ms DESC);
CREATE INDEX idx_auth_decision ON authorizations (decision, created_at DESC);

CREATE TABLE IF NOT EXISTS outbox_events (
    event_id            UUID PRIMARY KEY,
    aggregate_id        UUID NOT NULL,
    topic               TEXT NOT NULL,
    partition_key       TEXT NOT NULL,
    payload             JSONB NOT NULL,
    status              VARCHAR(16) NOT NULL DEFAULT 'PENDING'
                            CHECK (status IN ('PENDING', 'PUBLISHED', 'FAILED')),
    retry_count         INT NOT NULL DEFAULT 0,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    published_at        TIMESTAMPTZ
);

CREATE UNIQUE INDEX uq_outbox_aggregate_topic ON outbox_events (aggregate_id, topic);

CREATE INDEX idx_outbox_pending
    ON outbox_events (created_at ASC)
    WHERE status = 'PENDING';

CREATE TABLE IF NOT EXISTS ledger_entries (
    entry_id            BIGSERIAL PRIMARY KEY,
    idempotency_key     CHAR(64) NOT NULL UNIQUE,
    txn_id              UUID NOT NULL,
    account_id          TEXT NOT NULL,
    direction           VARCHAR(6) NOT NULL CHECK (direction IN ('DEBIT', 'CREDIT')),
    entry_type          VARCHAR(24) NOT NULL CHECK (entry_type IN (
                            'AUTH_HOLD', 'AUTH_RELEASE',
                            'SETTLEMENT', 'CHARGEBACK', 'CHARGEBACK_FEE'
                        )),
    amount_cents        BIGINT NOT NULL CHECK (amount_cents > 0),
    currency            CHAR(3) NOT NULL DEFAULT 'USD',
    event_ts_ms         BIGINT NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_ledger_txn ON ledger_entries (txn_id, entry_type);
CREATE INDEX idx_ledger_account ON ledger_entries (account_id, created_at DESC);

CREATE TABLE IF NOT EXISTS chargeback_events (
    chargeback_id       UUID PRIMARY KEY,
    txn_id              UUID NOT NULL UNIQUE REFERENCES authorizations (txn_id),
    reason_code         VARCHAR(32) NOT NULL,
    amount_cents        BIGINT NOT NULL CHECK (amount_cents > 0),
    chargeback_ts_ms    BIGINT NOT NULL,
    received_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_cb_ts ON chargeback_events (chargeback_ts_ms);

CREATE TABLE IF NOT EXISTS reconciliation_discrepancies (
    discrepancy_id      BIGSERIAL PRIMARY KEY,
    txn_id              UUID NOT NULL,
    discrepancy_type    VARCHAR(32) NOT NULL CHECK (discrepancy_type IN (
                            'UNBALANCED_DOUBLE_ENTRY',
                            'AMOUNT_MISMATCH',
                            'UNRELEASED_HOLD_AFTER_SETTLEMENT',
                            'EXPIRED_AUTH_HOLD',
                            'SETTLEMENT_WITHOUT_AUTH'
                        )),
    authorized_cents    BIGINT,
    settled_cents       BIGINT,
    details             JSONB NOT NULL DEFAULT '{}'::jsonb,
    resolved            BOOLEAN NOT NULL DEFAULT FALSE,
    detected_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX idx_recon_unique_open
    ON reconciliation_discrepancies (txn_id, discrepancy_type)
    WHERE resolved = FALSE;
