from __future__ import annotations

import json

import psycopg
from confluent_kafka import Consumer, Producer
from pydantic import ValidationError

from src.common.config import settings
from src.common.schemas import (
    AuthorizedEvent,
    ChargebackEvent,
    DecisionAction,
    SettlementEvent,
    make_idempotency_key,
)
from src.streaming.delivery import DeliveryBatch


class OrphanTransactionError(ValueError):
    """Raised when a downstream event references an unknown authorization txn_id."""


def _insert_double_entry(
    cur: psycopg.Cursor,
    txn_id: str,
    debit_acct: str,
    credit_acct: str,
    entry_type: str,
    amount_cents: int,
    currency: str,
    event_ts_ms: int,
    sequence_no: int = 1,
) -> int:
    rows = [
        (
            make_idempotency_key(txn_id, entry_type, "DEBIT", sequence_no),
            txn_id,
            debit_acct,
            "DEBIT",
            entry_type,
            amount_cents,
            currency,
            event_ts_ms,
        ),
        (
            make_idempotency_key(txn_id, entry_type, "CREDIT", sequence_no),
            txn_id,
            credit_acct,
            "CREDIT",
            entry_type,
            amount_cents,
            currency,
            event_ts_ms,
        ),
    ]
    inserted = 0
    for r in rows:
        cur.execute(
            """
            INSERT INTO ledger_entries (
                idempotency_key, txn_id, account_id, direction,
                entry_type, amount_cents, currency, event_ts_ms
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (idempotency_key) DO NOTHING
            """,
            r,
        )
        inserted += cur.rowcount
    return inserted


def _lock_payment(cur: psycopg.Cursor, txn_id) -> None:
    # Different partitions can deliver the hold and settlement concurrently.
    cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s::text, 0))", (str(txn_id),))


def process_message(conn: psycopg.Connection, topic: str, raw_value: bytes | None) -> int:
    """Validate event and post balanced, idempotent double-entry ledger rows."""
    if raw_value is None:
        raise ValueError("Missing event payload")
    payload = json.loads(raw_value.decode("utf-8"))
    with conn.transaction():
        with conn.cursor() as cur:
            if topic == settings.topic_authorized:
                ev = AuthorizedEvent.model_validate(payload)
                if ev.decision != DecisionAction.APPROVE:
                    return 0
                _lock_payment(cur, ev.txn_id)
                debit_hold = f"card_hold:{ev.card_token}"
                credit_hold = f"merch_pending:{ev.merchant_id}"
                inserted = _insert_double_entry(
                    cur,
                    str(ev.txn_id),
                    debit_hold,
                    credit_hold,
                    "AUTH_HOLD",
                    ev.amount_cents,
                    ev.currency,
                    ev.event_ts_ms,
                    sequence_no=1,
                )
                # If settlement already arrived out-of-order, immediately release hold
                cur.execute(
                    """
                    SELECT MAX(event_ts_ms)
                    FROM ledger_entries
                    WHERE txn_id = %s AND entry_type = 'SETTLEMENT'
                    """,
                    (str(ev.txn_id),),
                )
                settled_ts = cur.fetchone()[0]
                if settled_ts is not None:
                    inserted += _insert_double_entry(
                        cur,
                        str(ev.txn_id),
                        credit_hold,
                        debit_hold,
                        "AUTH_RELEASE",
                        ev.amount_cents,
                        ev.currency,
                        int(settled_ts),
                        sequence_no=1,
                    )
                return inserted

            if topic == settings.topic_settled:
                ev = SettlementEvent.model_validate(payload)
                _lock_payment(cur, ev.txn_id)
                inserted = _insert_double_entry(
                    cur,
                    str(ev.txn_id),
                    "network_clearing",
                    f"merch_payable:{ev.merchant_id}",
                    "SETTLEMENT",
                    ev.settled_amount_cents,
                    ev.currency,
                    ev.settled_ts_ms,
                    sequence_no=ev.sequence_no,
                )
                # Release original AUTH_HOLD if present so hold accounts net to 0
                cur.execute(
                    """
                    SELECT
                        MAX(CASE WHEN direction = 'DEBIT' THEN account_id END),
                        MAX(CASE WHEN direction = 'CREDIT' THEN account_id END),
                        MAX(amount_cents),
                        MAX(currency)
                    FROM ledger_entries
                    WHERE txn_id = %s AND entry_type = 'AUTH_HOLD'
                    """,
                    (str(ev.txn_id),),
                )
                hold_debit, hold_credit, hold_amt, hold_curr = cur.fetchone()
                if hold_debit is not None and hold_credit is not None:
                    inserted += _insert_double_entry(
                        cur,
                        str(ev.txn_id),
                        str(hold_credit),
                        str(hold_debit),
                        "AUTH_RELEASE",
                        int(hold_amt),
                        str(hold_curr),
                        ev.settled_ts_ms,
                        sequence_no=1,
                    )
                return inserted

            if topic == settings.topic_chargebacks:
                ev = ChargebackEvent.model_validate(payload)
                cur.execute(
                    "SELECT currency FROM authorizations WHERE txn_id = %s",
                    (str(ev.txn_id),),
                )
                authorization = cur.fetchone()
                if authorization is None:
                    raise OrphanTransactionError(
                        f"Chargeback references unknown authorization txn_id={ev.txn_id}"
                    )
                cur.execute(
                    """
                    INSERT INTO chargeback_events (
                        chargeback_id, txn_id, reason_code, amount_cents, chargeback_ts_ms
                    ) VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (txn_id) DO NOTHING
                    """,
                    (
                        str(ev.chargeback_id),
                        str(ev.txn_id),
                        ev.reason_code,
                        ev.amount_cents,
                        ev.chargeback_ts_ms,
                    ),
                )
                return _insert_double_entry(
                    cur,
                    str(ev.txn_id),
                    "merchant_chargeback_loss",
                    "card_issuer_recovery",
                    "CHARGEBACK",
                    ev.amount_cents,
                    authorization[0],
                    ev.chargeback_ts_ms,
                    sequence_no=1,
                )

            raise ValueError(f"Unsupported topic: {topic}")


def consume_until_idle(
    group_id: str = "ledger-reconciler-v1",
    topics: list[str] | None = None,
    idle_polls: int = 5,
    max_messages: int | None = None,
) -> dict[str, int]:
    topics = topics or [
        settings.topic_authorized,
        settings.topic_settled,
        settings.topic_chargebacks,
    ]
    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )
    dlq_producer = Producer(
        {"bootstrap.servers": settings.kafka_bootstrap_servers, "acks": "all"}
    )
    consumer.subscribe(topics)

    stats = {"processed": 0, "ledger_rows": 0, "dlq": 0}
    empty_streak = 0

    try:
        with psycopg.connect(settings.postgres_dsn) as conn:
            while True:
                msg = consumer.poll(timeout=0.5)
                if msg is None:
                    empty_streak += 1
                    if empty_streak >= idle_polls:
                        break
                    continue
                if msg.error():
                    continue
                empty_streak = 0

                try:
                    rows = process_message(conn, msg.topic(), msg.value())
                    stats["processed"] += 1
                    stats["ledger_rows"] += rows
                except (
                    json.JSONDecodeError,
                    ValidationError,
                    ValueError,
                    psycopg.errors.ForeignKeyViolation,
                    psycopg.errors.CheckViolation,
                ) as exc:
                    dlq_body = json.dumps(
                        {
                            "source_topic": msg.topic(),
                            "partition": msg.partition(),
                            "offset": msg.offset(),
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "raw_payload": (msg.value() or b"").decode("utf-8", errors="replace"),
                        }
                    ).encode("utf-8")
                    batch = DeliveryBatch(dlq_producer)
                    batch.send(settings.topic_dlq, value=dlq_body)
                    batch.confirm(timeout=5.0)
                    stats["dlq"] += 1

                consumer.commit(message=msg, asynchronous=False)
                if max_messages and (stats["processed"] + stats["dlq"]) >= max_messages:
                    break
    finally:
        consumer.close()
    return stats


if __name__ == "__main__":
    print("[consumer] summary:", consume_until_idle())
