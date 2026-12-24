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
    """Insert balanced DEBIT + CREDIT pair with deterministic idempotency keys."""
    rows = [
        (make_idempotency_key(txn_id, entry_type, "DEBIT", sequence_no), txn_id, debit_acct, "DEBIT", entry_type, amount_cents, currency, event_ts_ms),
        (make_idempotency_key(txn_id, entry_type, "CREDIT", sequence_no), txn_id, credit_acct, "CREDIT", entry_type, amount_cents, currency, event_ts_ms),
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


def process_message(conn: psycopg.Connection, topic: str, raw_value: bytes) -> int:
    """Validate event and write idempotent double-entry ledger rows inside an ACID txn."""
    payload = json.loads(raw_value.decode("utf-8"))
    with conn.transaction():
        with conn.cursor() as cur:
            if topic == settings.topic_authorized:
                ev = AuthorizedEvent.model_validate(payload)
                if ev.decision != DecisionAction.APPROVE:
                    return 0
                return _insert_double_entry(
                    cur, str(ev.txn_id), f"card_hold:{ev.card_token}", f"merch_pending:{ev.merchant_id}",
                    "AUTH_HOLD", ev.amount_cents, ev.currency, ev.event_ts_ms, sequence_no=1,
                )
            elif topic == settings.topic_settled:
                ev = SettlementEvent.model_validate(payload)
                return _insert_double_entry(
                    cur, str(ev.txn_id), "network_clearing", f"merch_payable:{ev.merchant_id}",
                    "SETTLEMENT", ev.settled_amount_cents, ev.currency, ev.settled_ts_ms, sequence_no=ev.sequence_no,
                )
            elif topic == settings.topic_chargebacks:
                ev = ChargebackEvent.model_validate(payload)
                cur.execute(
                    """
                    INSERT INTO chargeback_events (chargeback_id, txn_id, reason_code, amount_cents, chargeback_ts_ms)
                    VALUES (%s, %s, %s, %s, %s) ON CONFLICT (txn_id) DO NOTHING
                    """,
                    (str(ev.chargeback_id), str(ev.txn_id), ev.reason_code, ev.amount_cents, ev.chargeback_ts_ms),
                )
                return _insert_double_entry(
                    cur, str(ev.txn_id), "merchant_chargeback_loss", "card_issuer_recovery",
                    "CHARGEBACK", ev.amount_cents, "USD", ev.chargeback_ts_ms, sequence_no=1,
                )
            raise ValueError(f"Unsupported topic: {topic}")


def consume_until_idle(
    group_id: str = "ledger-reconciler-v1",
    topics: list[str] | None = None,
    idle_polls: int = 5,
    max_messages: int | None = None,
) -> dict[str, int]:
    topics = topics or [settings.topic_authorized, settings.topic_settled, settings.topic_chargebacks]
    consumer = Consumer({
        "bootstrap.servers": settings.kafka_bootstrap_servers,
        "group.id": group_id,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
    })
    dlq_producer = Producer({"bootstrap.servers": settings.kafka_bootstrap_servers, "acks": "all"})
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
                except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                    dlq_body = json.dumps({
                        "source_topic": msg.topic(),
                        "partition": msg.partition(),
                        "offset": msg.offset(),
                        "error": str(exc),
                        "raw_payload": msg.value().decode("utf-8", errors="replace"),
                    }).encode("utf-8")
                    dlq_producer.produce(settings.topic_dlq, value=dlq_body)
                    dlq_producer.flush(timeout=5.0)
                    stats["dlq"] += 1

                # Commit Redpanda offset ONLY after Postgres commit or DLQ quarantine
                consumer.commit(message=msg, asynchronous=False)
                if max_messages and (stats["processed"] + stats["dlq"]) >= max_messages:
                    break
    finally:
        consumer.close()
    return stats


if __name__ == "__main__":
    print("[consumer] summary:", consume_until_idle())
