from __future__ import annotations

import time
import uuid

import psycopg
from confluent_kafka import Producer

from src.common.config import settings
from src.common.schemas import AuthorizedEvent, DecisionAction, SettlementEvent
from src.streaming.consumers import consume_until_idle
from src.streaming.reconciler import run_reconciliation


def test_idempotent_duplicate_replay_and_dlq_quarantine() -> None:
    """Inject 50 valid txns + 20% duplicate replays + 5 poison pills; assert 0 duplicates & 5 DLQ."""
    producer = Producer({"bootstrap.servers": settings.kafka_bootstrap_servers, "acks": "all"})
    now_ms = int(time.time() * 1000)
    txn_ids: list[str] = []
    mismatch_txn = str(uuid.uuid4())

    # 1. Publish 50 approved auths + 50 matching settlements (+ 10 duplicate replays)
    for i in range(50):
        tid = uuid.uuid4()
        txn_ids.append(str(tid))
        amt = 1000 + i * 100
        auth_ev = AuthorizedEvent(
            event_id=uuid.uuid4(), txn_id=tid, card_token=f"chaos_c_{i}",
            merchant_id=f"chaos_m_{i % 5}", amount_cents=amt, currency="USD",
            decision=DecisionAction.APPROVE, calibrated_prob=0.001, event_ts_ms=now_ms + i,
        )
        settle_ev = SettlementEvent(
            event_id=uuid.uuid4(), txn_id=tid, merchant_id=f"chaos_m_{i % 5}",
            settled_amount_cents=amt, currency="USD", settled_ts_ms=now_ms + 5000 + i,
        )
        producer.produce(settings.topic_authorized, key=str(tid).encode(), value=auth_ev.model_dump_json().encode())
        producer.produce(settings.topic_settled, key=str(tid).encode(), value=settle_ev.model_dump_json().encode())
        if i < 10:  # 20% intentional duplicate delivery
            producer.produce(settings.topic_authorized, key=str(tid).encode(), value=auth_ev.model_dump_json().encode())
            producer.produce(settings.topic_settled, key=str(tid).encode(), value=settle_ev.model_dump_json().encode())

    # 2. Publish 1 intentional auth-vs-settled amount mismatch for reconciler verification
    txn_ids.append(mismatch_txn)
    m_auth = AuthorizedEvent(
        event_id=uuid.uuid4(), txn_id=uuid.UUID(mismatch_txn), card_token="chaos_c_mm",
        merchant_id="chaos_m_mm", amount_cents=5000, currency="USD",
        decision=DecisionAction.APPROVE, calibrated_prob=0.002, event_ts_ms=now_ms,
    )
    m_settle = SettlementEvent(
        event_id=uuid.uuid4(), txn_id=uuid.UUID(mismatch_txn), merchant_id="chaos_m_mm",
        settled_amount_cents=5500, currency="USD", settled_ts_ms=now_ms + 2000,
    )
    producer.produce(settings.topic_authorized, key=mismatch_txn.encode(), value=m_auth.model_dump_json().encode())
    producer.produce(settings.topic_settled, key=mismatch_txn.encode(), value=m_settle.model_dump_json().encode())

    # 3. Publish 5 poison-pill malformed messages
    poison_tag = f"poison_{uuid.uuid4().hex[:8]}"
    for j in range(5):
        producer.produce(settings.topic_settled, value=f"{{\"bad_json\": \"{poison_tag}_{j}\"".encode())
    producer.flush(timeout=10.0)

    # 4. Run consumer with a fresh group (drains all events + simulates crash-restart replay)
    group = f"chaos_group_{uuid.uuid4().hex[:8]}"
    stats = consume_until_idle(group_id=group, idle_polls=4)
    assert stats["dlq"] >= 5, f"Expected >=5 DLQ quarantines, got {stats}"

    # 5. Replay the exact same messages with a SECOND consumer group -> 0 new rows inserted
    replay_stats = consume_until_idle(group_id=f"{group}_replay", idle_polls=4)
    assert replay_stats["ledger_rows"] == 0, f"Duplicate ledger postings on replay: {replay_stats}"

    # 6. Verify exact ledger row count (51 txns * hold, release and settlement * 2 sides = 306 rows)
    with psycopg.connect(settings.postgres_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM ledger_entries WHERE txn_id = ANY(%s::uuid[])", (txn_ids,))
            assert cur.fetchone()[0] == 51 * 6

            cur.execute(
                """
                SELECT SUM(CASE WHEN direction='DEBIT' THEN amount_cents ELSE 0 END),
                       SUM(CASE WHEN direction='CREDIT' THEN amount_cents ELSE 0 END)
                FROM ledger_entries WHERE txn_id = ANY(%s::uuid[])
                """,
                (txn_ids,),
            )
            debits, credits = cur.fetchone()
            assert debits == credits

        # 7. Verify reconciler finds 0 unbalanced entries and catches the 1 injected mismatch
        report = run_reconciliation(conn, txn_ids=txn_ids)
        assert report["unbalanced_double_entry"] == 0
        assert report["unreleased_holds"] == 0
        assert report["amount_mismatches"] == 1
        assert report["settlement_without_auth"] == 0
