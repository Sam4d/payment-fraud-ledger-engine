from __future__ import annotations
import asyncio
import time
import uuid
import httpx
import psycopg
import pytest
from confluent_kafka import Producer

from src.api.main import app, lifespan
from src.common.config import settings
from src.common.schemas import (
    AuthorizedEvent,
    ChargebackEvent,
    DecisionAction,
    SettlementEvent,
)
from src.features.online_redis import RedisVelocityStore
from src.features.schema import FEATURE_COLUMNS
from src.streaming.consumers import consume_until_idle
from src.streaming.reconciler import run_reconciliation


def test_bug1_unknown_chargeback_quarantined_to_dlq_without_crash() -> None:
    """Chargeback referencing an unknown txn_id must go to DLQ, commit offset, and not crash."""
    producer = Producer({"bootstrap.servers": settings.kafka_bootstrap_servers, "acks": "all"})
    now_ms = int(time.time() * 1000)

    unknown_cb = ChargebackEvent(
        chargeback_id=uuid.uuid4(),
        txn_id=uuid.uuid4(),  # Not in authorizations -> FK target missing
        reason_code="10.4_OTHER_FRAUD_CNP",
        amount_cents=4200,
        chargeback_ts_ms=now_ms,
    )
    valid_tid = uuid.uuid4()
    valid_auth = AuthorizedEvent(
        event_id=uuid.uuid4(),
        txn_id=valid_tid,
        card_token="cb_bug_card",
        merchant_id="cb_bug_merch",
        amount_cents=3100,
        currency="USD",
        decision=DecisionAction.APPROVE,
        calibrated_prob=0.002,
        event_ts_ms=now_ms + 10,
    )
    producer.produce(
        settings.topic_chargebacks,
        key=str(unknown_cb.txn_id).encode(),
        value=unknown_cb.model_dump_json().encode(),
    )
    producer.produce(
        settings.topic_authorized,
        key=str(valid_tid).encode(),
        value=valid_auth.model_dump_json().encode(),
    )
    producer.flush(timeout=10.0)

    group = f"test_fk_dlq_{uuid.uuid4().hex[:8]}"
    stats = consume_until_idle(group_id=group, idle_polls=4)
    assert stats["dlq"] >= 1, f"Expected orphan chargeback in DLQ, got {stats}"

    # Second poll on same consumer group must see 0 uncommitted messages (no crash-loop)
    second_pass = consume_until_idle(group_id=group, idle_polls=3)
    assert second_pass["dlq"] == 0

    with psycopg.connect(settings.postgres_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM ledger_entries WHERE txn_id = %s", (str(valid_tid),))
            assert cur.fetchone()[0] == 2


def test_bug2_far_future_timestamp_cannot_evict_redis_velocity() -> None:
    """A spoofed far-future client event_ts_ms must not wipe prior 24h velocity history."""
    prefix = f"test_clock_{uuid.uuid4().hex[:8]}"
    store = RedisVelocityStore(settings.redis_url, key_prefix=prefix, enforce_wall_clock=True)
    idx_cnt_1m = FEATURE_COLUMNS.index("card_cnt_1m")
    idx_cnt_24h = FEATURE_COLUMNS.index("card_cnt_24h")
    now_ms = int(time.time() * 1000)

    try:
        for i in range(3):
            store.fetch_and_update(
                txn_id=f"legit_{i}",
                card_token="victim_card",
                merchant_id="m_clock",
                mcc="5411",
                country_code="US",
                card_present=False,
                amount_cents=1500,
                event_ts_ms=now_ms - (3 - i) * 1000,
            )

        # Attacker sends event_ts_ms 180 days in the future attempting to evict ZSET
        far_future_ms = now_ms + 180 * 86_400_000
        vec_spoof = store.fetch_and_update(
            txn_id="spoof_future",
            card_token="victim_card",
            merchant_id="m_clock",
            mcc="5411",
            country_code="US",
            card_present=False,
            amount_cents=1500,
            event_ts_ms=far_future_ms,
        )
        assert vec_spoof[idx_cnt_1m] == 3.0
        assert vec_spoof[idx_cnt_24h] == 3.0

        vec_after = store.fetch_and_update(
            txn_id="legit_after",
            card_token="victim_card",
            merchant_id="m_clock",
            mcc="5411",
            country_code="US",
            card_present=False,
            amount_cents=1500,
            event_ts_ms=int(time.time() * 1000) + 50,
        )
        assert vec_after[idx_cnt_1m] == 4.0
        assert vec_after[idx_cnt_24h] == 4.0
    finally:
        keys = list(store.client.scan_iter(f"{prefix}:*"))
        if keys:
            store.client.delete(*keys)


@pytest.mark.asyncio
async def test_bug3_retry_score_same_txn_id_queues_single_outbox_event() -> None:
    """Retrying /v1/score with the same txn_id must not queue a second outbox row."""
    tid = str(uuid.uuid4())
    card = f"retry_card_{uuid.uuid4().hex[:8]}"
    payload = {
        "txn_id": tid,
        "card_token": card,
        "merchant_id": "retry_merch_01",
        "mcc": "5411",
        "amount_cents": 2750,
        "currency": "USD",
        "card_present": True,
        "country_code": "US",
        "event_ts_ms": int(time.time() * 1000),
    }

    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r1 = await client.post("/v1/score", json=payload)
            r2, r3 = await asyncio.gather(
                client.post("/v1/score", json=payload),
                client.post("/v1/score", json=payload),
            )

    assert r1.status_code == 200 and r2.status_code == 200 and r3.status_code == 200
    assert r1.json()["decision"] == r2.json()["decision"] == r3.json()["decision"]
    assert r1.json()["raw_score"] == r2.json()["raw_score"]

    with psycopg.connect(settings.postgres_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM authorizations WHERE txn_id = %s", (tid,))
            assert cur.fetchone()[0] == 1
            cur.execute("SELECT COUNT(*) FROM outbox_events WHERE aggregate_id = %s", (tid,))
            assert cur.fetchone()[0] == 1


def test_bug4_settlement_releases_authorization_hold_to_zero() -> None:
    """Settling an approved authorization (in-order or out-of-order) must zero out hold balances."""
    producer = Producer({"bootstrap.servers": settings.kafka_bootstrap_servers, "acks": "all"})
    now_ms = int(time.time() * 1000)
    card_in = f"hold_card_in_{uuid.uuid4().hex[:6]}"
    card_oo = f"hold_card_oo_{uuid.uuid4().hex[:6]}"
    merch = f"hold_merch_{uuid.uuid4().hex[:6]}"

    # Case A: Standard in-order AUTH -> SETTLEMENT
    tid_in = uuid.uuid4()
    auth_in = AuthorizedEvent(
        event_id=uuid.uuid4(),
        txn_id=tid_in,
        card_token=card_in,
        merchant_id=merch,
        amount_cents=7500,
        currency="USD",
        decision=DecisionAction.APPROVE,
        calibrated_prob=0.001,
        event_ts_ms=now_ms,
    )
    settle_in = SettlementEvent(
        event_id=uuid.uuid4(),
        txn_id=tid_in,
        merchant_id=merch,
        settled_amount_cents=7500,
        currency="USD",
        settled_ts_ms=now_ms + 5000,
    )

    # Case B: Out-of-order SETTLEMENT -> AUTH
    tid_oo = uuid.uuid4()
    settle_oo = SettlementEvent(
        event_id=uuid.uuid4(),
        txn_id=tid_oo,
        merchant_id=merch,
        settled_amount_cents=4200,
        currency="USD",
        settled_ts_ms=now_ms + 2000,
    )
    auth_oo = AuthorizedEvent(
        event_id=uuid.uuid4(),
        txn_id=tid_oo,
        card_token=card_oo,
        merchant_id=merch,
        amount_cents=4200,
        currency="USD",
        decision=DecisionAction.APPROVE,
        calibrated_prob=0.001,
        event_ts_ms=now_ms,
    )

    group = f"test_hold_rel_{uuid.uuid4().hex[:8]}"
    producer.produce(settings.topic_authorized, key=str(tid_in).encode(), value=auth_in.model_dump_json().encode())
    producer.produce(settings.topic_settled, key=str(tid_oo).encode(), value=settle_oo.model_dump_json().encode())
    producer.flush(timeout=10.0)
    consume_until_idle(group_id=group, idle_polls=3)

    producer.produce(settings.topic_settled, key=str(tid_in).encode(), value=settle_in.model_dump_json().encode())
    producer.produce(settings.topic_authorized, key=str(tid_oo).encode(), value=auth_oo.model_dump_json().encode())
    producer.flush(timeout=10.0)
    consume_until_idle(group_id=group, idle_polls=3)

    tids = [str(tid_in), str(tid_oo)]
    with psycopg.connect(settings.postgres_dsn) as conn:
        with conn.cursor() as cur:
            # Net balance across card_hold:* and merch_pending:* must be 0
            cur.execute(
                """
                SELECT account_id,
                       SUM(CASE WHEN direction='DEBIT' THEN amount_cents ELSE -amount_cents END)
                FROM ledger_entries
                WHERE txn_id = ANY(%s::uuid[])
                  AND (account_id LIKE 'card_hold:%%' OR account_id LIKE 'merch_pending:%%')
                GROUP BY account_id
                """,
                (tids,),
            )
            balances = dict(cur.fetchall())
            assert balances[f"card_hold:{card_in}"] == 0
            assert balances[f"card_hold:{card_oo}"] == 0
            assert balances[f"merch_pending:{merch}"] == 0

        rep = run_reconciliation(conn, txn_ids=tids)
        assert rep["unbalanced_double_entry"] == 0
        assert rep["unreleased_holds"] == 0
        assert rep["amount_mismatches"] == 0
