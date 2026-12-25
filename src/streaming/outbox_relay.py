from __future__ import annotations

import argparse
import json
import time

import psycopg
from confluent_kafka import Producer

from src.common.config import settings
from src.streaming.delivery import DeliveryBatch


def make_producer() -> Producer:
    return Producer({
        "bootstrap.servers": settings.kafka_bootstrap_servers,
        "enable.idempotence": True,
        "acks": "all",
        "retries": 5,
        "linger.ms": 5,
    })


def relay_batch(conn: psycopg.Connection, producer: Producer, batch_size: int = 200) -> int:
    """Poll PENDING outbox rows with SKIP LOCKED, publish to Redpanda, and mark PUBLISHED."""
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT event_id, topic, partition_key, payload
                FROM outbox_events
                WHERE status = 'PENDING'
                ORDER BY created_at ASC
                LIMIT %s
                FOR UPDATE SKIP LOCKED
                """,
                (batch_size,),
            )
            rows = cur.fetchall()
            if not rows:
                return 0

            batch = DeliveryBatch(producer)
            delivered: list[str] = []
            for event_id, topic, partition_key, payload in rows:
                body = json.dumps(payload).encode("utf-8") if isinstance(payload, dict) else str(payload).encode("utf-8")
                batch.send(
                    topic=topic,
                    key=partition_key.encode("utf-8"),
                    value=body,
                    headers=[("event_id", str(event_id))],
                )
                delivered.append(str(event_id))

            batch.confirm(timeout=10.0)

            cur.execute(
                """
                UPDATE outbox_events
                SET status = 'PUBLISHED', published_at = NOW()
                WHERE event_id = ANY(%s::uuid[])
                """,
                (delivered,),
            )
            return len(delivered)


def run_relay(once: bool = False, poll_interval_s: float = 0.2) -> int:
    producer = make_producer()
    total = 0
    with psycopg.connect(settings.postgres_dsn) as conn:
        while True:
            n = relay_batch(conn, producer)
            total += n
            if n > 0:
                print(f"[outbox_relay] published {n} events (total={total})")
            if once and n == 0:
                break
            if n == 0:
                time.sleep(poll_interval_s)
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true", help="Drain pending outbox and exit")
    args = p.parse_args()
    run_relay(once=args.once)
