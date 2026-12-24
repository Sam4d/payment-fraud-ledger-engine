from __future__ import annotations
import random
import time
import uuid
from locust import FastHttpUser, constant_throughput, task

CARDS = [f"load_card_{i:05d}" for i in range(5000)]
MERCHS = [f"load_merch_{i:04d}" for i in range(500)]
MCCS = ["5411", "5812", "5541", "5311", "5732", "5816", "6051"]
COUNTRIES = ["US", "US", "US", "US", "CA", "GB", "NG"]


class FraudScoringUser(FastHttpUser):
    # 50 users * 10 req/s = 500 req/s sustained target
    wait_time = constant_throughput(10)

    @task
    def score_payment(self) -> None:
        payload = {
            "txn_id": str(uuid.uuid4()),
            "card_token": random.choice(CARDS),
            "merchant_id": random.choice(MERCHS),
            "mcc": random.choice(MCCS),
            "amount_cents": random.randint(200, 45_000),
            "currency": "USD",
            "card_present": random.random() < 0.6,
            "country_code": random.choice(COUNTRIES),
            "event_ts_ms": int(time.time() * 1000),
        }
        self.client.post("/v1/score", json=payload, name="/v1/score")
