from __future__ import annotations
import uuid
from pathlib import Path
import numpy as np, pandas as pd, pytest
from src.common.config import settings
from src.features.offline_asof import compute_offline_features
from src.features.online_redis import RedisVelocityStore
from src.features.schema import FEATURE_COLUMNS

@pytest.fixture
def isolated_redis_store() -> RedisVelocityStore:
    prefix = f"test_parity_{uuid.uuid4().hex[:8]}"
    # Replay historical events on the same timeline as DuckDB. Live scoring
    # keeps the wall-clock guard against stale and future client timestamps.
    store = RedisVelocityStore(settings.redis_url, key_prefix=prefix, enforce_wall_clock=False)
    yield store
    keys = list(store.client.scan_iter(f"{prefix}:*"))
    if keys:
        store.client.delete(*keys)

def test_edge_cases_exact_parity(isolated_redis_store: RedisVelocityStore) -> None:
    base_ts = 1_780_000_000_000
    rows = [
        {"txn_id": "t1", "card_token": "c1", "merchant_id": "m1", "mcc": "5411", "country_code": "US", "card_present": True, "amount_cents": 1000, "event_ts_ms": base_ts},
        {"txn_id": "t2", "card_token": "c1", "merchant_id": "m1", "mcc": "5411", "country_code": "US", "card_present": False, "amount_cents": 2000, "event_ts_ms": base_ts},
        {"txn_id": "t3", "card_token": "c1", "merchant_id": "m2", "mcc": "5816", "country_code": "GB", "card_present": False, "amount_cents": 5000, "event_ts_ms": base_ts + 60_000},
        {"txn_id": "t4", "card_token": "c1", "merchant_id": "m2", "mcc": "5816", "country_code": "US", "card_present": False, "amount_cents": 3000, "event_ts_ms": base_ts + 60_001},
        {"txn_id": "t5", "card_token": "c1", "merchant_id": "m3", "mcc": "6051", "country_code": "NG", "card_present": False, "amount_cents": 9000, "event_ts_ms": base_ts + 86_400_001},
    ]
    for r in rows:
        r.update({"is_fraud": 0, "fraud_archetype": "none", "chargeback_ts_ms": pd.NA, "day_index": 0})
    offline = compute_offline_features(pd.DataFrame(rows))
    online = np.vstack([
        isolated_redis_store.fetch_and_update(
            r.txn_id, r.card_token, r.merchant_id, r.mcc, r.country_code,
            bool(r.card_present), int(r.amount_cents), int(r.event_ts_ms),
        ) for r in offline.itertuples(index=False)
    ])
    assert float(np.max(np.abs(online - offline[FEATURE_COLUMNS].to_numpy(np.float64)))) < 1e-6

def test_10k_chronological_replay_parity(isolated_redis_store: RedisVelocityStore) -> None:
    sample_df = pd.read_parquet(Path("data/transactions_90d.parquet")).iloc[:10_000].copy()
    offline = compute_offline_features(sample_df)
    online = np.vstack([
        isolated_redis_store.fetch_and_update(
            r.txn_id, r.card_token, r.merchant_id, r.mcc, r.country_code,
            bool(r.card_present), int(r.amount_cents), int(r.event_ts_ms),
        ) for r in offline.itertuples(index=False)
    ])
    assert float(np.max(np.abs(online - offline[FEATURE_COLUMNS].to_numpy(np.float64)))) < 1e-6
