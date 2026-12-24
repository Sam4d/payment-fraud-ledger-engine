from __future__ import annotations
from pathlib import Path
import numpy as np
import redis
import redis.asyncio as aioredis
from src.features.schema import build_feature_vector

LUA_SCRIPT_PATH = Path(__file__).parent / "lua" / "velocity.lua"

class RedisVelocityStore:
    def __init__(self, redis_url: str, key_prefix: str = "vel") -> None:
        self.client = redis.Redis.from_url(redis_url, decode_responses=False)
        self.key_prefix = key_prefix
        self._lua_sha = self.client.script_load(LUA_SCRIPT_PATH.read_text(encoding="utf-8"))

    def fetch_and_update(
        self, txn_id: str, card_token: str, merchant_id: str, mcc: str,
        country_code: str, card_present: bool, amount_cents: int, event_ts_ms: int,
    ) -> np.ndarray:
        card_key = f"{self.key_prefix}:card:{card_token}"
        merch_key = f"{self.key_prefix}:merch:{merchant_id}"
        pipe = self.client.pipeline(transaction=False)
        pipe.evalsha(self._lua_sha, 1, card_key, event_ts_ms, txn_id, amount_cents, merchant_id)
        pipe.evalsha(self._lua_sha, 1, merch_key, event_ts_ms, txn_id, amount_cents, card_token)
        card_res, merch_res = pipe.execute()
        return build_feature_vector(
            amount_cents=amount_cents, card_present=card_present, mcc=mcc,
            country_code=country_code, event_ts_ms=event_ts_ms,
            card_vel=tuple(int(v) for v in card_res),
            merch_vel=tuple(int(v) for v in merch_res),
        )

class AsyncRedisVelocityStore:
    def __init__(self, redis_url: str, socket_timeout_ms: int = 10, key_prefix: str = "vel") -> None:
        timeout_s = socket_timeout_ms / 1000.0
        self.client = aioredis.Redis.from_url(
            redis_url, decode_responses=False,
            socket_timeout=timeout_s, socket_connect_timeout=1.0, max_connections=128,
        )
        self.key_prefix = key_prefix
        self._lua_sha: str | None = None

    async def initialize(self) -> None:
        self._lua_sha = await self.client.script_load(LUA_SCRIPT_PATH.read_text(encoding="utf-8"))

    async def close(self) -> None:
        await self.client.aclose()

    async def fetch_and_update(
        self, txn_id: str, card_token: str, merchant_id: str, mcc: str,
        country_code: str, card_present: bool, amount_cents: int, event_ts_ms: int,
    ) -> np.ndarray:
        if self._lua_sha is None:
            await self.initialize()
        card_key = f"{self.key_prefix}:card:{card_token}"
        merch_key = f"{self.key_prefix}:merch:{merchant_id}"
        async with self.client.pipeline(transaction=False) as pipe:
            pipe.evalsha(self._lua_sha, 1, card_key, event_ts_ms, txn_id, amount_cents, merchant_id)
            pipe.evalsha(self._lua_sha, 1, merch_key, event_ts_ms, txn_id, amount_cents, card_token)
            card_res, merch_res = await pipe.execute()
        return build_feature_vector(
            amount_cents=amount_cents, card_present=card_present, mcc=mcc,
            country_code=country_code, event_ts_ms=event_ts_ms,
            card_vel=tuple(int(v) for v in card_res),
            merch_vel=tuple(int(v) for v in merch_res),
        )
