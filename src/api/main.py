from __future__ import annotations
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import asyncpg
import orjson
from fastapi import FastAPI, Response
from fastapi.responses import ORJSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from src.api.model_loader import FraudModelEngine
from src.common.config import settings
from src.common.schemas import AuthRequest, AuthorizedEvent, ScoringDecision
from src.features.online_redis import AsyncRedisVelocityStore
from src.features.schema import build_feature_vector

SCORING_LATENCY = Histogram(
    "scoring_latency_seconds",
    "End-to-end /v1/score latency in seconds",
    buckets=(0.005, 0.010, 0.015, 0.020, 0.030, 0.038, 0.050, 0.100, 0.250),
)
DECISIONS_TOTAL = Counter("decisions_total", "Total scoring decisions", ["action"])
REDIS_FALLBACKS = Counter("redis_fallback_total", "Redis timeouts degraded to NaN/zero defaults")

ZERO_VEL = (0, 0, 0, 0, 0, 0, 0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = FraudModelEngine(Path("artifacts/champion_bundle.joblib"))
    app.state.redis = AsyncRedisVelocityStore(
        settings.redis_url, socket_timeout_ms=settings.redis_socket_timeout_ms
    )
    await app.state.redis.initialize()
    app.state.pg_pool = await asyncpg.create_pool(
        dsn=settings.postgres_dsn, min_size=4, max_size=24
    )
    yield
    await app.state.pg_pool.close()
    await app.state.redis.close()


app = FastAPI(
    title="Real-Time Payment Fraud Scoring & Ledger Engine",
    version="1.0.0",
    default_response_class=ORJSONResponse,
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "model_version": app.state.model.model_version}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/score", response_model=ScoringDecision)
async def score_transaction(req: AuthRequest) -> ScoringDecision:
    t0 = time.perf_counter()
    degraded = False

    # 1. Atomic sliding-window velocity fetch + update in Redis
    try:
        x_vec = await app.state.redis.fetch_and_update(
            txn_id=str(req.txn_id),
            card_token=req.card_token,
            merchant_id=req.merchant_id,
            mcc=req.mcc,
            country_code=req.country_code,
            card_present=req.card_present,
            amount_cents=req.amount_cents,
            event_ts_ms=req.event_ts_ms,
        )
    except Exception:
        degraded = True
        REDIS_FALLBACKS.inc()
        x_vec = build_feature_vector(
            req.amount_cents, req.card_present, req.mcc, req.country_code,
            req.event_ts_ms, ZERO_VEL, ZERO_VEL,
        )

    # 2. Calibrated LightGBM + Expected Monetary Loss + TreeSHAP reason codes
    action, raw_score, cal_prob, el_app, el_dec, reasons = app.state.model.score(
        x_vec, req.amount_cents
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Single ACID Postgres transaction: authorizations + transactional outbox
    event_id = uuid.uuid4()
    outbox_payload = AuthorizedEvent(
        event_id=event_id,
        txn_id=req.txn_id,
        card_token=req.card_token,
        merchant_id=req.merchant_id,
        amount_cents=req.amount_cents,
        currency=req.currency,
        decision=action,
        calibrated_prob=cal_prob,
        event_ts_ms=req.event_ts_ms,
    )
    reasons_json = orjson.dumps([r.model_dump() for r in reasons]).decode("utf-8")
    outbox_json = outbox_payload.model_dump_json()

    async with app.state.pg_pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                """
                INSERT INTO authorizations (
                    txn_id, card_token, merchant_id, mcc, amount_cents, currency,
                    event_ts_ms, decision, raw_score, calibrated_prob,
                    expected_loss_cents, model_version, reason_codes,
                    degraded_features, latency_ms
                ) VALUES (
                    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13::jsonb, $14, $15
                ) ON CONFLICT (txn_id) DO NOTHING
                """,
                req.txn_id, req.card_token, req.merchant_id, req.mcc, req.amount_cents,
                req.currency, req.event_ts_ms, action.value, raw_score, cal_prob,
                min(el_app, el_dec), app.state.model.model_version, reasons_json,
                degraded, elapsed_ms,
            )
            await conn.execute(
                """
                INSERT INTO outbox_events (
                    event_id, aggregate_id, topic, partition_key, payload
                ) VALUES ($1, $2, $3, $4, $5::jsonb)
                """,
                event_id, req.txn_id, settings.topic_authorized, req.card_token, outbox_json,
            )

    total_ms = (time.perf_counter() - t0) * 1000.0
    SCORING_LATENCY.observe(total_ms / 1000.0)
    DECISIONS_TOTAL.labels(action=action.value).inc()

    return ScoringDecision(
        txn_id=req.txn_id,
        decision=action,
        raw_score=round(raw_score, 6),
        calibrated_prob=round(cal_prob, 6),
        expected_loss_approve_cents=round(el_app, 2),
        expected_loss_decline_cents=round(el_dec, 2),
        model_version=app.state.model.model_version,
        reason_codes=reasons,
        degraded_features=degraded,
        latency_ms=round(total_ms, 2),
    )
