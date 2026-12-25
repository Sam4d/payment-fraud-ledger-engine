from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import asyncpg
import orjson
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import ORJSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from src.api.model_loader import FraudModelEngine
from src.common.config import settings
from src.common.schemas import (
    AuthorizedEvent,
    AuthRequest,
    DecisionAction,
    ReasonCode,
    ScoringDecision,
)
from src.features.online_redis import AsyncRedisVelocityStore
from src.features.schema import build_feature_vector
from src.ml.expected_loss import decide_transaction

SCORING_LATENCY = Histogram(
    "scoring_latency_seconds",
    "End-to-end /v1/score latency in seconds",
    buckets=(0.005, 0.010, 0.015, 0.020, 0.030, 0.038, 0.050, 0.100, 0.250),
)
DECISIONS_TOTAL = Counter("decisions_total", "Total scoring decisions", ["action"])
REDIS_FALLBACKS = Counter("redis_fallback_total", "Redis timeouts degraded to zero defaults")

_LOOKUP_AUTHORIZATION = """
SELECT card_token, merchant_id, mcc, amount_cents, currency, decision, raw_score, calibrated_prob, model_version,
       reason_codes, degraded_features
FROM authorizations
WHERE txn_id = $1
"""

ZERO_VEL = (0, 0, 0, 0, 0, 0, 0)


def _clamp_wall_clock_ms(event_ts_ms: int, server_now_ms: int) -> int:
    if event_ts_ms > server_now_ms + 5_000 or event_ts_ms < server_now_ms - 86_400_000:
        return server_now_ms
    return event_ts_ms


def _decision_from_existing_row(
    row: asyncpg.Record,
    req: AuthRequest,
    eml_cfg,
    elapsed_ms: float,
) -> ScoringDecision:
    for field in ("card_token", "merchant_id", "mcc", "amount_cents", "currency"):
        if row[field] != getattr(req, field):
            raise HTTPException(status_code=409, detail="txn_id already used for a different payment")
    cal_prob = float(row["calibrated_prob"])
    _, el_app, el_dec = decide_transaction(cal_prob, row["amount_cents"], eml_cfg)
    raw_rc = row["reason_codes"]
    rc_items = orjson.loads(raw_rc) if isinstance(raw_rc, (str, bytes)) else raw_rc
    reasons = [ReasonCode.model_validate(r) for r in rc_items]
    return ScoringDecision(
        txn_id=req.txn_id,
        decision=DecisionAction(row["decision"]),
        raw_score=round(float(row["raw_score"]), 6),
        calibrated_prob=round(cal_prob, 6),
        expected_loss_approve_cents=round(el_app, 2),
        expected_loss_decline_cents=round(el_dec, 2),
        model_version=str(row["model_version"]),
        reason_codes=reasons,
        degraded_features=bool(row["degraded_features"]),
        latency_ms=round(elapsed_ms, 2),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = FraudModelEngine(Path("artifacts/champion_bundle.joblib"))
    app.state.redis = AsyncRedisVelocityStore(
        settings.redis_url,
        socket_timeout_ms=settings.redis_socket_timeout_ms,
        enforce_wall_clock=True,
    )
    await app.state.redis.initialize()
    app.state.pg_pool = await asyncpg.create_pool(
        dsn=settings.postgres_dsn, min_size=4, max_size=24
    )
    async with app.state.pg_pool.acquire() as conn:
        await conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS uq_outbox_aggregate_topic
            ON outbox_events (aggregate_id, topic)
            """
        )
    yield
    await app.state.pg_pool.close()
    await app.state.redis.close()


app = FastAPI(
    title="Real-Time Payment Fraud Scoring & Ledger Engine",
    version="1.1.0",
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

    # 0. Idempotency fast-path: do not mutate Redis velocity or re-queue outbox on retries
    existing = await app.state.pg_pool.fetchrow(
        _LOOKUP_AUTHORIZATION,
        req.txn_id,
    )
    if existing is not None:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return _decision_from_existing_row(
            existing, req, app.state.model.eml_cfg, elapsed_ms
        )

    server_now_ms = int(time.time() * 1000)
    effective_ts_ms = _clamp_wall_clock_ms(req.event_ts_ms, server_now_ms)
    degraded = False

    # 1. Atomic sliding-window velocity fetch + update in Redis (wall-clock clamped)
    try:
        x_vec = await app.state.redis.fetch_and_update(
            txn_id=str(req.txn_id),
            card_token=req.card_token,
            merchant_id=req.merchant_id,
            mcc=req.mcc,
            country_code=req.country_code,
            card_present=req.card_present,
            amount_cents=req.amount_cents,
            event_ts_ms=effective_ts_ms,
        )
    except Exception:
        degraded = True
        REDIS_FALLBACKS.inc()
        x_vec = build_feature_vector(
            req.amount_cents,
            req.card_present,
            req.mcc,
            req.country_code,
            effective_ts_ms,
            ZERO_VEL,
            ZERO_VEL,
        )

    # 2. Calibrated LightGBM + Expected Monetary Loss + TreeSHAP reason codes
    action, raw_score, cal_prob, el_app, el_dec, reasons = app.state.model.score(
        x_vec, req.amount_cents
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Single ACID Postgres transaction: insert outbox ONLY if authorization inserted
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
        event_ts_ms=effective_ts_ms,
    )
    reasons_json = orjson.dumps([r.model_dump() for r in reasons]).decode("utf-8")
    outbox_json = outbox_payload.model_dump_json()

    async with app.state.pg_pool.acquire() as conn:
        async with conn.transaction():
            inserted_id = await conn.fetchval(
                """
                INSERT INTO authorizations (
                    txn_id, card_token, merchant_id, mcc, amount_cents, currency,
                    event_ts_ms, decision, raw_score, calibrated_prob,
                    expected_loss_cents, model_version, reason_codes,
                    degraded_features, latency_ms
                ) VALUES (
                    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13::jsonb, $14, $15
                ) ON CONFLICT (txn_id) DO NOTHING
                RETURNING txn_id
                """,
                req.txn_id,
                req.card_token,
                req.merchant_id,
                req.mcc,
                req.amount_cents,
                req.currency,
                effective_ts_ms,
                action.value,
                raw_score,
                cal_prob,
                min(el_app, el_dec),
                app.state.model.model_version,
                reasons_json,
                degraded,
                elapsed_ms,
            )
            if inserted_id is not None:
                await conn.execute(
                    """
                    INSERT INTO outbox_events (
                        event_id, aggregate_id, topic, partition_key, payload
                    ) VALUES ($1, $2, $3, $4, $5::jsonb)
                    ON CONFLICT (aggregate_id, topic) DO NOTHING
                    """,
                    event_id,
                    req.txn_id,
                    settings.topic_authorized,
                    req.card_token,
                    outbox_json,
                )
            else:
                winner = await conn.fetchrow(
                    _LOOKUP_AUTHORIZATION,
                    req.txn_id,
                )

    total_ms = (time.perf_counter() - t0) * 1000.0
    if inserted_id is None and winner is not None:
        return _decision_from_existing_row(
            winner, req, app.state.model.eml_cfg, total_ms
        )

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
