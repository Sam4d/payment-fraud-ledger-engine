import hashlib
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DecisionAction(StrEnum):
    APPROVE = "APPROVE"
    CHALLENGE = "CHALLENGE"
    DECLINE = "DECLINE"


class ReasonCode(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    feature: str
    shap_value: float
    description: str


class AuthRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default="1.0")
    txn_id: UUID
    card_token: str = Field(min_length=4, max_length=64)
    merchant_id: str = Field(min_length=4, max_length=64)
    mcc: str = Field(pattern=r"^\d{4}$")
    amount_cents: int = Field(gt=0, le=100_000_000)
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    card_present: bool = False
    country_code: str = Field(default="US", pattern=r"^[A-Z]{2}$")
    event_ts_ms: int = Field(gt=0)


class ScoringDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: str = Field(default="1.0")
    txn_id: UUID
    decision: DecisionAction
    raw_score: float
    calibrated_prob: float = Field(ge=0.0, le=1.0)
    expected_loss_approve_cents: float
    expected_loss_decline_cents: float
    model_version: str
    reason_codes: list[ReasonCode]
    degraded_features: bool = False
    latency_ms: float


class AuthorizedEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: str = Field(default="1.0")
    event_id: UUID
    txn_id: UUID
    card_token: str
    merchant_id: str
    amount_cents: int = Field(gt=0)
    currency: str
    decision: DecisionAction
    calibrated_prob: float
    event_ts_ms: int


class SettlementEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default="1.0")
    event_id: UUID
    txn_id: UUID
    merchant_id: str
    settled_amount_cents: int = Field(gt=0)
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    settled_ts_ms: int = Field(gt=0)
    sequence_no: int = Field(default=1, ge=1)


class ChargebackEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default="1.0")
    chargeback_id: UUID
    txn_id: UUID
    reason_code: str
    amount_cents: int = Field(gt=0)
    chargeback_ts_ms: int = Field(gt=0)


def make_idempotency_key(
    txn_id: UUID | str,
    entry_type: str,
    direction: str,
    sequence_no: int = 1,
) -> str:
    raw = f"{txn_id}:{entry_type}:{direction}:{sequence_no}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
