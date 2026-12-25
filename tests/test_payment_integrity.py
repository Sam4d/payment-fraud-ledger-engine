from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from src.api.main import _decision_from_existing_row
from src.common.config import settings
from src.common.schemas import AuthRequest, ChargebackEvent
from src.ml.expected_loss import EMLConfig
from src.streaming import consumers
from src.streaming.outbox_relay import relay_batch


class Broker:
    def __init__(self, outcome):
        self.outcome = outcome
        self.callbacks = []

    def produce(self, topic, on_delivery, **kwargs):
        self.callbacks.append(on_delivery)

    def flush(self, timeout):
        if self.outcome == "timeout":
            return len(self.callbacks)
        for index, callback in enumerate(self.callbacks):
            error = "rejected" if self.outcome == "error" and index == 0 else None
            callback(error, None)
        return 0


@pytest.mark.parametrize("outcome", ["success", "error", "timeout"])
def test_relay_requires_every_ack(outcome):
    conn = MagicMock()
    cur = conn.cursor.return_value.__enter__.return_value
    cur.fetchall.return_value = [(uuid4(), "payments", "card", {}) for _ in range(2)]
    if outcome == "success":
        assert relay_batch(conn, Broker(outcome)) == 2
        assert "UPDATE outbox_events" in cur.execute.call_args.args[0]
    else:
        with pytest.raises(RuntimeError, match="Broker delivery"):
            relay_batch(conn, Broker(outcome))
        assert cur.execute.call_count == 1


@pytest.mark.parametrize("outcome", ["success", "error", "timeout"])
def test_dlq_requires_ack_before_commit(monkeypatch, outcome):
    consumer = MagicMock()
    message = consumer.poll.return_value
    message.error.return_value = None
    message.topic.return_value = settings.topic_settled
    message.partition.return_value = 1
    message.offset.return_value = 42
    message.value.return_value = None
    monkeypatch.setattr(consumers, "Consumer", lambda config: consumer)
    monkeypatch.setattr(consumers, "Producer", lambda config: Broker(outcome))
    monkeypatch.setattr(consumers.psycopg, "connect", MagicMock())
    if outcome == "success":
        assert consumers.consume_until_idle(max_messages=1)["dlq"] == 1
        consumer.commit.assert_called_once_with(message=message, asynchronous=False)
    else:
        with pytest.raises(RuntimeError, match="Broker delivery"):
            consumers.consume_until_idle(max_messages=1)
        consumer.commit.assert_not_called()


def test_chargeback_uses_authorization_currency():
    conn = MagicMock()
    cur = conn.cursor.return_value.__enter__.return_value
    cur.fetchone.return_value = ("EUR",)
    cur.rowcount = 1
    event = ChargebackEvent(
        txn_id=uuid4(),
        chargeback_id=uuid4(),
        amount_cents=2000,
        chargeback_ts_ms=1000,
        reason_code="fraud",
    )
    assert (
        consumers.process_message(
            conn, settings.topic_chargebacks, event.model_dump_json().encode()
        )
        == 2
    )
    assert "SELECT currency" in cur.execute.call_args_list[0].args[0]
    assert [call.args[1][6] for call in cur.execute.call_args_list[-2:]] == [
        "EUR",
        "EUR",
    ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("amount_cents", 1),
        ("currency", "EUR"),
        ("card_token", "card_2"),
        ("merchant_id", "merchant_2"),
        ("mcc", "6051"),
    ],
)
def test_conflicting_retry(field, value):
    req = AuthRequest(
        txn_id=uuid4(),
        card_token="card_1",
        merchant_id="merchant_1",
        amount_cents=10000,
        mcc="5411",
        event_ts_ms=1000,
    )
    row = dict(
        req.model_dump(),
        decision="CHALLENGE",
        raw_score=0.1,
        calibrated_prob=0.07,
        reason_codes=[],
        model_version="v1",
        degraded_features=False,
    )
    replay = _decision_from_existing_row(row, req, EMLConfig(), 1)
    assert replay.expected_loss_approve_cents == 875
    with pytest.raises(HTTPException) as exc:
        _decision_from_existing_row(
            row, req.model_copy(update={field: value}), EMLConfig(), 1
        )
    assert exc.value.status_code == 409
