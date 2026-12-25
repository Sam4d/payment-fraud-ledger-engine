from confluent_kafka import Producer


class DeliveryBatch:
    """Count broker acknowledgments, since flush also drains failed messages."""

    def __init__(self, producer: Producer) -> None:
        self.producer = producer
        self.pending = 0
        self.errors = []

    def _on_delivery(self, error, message) -> None:
        self.pending -= 1
        if error is not None:
            self.errors.append(error)

    def send(self, topic: str, **kwargs) -> None:
        self.producer.produce(topic, on_delivery=self._on_delivery, **kwargs)
        self.pending += 1

    def confirm(self, timeout: float) -> None:
        remaining = self.producer.flush(timeout=timeout)
        if self.errors:
            raise RuntimeError(f"Broker delivery failed: {self.errors[0]}")
        if remaining or self.pending:
            raise RuntimeError(f"Broker delivery timed out with {self.pending} unconfirmed")
