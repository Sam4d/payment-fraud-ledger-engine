from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_dsn: str = "postgresql://fraud_user:fraud_password@127.0.0.1:5433/fraud_engine"
    redis_url: str = "redis://127.0.0.1:6380/0"
    redis_socket_timeout_ms: int = 10

    kafka_bootstrap_servers: str = "localhost:19092"
    topic_authorized: str = "payments.authorized"
    topic_settled: str = "payments.settled"
    topic_chargebacks: str = "payments.chargebacks"
    topic_dlq: str = "payments.dlq"

    mlflow_tracking_uri: str = "http://localhost:5000"
    model_name: str = "payment_fraud_lgbm"
    model_alias: str = "champion"

    chargeback_fee_cents: int = 2500
    interchange_rate: float = 0.02
    false_decline_churn_cents: int = 800


settings = Settings()
