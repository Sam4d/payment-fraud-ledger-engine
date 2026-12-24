FROM python:3.12-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY src/ ./src/
COPY artifacts/champion_bundle.joblib ./artifacts/champion_bundle.joblib

RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir .

EXPOSE 8020
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8020", "--workers", "4", "--loop", "uvloop", "--http", "httptools", "--no-access-log"]
