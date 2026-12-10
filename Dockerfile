# Deployment image (used by Render). Training uses Dockerfile.train instead.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    ARTIFACT_DIR=/app/artifacts \
    DATABASE_URL=sqlite:////tmp/fraud.db

# libgomp1 is required by XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY artifacts ./artifacts

# Render provides $PORT (default 10000); fall back to 10000 if it is missing.
CMD ["sh", "-c", "uvicorn fraud.api:app --host 0.0.0.0 --port ${PORT:-10000}"]
