FROM ghcr.io/astral-sh/uv:0.12.0 AS uv

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    MODEL_SOURCE=mlflow \
    MLFLOW_TRACKING_URI=http://mlflow:5000 \
    MODEL_ARTIFACT_PATH=/app/artifacts/models/baseline-v1.joblib \
    MODEL_METADATA_PATH=/app/artifacts/models/baseline-v1.metadata.json

COPY --from=uv /uv /uvx /bin/

WORKDIR /app

RUN groupadd --system app && useradd --system --gid app --create-home app
RUN chown app:app /app

USER app

COPY --chown=app:app pyproject.toml uv.lock README.md ./
COPY --chown=app:app src ./src
RUN uv sync --frozen --no-dev --group tracking --no-editable

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=2)"]

CMD ["uvicorn", "maintenance_prediction.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "5", "--timeout-graceful-shutdown", "20"]
