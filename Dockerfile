# Image model dbd-forecaster. Dipakai dua service di docker-compose.yml:
#   - api             : FastAPI inferensi (CMD default di bawah)
#   - model-registrar : job sekali jalan yang mengisi Model Registry
# Model TIDAK di-copy ke image; API menariknya dari MLflow tracking server.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY config ./config
COPY src ./src

# Folder output pipeline dibuat di sini agar bisa ditulis user non-root
# (data/raw di-mount read-only dari host oleh model-registrar).
RUN mkdir -p data/raw data/interim data/processed data/validation models \
    && useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
