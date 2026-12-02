# MLflow tracking server + Model Registry (service `mlflow-server`).
# Versi server disamakan dengan klien mlflow-skinny di requirements.txt.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN pip install mlflow==3.17.0 psycopg2-binary==2.9.10

EXPOSE 5000
