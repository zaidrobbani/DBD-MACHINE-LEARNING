# Image model-serving dengan endpoint /metrics (LK-11).
#
# Base-nya image hasil `mlflow models build-docker` dari LK-10
# (docker/build_serving_image.sh), jadi model Production dan environment
# Python-nya sama persis. Yang ditambahkan hanya prometheus_client,
# serving_metrics.py, dan baseline.json (statistik referensi untuk drift).
ARG BASE_IMAGE=dbd-forecaster-serving:v1
FROM ${BASE_IMAGE}

RUN bash -c "source /opt/activate && pip install --no-cache-dir prometheus-client==0.21.1"

COPY serving_metrics.py /opt/mlflow/serving_metrics.py
COPY baseline.json /opt/ml/baseline.json

ENV __pyfunc_model_path__=/opt/ml/model \
    BASELINE_PATH=/opt/ml/baseline.json \
    MLFLOW_MODELS_WORKERS=1

EXPOSE 8080

# Entrypoint MLflow (nginx + uvicorn mlflow.pyfunc.scoring_server.app) diganti
# uvicorn langsung di port 8080 dengan app dari serving_metrics.py. Satu worker
# per container supaya metrik prometheus_client tidak terpecah antar proses;
# skala dilakukan lewat jumlah replika.
ENTRYPOINT ["bash", "-c", "source /opt/activate && exec uvicorn --host 0.0.0.0 --port 8080 --workers ${MLFLOW_MODELS_WORKERS} --app-dir /opt/mlflow serving_metrics:app"]
