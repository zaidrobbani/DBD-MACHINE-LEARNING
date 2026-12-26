"""Scoring server MLflow + endpoint /metrics untuk Prometheus (LK-11).

Aplikasi scoring dibuat oleh fungsi MLflow yang sama dengan image LK-10
(mlflow.pyfunc.scoring_server.init), jadi /ping, /version, dan /invocations
tidak berubah. Modul ini hanya menambahkan:

- middleware yang mencatat jumlah request dan latensi per endpoint
- pembungkus model.predict yang mencatat nilai prediksi dan fitur input
- GET /metrics dalam format teks Prometheus

Metrik proses (process_cpu_seconds_total, process_resident_memory_bytes)
ikut otomatis dari prometheus_client.
"""

import json
import os
import time

import numpy as np
import pandas as pd
from mlflow.pyfunc import scoring_server
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, Summary, generate_latest
from starlette.requests import Request
from starlette.responses import Response

MODEL_PATH = os.environ.get(scoring_server._SERVER_MODEL_PATH, "/opt/ml/model")
BASELINE_PATH = os.environ.get("BASELINE_PATH", "/opt/ml/baseline.json")
KNOWN_PATHS = {"/invocations", "/ping", "/health", "/version", "/metrics"}

with open(BASELINE_PATH) as f:
    BASELINE = json.load(f)

REQUESTS = Counter(
    "dbd_http_requests_total", "Jumlah request HTTP ke scoring server", ["handler", "method", "status"]
)
LATENCY = Histogram(
    "dbd_http_request_duration_seconds", "Latensi request HTTP (detik), diukur di dalam container",
    ["handler"], buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5, 5.0),
)
PREDICTION = Histogram(
    "dbd_prediction_value", "Prediksi model: rata-rata page_views per hari 7 hari ke depan",
    buckets=(0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60),
)
FEATURE = Summary("dbd_input_feature", "Nilai fitur input yang diterima model", ["feature"])
BASE_FEATURE_MEAN = Gauge("dbd_baseline_feature_mean", "Rata-rata fitur pada data referensi training", ["feature"])
BASE_FEATURE_STD = Gauge("dbd_baseline_feature_std", "Standar deviasi fitur pada data referensi training", ["feature"])
BASE_TARGET = Gauge("dbd_baseline_target", "Statistik target pada data referensi training", ["stat"])
DRIFT_THRESHOLD = Gauge("dbd_drift_zscore_threshold", "Ambang |z-score| data drift (config monitoring)")
OFFLINE_METRIC = Gauge("dbd_model_offline_metric", "Metrik evaluasi offline model dari run MLflow", ["metric"])
MODEL_INFO = Gauge("dbd_model_info", "Model yang dilayani container ini", ["model", "version", "run_id", "trained_until"])

for name, s in BASELINE["features"].items():
    BASE_FEATURE_MEAN.labels(name).set(s["mean"])
    BASE_FEATURE_STD.labels(name).set(s["std"])
for stat, value in BASELINE["target"].items():
    BASE_TARGET.labels(stat).set(value)
for metric, value in BASELINE["offline_metrics"].items():
    OFFLINE_METRIC.labels(metric).set(value)
DRIFT_THRESHOLD.set(BASELINE["zscore_threshold"])
m = BASELINE["model"]
MODEL_INFO.labels(m["name"], str(m["version"]), m["run_id"], m["trained_until"]).set(1)


def record(data, predictions) -> None:
    if isinstance(data, pd.DataFrame):
        for feature in BASELINE["features"]:
            if feature in data.columns:
                for value in data[feature].astype(float):
                    FEATURE.labels(feature).observe(value)
    for value in np.ravel(np.asarray(predictions, dtype=float)):
        PREDICTION.observe(value)


model = scoring_server.load_model_with_mlflow_config(MODEL_PATH)
_predict = model.predict


def predict(data, params=None):
    predictions = _predict(data, params=params)
    record(data, predictions)
    return predictions


model.predict = predict
app = scoring_server.init(model)


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    handler = request.url.path if request.url.path in KNOWN_PATHS else "other"
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        if handler != "/metrics":
            LATENCY.labels(handler).observe(time.perf_counter() - start)
        REQUESTS.labels(handler, request.method, str(status)).inc()


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
