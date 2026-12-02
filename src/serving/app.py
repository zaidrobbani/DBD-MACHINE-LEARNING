"""API inferensi dbd-forecaster (service `api` di docker-compose.yml).

Model tidak di-bake ke image. Saat start, API menarik versi Production dari
Model Registry di MLflow tracking server (env MLFLOW_TRACKING_URI, di compose
http://mlflow-server:5000). File model diunduh lewat proxy artefak server
(--serve-artifacts), jadi API tidak butuh akses langsung ke volume artefak.
"""

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

MODEL_NAME = os.environ.get("MODEL_NAME", "dbd-forecaster")
MODEL_STAGE = os.environ.get("MODEL_STAGE", "Production")
LOAD_RETRIES = int(os.environ.get("MODEL_LOAD_RETRIES", "10"))

_state: dict = {}


def load_model() -> None:
    client = MlflowClient()
    versions = [mv for mv in client.search_model_versions(f"name='{MODEL_NAME}'")
                if mv.current_stage == MODEL_STAGE]
    if not versions:
        raise RuntimeError(f"Belum ada versi {MODEL_STAGE} untuk model '{MODEL_NAME}' di registry.")
    mv = max(versions, key=lambda v: int(v.version))

    uri = f"models:/{MODEL_NAME}/{mv.version}"
    model = mlflow.pyfunc.load_model(uri)
    _state.update(
        model=model,
        features=model.metadata.get_input_schema().input_names(),
        info={
            "model_name": MODEL_NAME,
            "version": int(mv.version),
            "stage": MODEL_STAGE,
            "model_uri": uri,
            "run_id": mv.run_id,
            "source": mv.source,
            "tracking_uri": mlflow.get_tracking_uri(),
            "loaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    print(f"[api] Model {MODEL_NAME} v{mv.version} ({MODEL_STAGE}, run {mv.run_id[:8]}) "
          f"dimuat dari {mlflow.get_tracking_uri()}", flush=True)


def load_model_with_retry() -> None:
    for attempt in range(1, LOAD_RETRIES + 1):
        try:
            return load_model()
        except Exception as exc:  # server belum siap / registry masih kosong
            if attempt == LOAD_RETRIES:
                raise
            print(f"[api] Gagal memuat model (percobaan {attempt}/{LOAD_RETRIES}): {exc}", flush=True)
            time.sleep(3)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model_with_retry()
    yield


app = FastAPI(title="DBD Forecaster API", version="1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    instances: list[dict[str, int | float]] = Field(
        ..., min_length=1, description="Satu dict fitur per baris (lihat GET /model untuk daftar fitur)"
    )


@app.get("/")
def root():
    return {"service": "dbd-forecaster-api", "endpoints": ["/health", "/model", "/predict", "/reload", "/docs"]}


@app.get("/health")
def health():
    if "model" not in _state:
        raise HTTPException(503, "Model belum dimuat")
    return {"status": "ok", "model_version": _state["info"]["version"]}


@app.get("/model")
def model_info():
    return {**_state["info"], "n_features": len(_state["features"]), "features": _state["features"]}


@app.post("/predict")
def predict(req: PredictRequest):
    df = pd.DataFrame(req.instances)
    missing = [c for c in _state["features"] if c not in df.columns]
    if missing:
        raise HTTPException(422, f"Fitur tidak lengkap: {missing}")
    try:
        pred = _state["model"].predict(df[_state["features"]])
    except Exception as exc:
        raise HTTPException(422, f"Input ditolak model: {exc}")
    return {
        "model_name": MODEL_NAME,
        "model_version": _state["info"]["version"],
        "target": "rata-rata page_views per hari, 7 hari ke depan",
        "predictions": [round(float(p), 2) for p in np.ravel(pred)],
    }


@app.post("/reload")
def reload_model():
    """Tarik ulang versi Production terbaru (misal setelah promote model baru)."""
    load_model()
    return _state["info"]
