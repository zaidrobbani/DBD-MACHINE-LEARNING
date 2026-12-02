#!/usr/bin/env bash
# Bangun image serving dari model Production di MLflow Model Registry (LK-10).
#
# Image dibuat oleh `mlflow models build-docker`, jadi model ikut di-bake ke
# dalam image dan container tidak butuh akses ke tracking server saat jalan.
# Prasyarat: MLflow server compose sudah jalan (docker compose up -d) dan
# registry punya versi Production (diisi oleh service model-registrar).
#
# Pemakaian:
#   ./docker/build_serving_image.sh            # tag dbd-forecaster-serving:v1
#   ./docker/build_serving_image.sh v2         # tag lain, set SERVING_IMAGE di .env
set -euo pipefail

TAG="${1:-v1}"
IMAGE="dbd-forecaster-serving:${TAG}"
MODEL_URI="${MODEL_URI:-models:/dbd-forecaster/Production}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://localhost:${MLFLOW_PORT:-5000}}"
export MLFLOW_DISABLE_AGENT_HINT=1

echo "[build] ${MODEL_URI} dari ${MLFLOW_TRACKING_URI} -> ${IMAGE}"
mlflow models build-docker -m "${MODEL_URI}" -n "${IMAGE}"
docker image ls "${IMAGE%%:*}"
