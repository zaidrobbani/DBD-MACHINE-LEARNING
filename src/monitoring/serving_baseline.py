"""Baseline untuk monitoring model serving (LK-11).

Menulis docker/model-serving/baseline.json yang di-bake ke image model-serving.
Isinya statistik referensi yang dipakai Grafana untuk mendeteksi data drift:
rata-rata dan standar deviasi fitur input serta target pada `reference_days`
hari terakhir data training (aturan yang sama dengan src/monitoring/check_drift.py),
plus metrik offline model dari run MLflow-nya.

Contoh:
  export MLFLOW_TRACKING_URI=http://localhost:5000
  python -m src.monitoring.serving_baseline
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from mlflow.tracking import MlflowClient

from src.utils import load_config

OUT = Path("docker/model-serving/baseline.json")
DRIFT_FEATURES = ["pv_today", "pv_mean_7", "precip_sum_7", "temp_mean_7", "humidity_mean_7"]
OFFLINE_METRICS = ["test_mae", "test_rmse", "baseline_mae", "cv_model_mae"]


def production_version(client: MlflowClient, name: str):
    versions = [mv for mv in client.search_model_versions(f"name='{name}'") if mv.current_stage == "Production"]
    if not versions:
        raise SystemExit(f"[baseline] {name} belum punya versi Production di registry.")
    return max(versions, key=lambda mv: int(mv.version))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-name", default="dbd-forecaster")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    client = MlflowClient()
    mv = production_version(client, args.model_name)
    run = client.get_run(mv.run_id)
    trained_until = pd.Timestamp(run.data.params["trained_until"])
    reference_days = cfg["monitoring"]["reference_days"]

    df = pd.read_csv(cfg["paths"]["processed_path"], parse_dates=["date"])
    ref = df[(df["date"] <= trained_until) & (df["date"] > trained_until - pd.Timedelta(days=reference_days))]
    ref = ref.dropna(subset=["target"])

    stats = lambda s: {"mean": round(float(s.mean()), 4), "std": round(float(s.std()), 4)}  # noqa: E731
    baseline = {
        "model": {
            "name": mv.name,
            "version": int(mv.version),
            "run_id": mv.run_id,
            "trained_until": str(trained_until.date()),
        },
        "reference": {
            "start": str(ref["date"].min().date()),
            "end": str(ref["date"].max().date()),
            "rows": int(len(ref)),
        },
        "zscore_threshold": cfg["monitoring"]["zscore_threshold"],
        "features": {f: stats(ref[f]) for f in DRIFT_FEATURES},
        "target": stats(ref["target"]),
        "offline_metrics": {k: round(run.data.metrics[k], 4) for k in OFFLINE_METRICS if k in run.data.metrics},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(baseline, indent=2) + "\n")
    print(f"[baseline] {mv.name} v{mv.version}, referensi {baseline['reference']} -> {OUT}")


if __name__ == "__main__":
    main()
