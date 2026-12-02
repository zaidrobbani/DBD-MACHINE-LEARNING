"""Isi Model Registry MLflow lokal (service `model-registrar` di docker-compose).

MLflow server di docker-compose mulai dengan database kosong, padahal API butuh
`models:/dbd-forecaster/Production`. Skrip ini:
  1. Berhenti tanpa melakukan apa-apa kalau versi Production sudah ada
     (registry tersimpan di volume Postgres, jadi cukup sekali saat pertama).
  2. Kalau belum ada: jalankan stage pipeline yang sama dengan dvc.yaml
     (preprocess -> features -> train), lalu register + promote run terbaik
     dengan aturan yang sama seperti di CI (src/models/registry.py).
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from mlflow.tracking import MlflowClient

from src.models.registry import EXPERIMENT, MODEL_NAME, best_run, promote, register
from src.tracking import require_remote_tracking
from src.utils import load_config

STAGES = ["src.data.preprocess", "src.features.build_features", "src.models.train_model"]


def bootstrap_config() -> str:
    """Salinan config tanpa gate kesegaran data (validation.max_staleness_days).

    Gate itu untuk mendeteksi ingestion harian yang macet. Di sini dataset
    sengaja dipakai sesuai versi DVC yang di-pull, berapa pun umurnya;
    aturan validasi lain (rentang nilai, missing, duplikat) tetap berlaku.
    """
    cfg = load_config()
    cfg["validation"]["max_staleness_days"] = 10**6
    path = Path(tempfile.gettempdir()) / "config.bootstrap.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(path)


def production_exists(client: MlflowClient) -> bool:
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    return any(mv.current_stage == "Production" for mv in versions)


def main() -> None:
    require_remote_tracking()
    client = MlflowClient()

    if production_exists(client):
        print(f"[bootstrap] {MODEL_NAME} sudah punya versi Production di registry, tidak perlu training.")
        return

    raw = Path(load_config()["paths"]["raw_dataset"])
    if not raw.exists():
        raise SystemExit(f"[bootstrap] {raw} tidak ditemukan. Jalankan `dvc pull` di host sebelum `docker compose up`.")

    print(f"[bootstrap] Registry kosong, melatih {MODEL_NAME} dari {raw}")
    config_path = bootstrap_config()
    for module in STAGES:
        print(f"[bootstrap] >>> python -m {module}")
        subprocess.run([sys.executable, "-m", module, "--config", config_path], check=True)

    run = best_run(client, EXPERIMENT)
    mv = register(client, run)
    promote(client, mv.name, mv.version)


if __name__ == "__main__":
    main()
