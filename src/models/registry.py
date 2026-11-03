from mlflow.entities import Run
from mlflow.tracking import MlflowClient

def best_run(client: MlflowClient, experiment: str) -> Run:
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        raise SystemExit(f"[registry] Experiment '{experiment}' tidak ditemukan.")

    runs = client.search_runs(
        [exp.experiment_id],
        filter_string="metrics.skill_vs_baseline_mae > 0",
        order_by=["metrics.cv_model_mae ASC"],
        max_results=1
    )

    if not runs: 
        raise SystemExit(f"[registry] Tidak ada run yang memenuhi kriteria pada experiment '{experiment}'.")
    return runs[0]