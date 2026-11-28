"""Airflow DAG: retail sales forecasting pipeline (dual orchestration: Airflow + Kubeflow).

    fetch_raw_data -> ingest -> validate -> choose_orchestrator
                                              |-- "kubeflow" (default) --> trigger_kubeflow
                                              |       Kubeflow runs: features -> train -> evaluate -> register
                                              '-- "local" --> preprocess -> feature_store -> train -> evaluate -> report

* Airflow = scheduling, data ingestion + validation, retries, logs, UI.
  Kubeflow = the ML workflow graph (each step a pod on Kubernetes).
  The "local" branch runs the same ML steps inside Airflow (useful when the cluster is off).
* Ingest/validate/local steps run ONE stage of our DVC pipeline each (`dvc repro --single-item`):
  DVC knows WHAT changed and records versions in dvc.lock; unchanged stages are skipped.
* validate / evaluate exit with code 1 on bad data / a model that fails the quality gate
  -> later tasks are not run (nothing gets registered).
* Trigger "with config": {"orchestrator": "kubeflow" | "local", "force": true | false}
"""

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

PROJECT_DIR = os.environ.get("PROJECT_DIR", "/opt/project")
BIN = os.environ.get("PROJECT_PYTHON_BIN", "/opt/airflow/project-venv/bin")  # the project's own venv

default_args = {
    "owner": "person-a",
    "retries": 2,                          # e.g. a network hiccup while talking to DagsHub
    "retry_delay": timedelta(minutes=1),
}

# DVC runs each stage as `python -m ...`. Putting the project venv FIRST on the PATH makes that
# `python` our project's Python (with pandera, feast, mlflow), not Airflow's own Python.
IN_PROJECT = f"export PATH={BIN}:$PATH && cd {PROJECT_DIR}"


def dvc_stage(stage: str) -> str:
    """Bash command that runs one DVC stage. '--force' is added when the run asks for it."""
    force = "{{ '--force' if params.force else '' }}"
    return f"{IN_PROJECT} && dvc repro --single-item {stage} {force}"


def stage_task(stage: str) -> BashOperator:
    # Bad data or a model below the quality gate won't get better by retrying -> fail at once
    retries = 0 if stage in {"validate", "evaluate"} else 2
    return BashOperator(task_id=stage, bash_command=dvc_stage(stage), retries=retries,
                        execution_timeout=timedelta(minutes=30))


def choose_orchestrator(params: dict) -> str:
    """Branch: return the task_id that runs next (the other branch is skipped)."""
    return "trigger_kubeflow" if params["orchestrator"] == "kubeflow" else "preprocess"


def report_results() -> None:
    """Print the evaluation result into the Airflow log (visible in the UI)."""
    metrics = json.loads(Path(PROJECT_DIR, "reports", "metrics.json").read_text())
    print(f"Model: {metrics['model_type']}")
    print(f"Test SMAPE: {metrics['test']['smape']:.2f}%  (baseline {metrics['baseline_test']['smape']:.2f}%)")
    print(f"Quality gate passed: {metrics['quality_gate_passed']}")
    print(f"Registered model version: {metrics.get('registered_version', 'not registered')}")


with DAG(
    dag_id="retail_sales_pipeline",
    description="Fetch + validate data in Airflow, then train/evaluate/register via Kubeflow (or locally)",
    schedule="@weekly",                    # new sales data is assumed to arrive weekly
    start_date=datetime(2026, 11, 1),
    catchup=False,                         # don't run all the missed weeks since start_date
    max_active_runs=1,                     # never two pipeline runs writing the same files
    default_args=default_args,
    params={
        "orchestrator": Param("kubeflow", enum=["kubeflow", "local"],
                              description="Where the ML steps run after validation"),
        "force": Param(False, type="boolean", description="Re-run every DVC stage even if nothing changed"),
    },
    tags=["retail", "mlops"],
) as dag:

    fetch_raw_data = BashOperator(
        task_id="fetch_raw_data",
        bash_command=f"{IN_PROJECT} && dvc pull data/raw/train.csv.dvc",
    )
    ingest = stage_task("ingest")
    validate = stage_task("validate")
    choose = BranchPythonOperator(task_id="choose_orchestrator", python_callable=choose_orchestrator)

    # Kubeflow branch: submit the compiled pipeline for the current git commit and wait for it
    trigger_kubeflow = BashOperator(
        task_id="trigger_kubeflow",
        bash_command=f"{IN_PROJECT} && python -m pipelines.kubeflow.run_pipeline --wait --timeout 3600",
        retries=0,
        execution_timeout=timedelta(minutes=70),
    )

    # Local branch: the same ML steps as DVC stages inside Airflow
    local_steps = [stage_task(stage) for stage in ["preprocess", "feature_store", "train", "evaluate"]]
    report = PythonOperator(task_id="report", python_callable=report_results, retries=0)

    fetch_raw_data >> ingest >> validate >> choose
    choose >> trigger_kubeflow
    choose >> local_steps[0]
    for upstream, downstream in zip(local_steps, local_steps[1:]):
        upstream >> downstream
    local_steps[-1] >> report
