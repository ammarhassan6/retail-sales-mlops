"""Airflow DAG: monitoring + automated retraining + controlled promotion.

    get_new_batch -> check_drift_and_performance -> decide
                       |-- retrain needed --> append_new_batch -> retrain_pipeline -> compare_and_promote
                       '-- not needed ----> no_retraining_needed

* Runs WEEKLY (scheduled check) and retrains only on a defined TRIGGER:
  data drift (Evidently) or the production model's SMAPE above the limit
  (configs/pipeline_config.yaml -> monitoring). "force_retrain" overrides for demos.
* get_new_batch stands in for "receive last weeks' sales from the stores": it simulates a
  batch ("normal" or "drift" scenario) because our dataset has no newer real data.
* append_new_batch adds the batch to the raw data and records it with `dvc add` -> new data version.
* retrain_pipeline = the established DVC pipeline (validate again, features, Feast, train, evaluate).
  A model failing the quality gate stops the DAG here -> never promoted.
* compare_and_promote evaluates candidate AND production on the same new test data;
  the candidate becomes "production" only if it is better (rollback: src/models/promote.py --rollback).
"""

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator

PROJECT_DIR = os.environ.get("PROJECT_DIR", "/opt/project")
BIN = os.environ.get("PROJECT_PYTHON_BIN", "/opt/airflow/project-venv/bin")
IN_PROJECT = f"export PATH={BIN}:$PATH && cd {PROJECT_DIR}"   # `python` = the project's venv


def decide(params: dict) -> str:
    """Branch on the monitoring result (or the force_retrain parameter)."""
    summary = json.loads(Path(PROJECT_DIR, "reports", "monitoring", "drift_summary.json").read_text())
    print(f"Drift share: {summary['drift']['drifted_share']:.0%}, "
          f"production SMAPE on new batch: {summary['production_smape_on_batch']}%")
    print(f"Retrain needed: {summary['retrain_needed']} {summary['reasons']}")
    if summary["retrain_needed"] or params["force_retrain"]:
        return "append_new_batch"
    return "no_retraining_needed"


with DAG(
    dag_id="retail_sales_retraining",
    description="Weekly drift + performance check; retrain, compare and promote when triggered",
    schedule="@weekly",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "person-a", "retries": 1, "retry_delay": timedelta(minutes=1)},
    params={
        "scenario": Param("drift", enum=["normal", "drift"], description="Simulated new batch"),
        "force_retrain": Param(False, type="boolean", description="Retrain even without drift"),
    },
    tags=["retail", "mlops", "monitoring"],
) as dag:

    scenario = "{{ params.scenario }}"   # Airflow fills this in from the trigger parameters
    get_new_batch = BashOperator(
        task_id="get_new_batch",
        bash_command=f"{IN_PROJECT} && python -m src.monitoring.simulate_new_batch --scenario {scenario}",
    )
    check = BashOperator(
        task_id="check_drift_and_performance",
        bash_command=f"{IN_PROJECT} && python -m src.monitoring.monitor",
        retries=0,  # a batch that fails validation won't pass on retry
    )
    branch = BranchPythonOperator(task_id="decide", python_callable=decide)
    no_retraining = EmptyOperator(task_id="no_retraining_needed")

    append_batch = BashOperator(
        task_id="append_new_batch",
        bash_command=f"{IN_PROJECT} && python -m src.monitoring.append_batch && dvc add data/raw/train.csv",
    )
    retrain = BashOperator(
        task_id="retrain_pipeline",
        bash_command=f"{IN_PROJECT} && dvc repro",
        retries=0,
        execution_timeout=timedelta(minutes=60),
    )
    promote = BashOperator(
        task_id="compare_and_promote",
        bash_command=f"{IN_PROJECT} && python -m src.models.promote",
    )

    get_new_batch >> check >> branch
    branch >> no_retraining
    branch >> append_batch >> retrain >> promote
