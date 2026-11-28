"""KFP step B (runs inside a pod): hyperparameter tuning + training, tracked in MLflow.

Uses train_and_select() from src/models/train.py - the same code as the DVC pipeline.
Outputs: the best model (joblib file) and its MLflow run id.
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.models.train import train_and_select


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ["--train", "--val", "--git-rev", "--data-version", "--model", "--run-id"]:
        parser.add_argument(name, required=True)
    args = parser.parse_args()

    versions = {
        "git_commit": args.git_rev,
        "data_version_md5": args.data_version,
        "feature_repo_version": args.git_rev,   # feature definitions are part of the same commit
        "orchestrator": "kubeflow",
    }
    best = train_and_select(pd.read_parquet(args.train), pd.read_parquet(args.val), versions)

    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["model"], args.model)
    Path(args.run_id).parent.mkdir(parents=True, exist_ok=True)
    Path(args.run_id).write_text(best["run_id"])
    print(f"Best: {best['model_type']} val SMAPE {best['val_metrics']['smape']:.2f} (run {best['run_id']})")


if __name__ == "__main__":
    main()
