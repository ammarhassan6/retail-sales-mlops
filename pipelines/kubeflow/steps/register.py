"""KFP step D (runs inside a pod, ONLY if the quality gate passed):
register the model of this MLflow run in the Model Registry with alias "candidate".
"""

import argparse
from pathlib import Path

from src.models.evaluate import register_candidate
from src.models.mlflow_utils import setup_mlflow
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ["--run-id", "--version"]:
        parser.add_argument(name, required=True)
    args = parser.parse_args()

    cfg = load_config()
    setup_mlflow(cfg)
    version = register_candidate(cfg, args.run_id)

    Path(args.version).parent.mkdir(parents=True, exist_ok=True)
    Path(args.version).write_text(str(version))
    print(f"Registered '{cfg['mlflow']['registered_model_name']}' version {version} as 'candidate'")


if __name__ == "__main__":
    main()
