"""Submit the compiled Kubeflow pipeline (used manually AND by the Airflow DAG).

  python -m pipelines.kubeflow.run_pipeline                 # run for the current git commit
  python -m pipelines.kubeflow.run_pipeline --wait          # ... and wait; exit 1 if the run fails

The commit must be pushed to GitHub: the pipeline fetches the data for that commit.
"""

import argparse
import subprocess
import sys

import kfp

from pipelines.kubeflow.pipeline_definition import COMPILED_PATH
from pipelines.kubeflow.settings import KFP_HOST

EXPERIMENT = "retail-sales"


def current_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--git-rev", default=None, help="git commit to train on (default: current HEAD)")
    parser.add_argument("--wait", action="store_true", help="wait for the run and fail if it fails")
    parser.add_argument("--timeout", type=int, default=3600, help="seconds to wait")
    args = parser.parse_args()

    git_rev = args.git_rev or current_commit()
    client = kfp.Client(host=KFP_HOST)
    run = client.create_run_from_pipeline_package(
        str(COMPILED_PATH), arguments={"git_rev": git_rev},
        experiment_name=EXPERIMENT, run_name=f"retail-sales-{git_rev[:7]}",
        enable_caching=False,  # always really train when asked to
    )
    print(f"Submitted Kubeflow run {run.run_id} for commit {git_rev}")
    print(f"UI: {KFP_HOST}/#/runs/details/{run.run_id}")

    if args.wait:
        result = client.wait_for_run_completion(run.run_id, timeout=args.timeout)
        print(f"Run finished with state: {result.state}")
        if result.state != "SUCCEEDED":
            sys.exit(1)


if __name__ == "__main__":
    main()
