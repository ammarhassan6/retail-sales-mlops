"""KFP step C (runs inside a pod): test metrics + quality gate, logged to MLflow.

Uses evaluate_on_test() from src/models/evaluate.py. Instead of stopping the
pipeline, it OUTPUTS "true"/"false" so the pipeline can decide (conditional
step): only a passed model goes on to registration.
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.models.evaluate import evaluate_on_test


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ["--model", "--test", "--run-id", "--gate-passed", "--test-smape"]:
        parser.add_argument(name, required=True)
    args = parser.parse_args()

    result = evaluate_on_test(joblib.load(args.model), pd.read_parquet(args.test), args.run_id,
                              Path("/tmp/pred_vs_actual.png"))
    passed = result["quality_gate_passed"]

    for path, value in [(args.gate_passed, "true" if passed else "false"),
                        (args.test_smape, f"{result['test']['smape']:.4f}")]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(value)
    print(f"Test SMAPE {result['test']['smape']:.2f}% (baseline {result['baseline_test']['smape']:.2f}%) "
          f"-> quality gate {'PASSED' if passed else 'FAILED'} {result['failure_reasons']}")


if __name__ == "__main__":
    main()
