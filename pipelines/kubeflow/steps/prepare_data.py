"""KFP step A (runs inside a pod): get data -> validate -> build features -> split.

1. `dvc get` downloads data/raw/train.csv exactly as it was at the given git commit
   (from DagsHub storage) -> the pipeline is reproducible for any commit.
2. Same validation, feature engineering and time split as the DVC pipeline (src/...).
3. Writes train/val/test as KFP artifacts + the data version (MD5, same as DVC's hash).
"""

import argparse
import subprocess
import sys
from pathlib import Path

from pipelines.kubeflow.settings import REPO_URL
from src.data.ingestion import load_raw_data
from src.data.validation import validate_sales
from src.features.preprocessing import build_features, time_split
from src.utils.config import load_config
from src.utils.versioning import file_md5


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ["--git-rev", "--train", "--val", "--test", "--data-version"]:
        parser.add_argument(name, required=True)
    args = parser.parse_args()

    raw = Path("/tmp/train.csv")
    subprocess.run(["dvc", "get", REPO_URL, "data/raw/train.csv", "--rev", args.git_rev, "-o", str(raw)],
                   check=True)

    sales = load_raw_data(raw)
    passed, errors = validate_sales(sales)
    if not passed:
        print(f"Data validation FAILED: {errors}")
        sys.exit(1)

    split_cfg = load_config()["split"]
    train, val, test = time_split(build_features(sales), split_cfg["val_days"], split_cfg["test_days"])
    for frame, path in [(train, args.train), (val, args.val), (test, args.test)]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    data_version = file_md5(raw)
    Path(args.data_version).parent.mkdir(parents=True, exist_ok=True)
    Path(args.data_version).write_text(data_version)
    print(f"Data {data_version}: train={len(train)} val={len(val)} test={len(test)} rows")


if __name__ == "__main__":
    main()
