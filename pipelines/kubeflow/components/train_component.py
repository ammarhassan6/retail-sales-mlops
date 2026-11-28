"""KFP component B: hyperparameter tuning + training (every run logged to MLflow)."""

from kfp import dsl

from pipelines.kubeflow.settings import IMAGE


@dsl.container_component
def train_model(
    train: dsl.Input[dsl.Dataset],
    val: dsl.Input[dsl.Dataset],
    git_rev: str,
    data_version: str,
    model: dsl.Output[dsl.Model],
    run_id: dsl.OutputPath(str),
):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "-m", "pipelines.kubeflow.steps.train"],
        args=["--train", train.path, "--val", val.path, "--git-rev", git_rev,
              "--data-version", data_version, "--model", model.path, "--run-id", run_id],
    )
