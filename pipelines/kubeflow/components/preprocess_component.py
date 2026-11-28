"""KFP component A: fetch data for a git commit, validate, build features, split.

A *container component*: KFP starts a pod from our image and runs the command.
Inputs/outputs are declared here, so KFP knows how data flows between steps
(train/val/test are stored by KFP and handed to the next components).
"""

from kfp import dsl

from pipelines.kubeflow.settings import IMAGE


@dsl.container_component
def prepare_data(
    git_rev: str,
    train: dsl.Output[dsl.Dataset],
    val: dsl.Output[dsl.Dataset],
    test: dsl.Output[dsl.Dataset],
    data_version: dsl.OutputPath(str),
):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "-m", "pipelines.kubeflow.steps.prepare_data"],
        args=["--git-rev", git_rev, "--train", train.path, "--val", val.path, "--test", test.path,
              "--data-version", data_version],
    )
