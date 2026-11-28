"""KFP components C + D: evaluate against the quality gate, then register (only if passed)."""

from kfp import dsl

from pipelines.kubeflow.settings import IMAGE


@dsl.container_component
def evaluate_model(
    model: dsl.Input[dsl.Model],
    test: dsl.Input[dsl.Dataset],
    run_id: str,
    gate_passed: dsl.OutputPath(str),
    test_smape: dsl.OutputPath(str),
):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "-m", "pipelines.kubeflow.steps.evaluate"],
        args=["--model", model.path, "--test", test.path, "--run-id", run_id,
              "--gate-passed", gate_passed, "--test-smape", test_smape],
    )


@dsl.container_component
def register_model(run_id: str, version: dsl.OutputPath(str)):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "-m", "pipelines.kubeflow.steps.register"],
        args=["--run-id", run_id, "--version", version],
    )
