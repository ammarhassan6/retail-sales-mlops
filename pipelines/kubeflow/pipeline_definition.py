"""Kubeflow pipeline: the ML workflow graph.

    prepare_data --(train, val, test, data_version)--> train_model --(model, run_id)--> evaluate_model
                                                                                              |
                                                       gate_passed == "true" ?  --> register_model

Each step is a pod running our image (docker/Dockerfile.ml). KFP passes the outputs of
one step as inputs to the next. Registration only happens if the quality gate passed.

Compile:  python -m pipelines.kubeflow.pipeline_definition   -> compiled_pipeline.yaml
"""

from pathlib import Path

from kfp import compiler, dsl, kubernetes

from pipelines.kubeflow.components.evaluate_component import evaluate_model, register_model
from pipelines.kubeflow.components.preprocess_component import prepare_data
from pipelines.kubeflow.components.train_component import train_model
from pipelines.kubeflow.settings import SECRET_KEYS, SECRET_NAME

COMPILED_PATH = Path(__file__).parent / "compiled_pipeline.yaml"


def use_project_settings(task, memory: str = "2G", cpu: str = "2"):
    """Credentials from the Kubernetes Secret (never in code) + resource limits."""
    kubernetes.use_secret_as_env(task, secret_name=SECRET_NAME,
                                 secret_key_to_env={key: key for key in SECRET_KEYS})
    kubernetes.set_image_pull_policy(task, "IfNotPresent")  # image is loaded into minikube, not pulled
    task.set_memory_limit(memory).set_cpu_limit(cpu)
    return task


@dsl.pipeline(name="retail-sales-training",
              description="Features -> tuning/training -> evaluation + quality gate -> registration")
def retail_sales_pipeline(git_rev: str = "main"):
    data = use_project_settings(prepare_data(git_rev=git_rev))
    data.set_display_name("A: features + split")

    trained = use_project_settings(
        train_model(train=data.outputs["train"], val=data.outputs["val"], git_rev=git_rev,
                    data_version=data.outputs["data_version"]),
        memory="4G", cpu="4")
    trained.set_display_name("B: tune + train")

    evaluated = use_project_settings(
        evaluate_model(model=trained.outputs["model"], test=data.outputs["test"],
                       run_id=trained.outputs["run_id"]))
    evaluated.set_display_name("C: evaluate + quality gate")

    with dsl.If(evaluated.outputs["gate_passed"] == "true", name="quality-gate-passed"):
        registered = use_project_settings(register_model(run_id=trained.outputs["run_id"]))
        registered.set_display_name("D: register in MLflow")


if __name__ == "__main__":
    compiler.Compiler().compile(retail_sales_pipeline, str(COMPILED_PATH))
    print(f"Compiled to {COMPILED_PATH}")
