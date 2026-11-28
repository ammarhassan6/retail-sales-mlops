"""KUBEFLOW PIPELINE TESTS: the pipeline compiles and has the expected graph.
(No cluster needed - this checks the definition, e.g. in GitHub Actions.)"""

import yaml
from kfp import compiler

from pipelines.kubeflow.pipeline_definition import retail_sales_pipeline


def compile_to_dict(tmp_path) -> dict:
    out = tmp_path / "pipeline.yaml"
    compiler.Compiler().compile(retail_sales_pipeline, str(out))
    # The file holds 2 YAML documents: the pipeline + its Kubernetes settings (secrets, pull policy)
    pipeline_doc, _kubernetes_doc = yaml.safe_load_all(out.read_text())
    return pipeline_doc


def test_pipeline_compiles_with_all_steps(tmp_path):
    spec = compile_to_dict(tmp_path)
    executors = spec["deploymentSpec"]["executors"]
    commands = [" ".join(e["container"]["command"]) for e in executors.values()]
    for step in ["prepare_data", "train", "evaluate", "register"]:
        assert any(f"pipelines.kubeflow.steps.{step}" in c for c in commands)


def test_registration_only_runs_if_quality_gate_passed(tmp_path):
    spec = compile_to_dict(tmp_path)
    tasks = spec["root"]["dag"]["tasks"]
    gate = next(t for t in tasks.values() if "triggerPolicy" in t)   # the dsl.If block
    assert "gate_passed" in gate["triggerPolicy"]["condition"]
    assert "true" in gate["triggerPolicy"]["condition"]


def test_git_rev_is_a_pipeline_parameter(tmp_path):
    spec = compile_to_dict(tmp_path)
    assert "git_rev" in spec["root"]["inputDefinitions"]["parameters"]
