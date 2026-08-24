from __future__ import annotations

from pathlib import Path

import yaml

from maintenance_prediction.kfp_pipeline import KFP_IMAGE
from maintenance_prediction.kfp_pipeline.pipeline import compile_pipeline


def compiled_definition(tmp_path: Path) -> dict[str, object]:
    path = compile_pipeline(tmp_path / "pipeline.yaml")
    return next(yaml.safe_load_all(path.read_text(encoding="utf-8")))


def test_component_contracts_and_pipeline_parameters(tmp_path: Path) -> None:
    definition = compiled_definition(tmp_path)
    assert definition["pipelineInfo"]["name"] == "maintenance-prediction-kfp"
    parameters = definition["root"]["inputDefinitions"]["parameters"]
    assert set(parameters) == {"dataset_version", "airflow_run_id", "tuning_enabled"}
    assert parameters["tuning_enabled"]["defaultValue"] is False
    components = set(definition["components"])
    assert components == {
        "comp-resolve-dataset-component",
        "comp-process-dataset-component",
        "comp-tune-component",
        "comp-train-component",
        "comp-evaluate-component",
        "comp-promotion-component",
        "comp-verify-serving-component",
        "comp-smoke-test-component",
        "comp-summary-component",
    }


def test_graph_dependencies_are_complete_and_rejection_is_not_a_fail_branch(
    tmp_path: Path,
) -> None:
    definition = compiled_definition(tmp_path)
    tasks = definition["root"]["dag"]["tasks"]
    assert tasks["process-dataset-component"]["dependentTasks"] == [
        "resolve-dataset-component"
    ]
    assert "process-dataset-component" in tasks["tune-component"]["dependentTasks"]
    assert "tune-component" in tasks["train-component"]["dependentTasks"]
    assert "train-component" in tasks["evaluate-component"]["dependentTasks"]
    assert tasks["promotion-component"]["dependentTasks"] == ["evaluate-component"]
    assert tasks["verify-serving-component"]["dependentTasks"] == [
        "promotion-component"
    ]
    assert "verify-serving-component" in tasks["smoke-test-component"]["dependentTasks"]
    assert "smoke-test-component" in tasks["summary-component"]["dependentTasks"]
    assert not any("fail" in name for name in tasks)


def test_images_resources_secrets_and_no_simulation_training_input(tmp_path: Path) -> None:
    definition = compiled_definition(tmp_path)
    executors = definition["deploymentSpec"]["executors"]
    for executor in executors.values():
        container = executor["container"]
        assert container["image"] == KFP_IMAGE
        assert container["resources"]["resourceCpuRequest"]
        assert container["resources"]["resourceMemoryLimit"]
    text = (tmp_path / "pipeline.yaml").read_text(encoding="utf-8")
    assert "maintenance-runtime-secrets" in text
    assert "localminio123" not in text
    train_args = " ".join(executors["exec-train-component"]["container"]["args"])
    assert "simulation" not in train_args


def test_compiled_yaml_is_version_controlled_and_current(tmp_path: Path) -> None:
    generated = compile_pipeline(tmp_path / "pipeline.yaml").read_text(encoding="utf-8")
    repository = (
        Path(__file__).resolve().parents[2]
        / "deploy/kfp/compiled/maintenance-prediction.yaml"
    ).read_text(encoding="utf-8")
    assert generated == repository
