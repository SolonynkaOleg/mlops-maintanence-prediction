from __future__ import annotations

import ast
from pathlib import Path


def test_end_to_end_dag_structure_and_dependencies() -> None:
    path = Path(__file__).resolve().parents[2] / "dags/cmapss_end_to_end.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    dag_function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "cmapss_end_to_end_ml_pipeline"
    )
    task_names = {
        node.name
        for node in dag_function.body
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(decorator, ast.Name) and decorator.id == "task"
            for decorator in node.decorator_list
        )
    }
    assert task_names == {
        "ingest_source",
        "validate_and_prepare",
        "store_processed_artifacts",
        "validate_stored_dataset",
        "materialize_training_inputs",
        "select_challenger_parameters",
        "train_and_register_challenger",
        "compare_with_champion",
        "promote_or_reject",
        "verify_serving",
        "inference_smoke_test",
        "save_summary",
    }

    source = ast.unparse(dag_function)
    expected_edges = (
        "validate_and_prepare(source)",
        "store_processed_artifacts(prepared)",
        "validate_stored_dataset(source, stored)",
        "materialize_training_inputs(validated)",
        "select_challenger_parameters(materialized)",
        "train_and_register_challenger(materialized, search)",
        "compare_with_champion(materialized, training)",
        "promote_or_reject(comparison)",
        "verify_serving(decision)",
        "inference_smoke_test(materialized, serving)",
        "save_summary(validated, search, training, comparison, decision, serving, smoke)",
    )
    assert all(edge in source for edge in expected_edges)
    assert "pandas" not in path.read_text(encoding="utf-8")
    assert "retries': 2" in ast.unparse(tree) or 'retries": 2' in path.read_text(encoding="utf-8")
