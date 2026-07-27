"""Tests for the Plan Validator."""

import importlib

from backend.config.enums import DropReason, DType, OperationType
from backend.models.plan import ColumnRef, Plan, PlanStep
from backend.models.profile import ColumnProfile, DatasetProfile
from backend.validator.validator import PlanValidator


def test_validator_hallucinated_column():
    """Test hallucinated column is dropped with COLUMN_NOT_FOUND."""
    profile = DatasetProfile(
        dataset_id="t",
        row_count=1,
        column_count=1,
        columns={
            "real_col": ColumnProfile(
                name="real_col",
                dtype=DType.NUMERIC,
                null_count=0,
                null_ratio=0.0,
                unique_count=1,
                cardinality_ratio=1.0,
            )
        },
    )
    plan = Plan(
        steps=[PlanStep(operation=OperationType.MEAN, target_columns=[ColumnRef(name="fake_col")])]
    )

    validator = PlanValidator()
    clean_plan, dropped = validator.validate(plan, profile)

    assert len(clean_plan.steps) == 0
    assert len(dropped) == 1
    assert dropped[0].reason == DropReason.COLUMN_NOT_FOUND


def test_validator_type_mismatch():
    """Test mean (aggregation) on a free text string drops step."""
    profile = DatasetProfile(
        dataset_id="t",
        row_count=1,
        column_count=1,
        columns={
            "str_col": ColumnProfile(
                name="str_col",
                dtype=DType.FREE_TEXT,
                null_count=0,
                null_ratio=0.0,
                unique_count=1,
                cardinality_ratio=1.0,
            )
        },
    )
    plan = Plan(
        steps=[PlanStep(operation=OperationType.MEAN, target_columns=[ColumnRef(name="str_col")])]
    )

    validator = PlanValidator()
    clean_plan, dropped = validator.validate(plan, profile)

    assert len(clean_plan.steps) == 0
    assert len(dropped) == 1
    assert dropped[0].reason == DropReason.TYPE_MISMATCH


def test_validator_numeric_literal():
    """Test literal 42 in a value field is stripped and recorded."""
    profile = DatasetProfile(
        dataset_id="t",
        row_count=1,
        column_count=1,
        columns={
            "real_col": ColumnProfile(
                name="real_col",
                dtype=DType.NUMERIC,
                null_count=0,
                null_ratio=0.0,
                unique_count=1,
                cardinality_ratio=1.0,
            )
        },
    )
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.PCT_CHANGE,
                target_columns=[ColumnRef(name="real_col"), ColumnRef(name="42.0")],
            )
        ]
    )

    validator = PlanValidator()
    clean_plan, dropped = validator.validate(plan, profile)

    assert len(clean_plan.steps) == 1
    # 42.0 should be stripped
    assert len(clean_plan.steps[0].target_columns) == 1
    assert clean_plan.steps[0].target_columns[0].name == "real_col"

    # Should record the dropped ref
    assert len(dropped) == 1
    assert dropped[0].reason == DropReason.NUMERIC_LITERAL_IN_REF


def test_validator_all_steps_dropped_empty_plan():
    """Test all steps dropped yields an empty plan, no exceptions."""
    profile = DatasetProfile(dataset_id="t", row_count=1, column_count=0, columns={})
    plan = Plan(
        steps=[
            PlanStep(operation=OperationType.PCT_CHANGE, target_columns=[ColumnRef(name="foo")]),
            PlanStep(operation=OperationType.PCT_CHANGE, target_columns=[ColumnRef(name="bar")]),
        ]
    )

    validator = PlanValidator()
    clean_plan, dropped = validator.validate(plan, profile)

    assert len(clean_plan.steps) == 0
    assert len(dropped) == 2
    assert dropped[0].reason == DropReason.COLUMN_NOT_FOUND
    assert dropped[1].reason == DropReason.COLUMN_NOT_FOUND


def test_no_import_path_to_executor():
    """Assert there is no import path from backend/planner to backend/executor."""
    import backend.planner

    # Reload planner just in case to trace its imports
    importlib.reload(backend.planner)

    # Parse all files in backend/planner and assert none import the executor.
    import ast
    from pathlib import Path

    planner_dir = Path(backend.planner.__file__).parent

    for py_file in planner_dir.glob("**/*.py"):
        tree = ast.parse(py_file.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "executor" not in alias.name, f"Found executor import in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "executor" not in node.module, f"Found executor import in {py_file}"
