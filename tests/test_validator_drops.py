"""Test that the Validator drops invalid plan steps with recorded reasons.

Rule 8: drop invalid refs with a recorded reason; never invent substitutes.
"""

from backend.config.enums import DropReason, OperationType
from backend.models.plan import ColumnRef, Plan, PlanStep
from backend.validator.validator import PlanValidator


def test_validator_drops_nonexistent_column(sample_profile):
    """A step referencing a column not in the dataset must be dropped."""
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.MEAN,
                target_columns=[ColumnRef(name="nonexistent_column")],
                description="Should be dropped",
            )
        ]
    )
    clean_plan, dropped = PlanValidator().validate(plan, sample_profile)

    assert len(dropped) == 1
    assert dropped[0].reason == DropReason.COLUMN_NOT_FOUND
    assert dropped[0].step_index == 0
    assert "nonexistent_column" in dropped[0].detail
    assert clean_plan.steps == []


def test_validator_drops_type_mismatch(sample_profile):
    """Averaging a categorical column must be dropped as a type mismatch."""
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.MEAN,
                target_columns=[ColumnRef(name="region")],
                description="Mean of a categorical column",
            )
        ]
    )
    clean_plan, dropped = PlanValidator().validate(plan, sample_profile)

    assert len(dropped) == 1
    assert dropped[0].reason == DropReason.TYPE_MISMATCH
    assert clean_plan.steps == []


def test_validator_drops_group_by_on_numeric(sample_profile):
    """Grouping by a numeric column must be dropped as a type mismatch."""
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.GROUP_AGG,
                target_columns=[ColumnRef(name="revenue")],
                group_by=[ColumnRef(name="units")],
                description="Group by a numeric column",
            )
        ]
    )
    _, dropped = PlanValidator().validate(plan, sample_profile)

    assert len(dropped) == 1
    assert dropped[0].reason == DropReason.TYPE_MISMATCH


def test_validator_drops_numeric_literal_ref(sample_profile):
    """Rule 1: a numeric literal smuggled in as a column ref must be stripped."""
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.MEAN,
                target_columns=[ColumnRef(name="revenue"), ColumnRef(name="42")],
                description="Literal smuggled into a column ref",
            )
        ]
    )
    clean_plan, dropped = PlanValidator().validate(plan, sample_profile)

    literal_drops = [d for d in dropped if d.reason == DropReason.NUMERIC_LITERAL_IN_REF]
    assert len(literal_drops) == 1
    # The valid ref survives; only the literal is stripped.
    assert [r.name for r in clean_plan.steps[0].target_columns] == ["revenue"]


def test_validator_never_invents_substitutes(sample_profile):
    """Validator must drop bad refs, not replace them with guesses.

    'revenu' is one character from the real 'revenue' column — the most
    tempting possible substitution. No output may reference a column the
    plan did not ask for.
    """
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.MEAN,
                target_columns=[ColumnRef(name="revenu")],
                description="Near-miss column name",
            )
        ]
    )
    clean_plan, dropped = PlanValidator().validate(plan, sample_profile)

    assert len(dropped) == 1
    assert dropped[0].reason == DropReason.COLUMN_NOT_FOUND
    assert clean_plan.steps == []

    surviving_refs = [
        ref.name for step in clean_plan.steps for ref in step.target_columns + step.group_by
    ]
    assert "revenue" not in surviving_refs


def test_validator_keeps_valid_step(sample_profile):
    """A fully valid step must survive untouched with no drops."""
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.GROUP_AGG,
                target_columns=[ColumnRef(name="revenue")],
                group_by=[ColumnRef(name="region")],
                parameters={"aggregations": [{"column": "revenue", "agg": "sum"}]},
                description="Sum revenue by region",
            )
        ]
    )
    clean_plan, dropped = PlanValidator().validate(plan, sample_profile)

    assert dropped == []
    assert len(clean_plan.steps) == 1


def test_validator_accepts_numeric_filter_criteria(sample_profile):
    """A range filter on a numeric column must survive validation.

    filter_rows expresses criteria as {"op": ..., "val": ...}; the Validator
    must type-check the operand, not the wrapper.
    """
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.FILTER_ROWS,
                filters={"revenue": {"op": "gte", "val": 1000}},
                description="Revenue at or above 1000",
            )
        ]
    )
    clean_plan, dropped = PlanValidator().validate(plan, sample_profile)

    assert dropped == []
    assert len(clean_plan.steps) == 1


def test_validator_does_not_mutate_input_plan(sample_profile):
    """The caller's Plan must survive validation unchanged.

    The Validator is a checkpoint, not an editor: an orchestrator that
    validates and then inspects the plan it submitted must see what it sent.
    """
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.MEAN,
                target_columns=[ColumnRef(name="revenue"), ColumnRef(name="42")],
                description="Literal smuggled into a column ref",
            )
        ]
    )
    before = plan.model_dump_json()
    PlanValidator().validate(plan, sample_profile)

    assert plan.model_dump_json() == before
