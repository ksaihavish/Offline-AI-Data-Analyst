"""Validator implementation for checking Plans against Dataset Profiles."""

import re
from typing import Any

from backend.config.enums import DropReason, DType, OperationType
from backend.interfaces.base_validator import BaseValidator
from backend.models.plan import Plan, PlanStep
from backend.models.profile import DatasetProfile
from backend.models.result import DroppedRef

_NUMERIC_LITERAL_PATTERN = re.compile(r"^-?\d+(\.\d+)?$")

_NUMERIC_ONLY_OPS = {
    OperationType.SUM,
    OperationType.MEAN,
    OperationType.MEDIAN,
    OperationType.CORRELATION,
    OperationType.OUTLIERS_IQR,
    OperationType.PCT_CHANGE,
    OperationType.DISTRIBUTION,
}

# group_agg aggregations that only make sense on a measure (min/max/count are
# fine on any column; averaging or summing an identifier is not).
_NUMERIC_AGGS = {"sum", "mean", "avg", "median"}


def _filter_operands(criteria: Any) -> list[Any]:
    """Return the comparison operands carried by a filter criteria value.

    filter_rows accepts both a bare value and the richer
    {"op": ..., "val": ...} form. Type-checking must look at the operand;
    checking the wrapper dict rejects every range filter ever written.
    """
    if isinstance(criteria, dict):
        if "val" not in criteria:
            return []
        val = criteria["val"]
    else:
        val = criteria

    # "in"/"between" style operands carry a list of values.
    if isinstance(val, (list, tuple)):
        return list(val)
    return [val]


def _can_parse(val: Any, dtype: DType) -> bool:
    """Check if a value can be parsed into the target dtype."""
    if dtype == DType.NUMERIC:
        if isinstance(val, bool):
            return False
        try:
            float(val)
            return True
        except (ValueError, TypeError):
            return False
    # For categorical/free_text/identifier, we usually accept string representations
    return True


class PlanValidator(BaseValidator):
    """Enforces the trust boundary: validates an LLM plan against a real profile."""

    def validate(self, plan: Plan, profile: DatasetProfile) -> tuple[Plan, list[DroppedRef]]:
        cleaned_steps: list[PlanStep] = []
        dropped_refs: list[DroppedRef] = []

        for i, original_step in enumerate(plan.steps):
            # Validate against a copy: the caller's Plan is an input, not a
            # scratch buffer, and callers compare the submitted plan to the
            # cleaned one to see what was dropped.
            step = original_step.model_copy(deep=True)
            drop_reason: DropReason | None = None
            drop_detail = ""

            # 1. Numeric literal scan & strip
            new_targets = []
            for ref in step.target_columns:
                if _NUMERIC_LITERAL_PATTERN.match(ref.name.strip()):
                    dropped_refs.append(
                        DroppedRef(
                            step_index=i,
                            reason=DropReason.NUMERIC_LITERAL_IN_REF,
                            detail=f"Stripped literal from target: '{ref.name}'",
                            original_step_description=step.description,
                        )
                    )
                else:
                    new_targets.append(ref)

            new_group_by = []
            for ref in step.group_by:
                if _NUMERIC_LITERAL_PATTERN.match(ref.name.strip()):
                    dropped_refs.append(
                        DroppedRef(
                            step_index=i,
                            reason=DropReason.NUMERIC_LITERAL_IN_REF,
                            detail=f"Stripped literal from group_by: '{ref.name}'",
                            original_step_description=step.description,
                        )
                    )
                else:
                    new_group_by.append(ref)

            step.target_columns = new_targets
            step.group_by = new_group_by

            # Collect all column names referenced
            all_refs = [r.name for r in step.target_columns + step.group_by]
            all_refs.extend(step.filters.keys())

            # 2. Check column existence
            for ref_name in all_refs:
                if ref_name not in profile.columns:
                    drop_reason = DropReason.COLUMN_NOT_FOUND
                    drop_detail = f"Column '{ref_name}' does not exist in dataset."
                    break

            if drop_reason:
                dropped_refs.append(
                    DroppedRef(
                        step_index=i,
                        reason=drop_reason,
                        detail=drop_detail,
                        original_step_description=step.description,
                    )
                )
                continue

            # 3. Check group-by keys
            for ref in step.group_by:
                col_prof = profile.columns[ref.name]
                if col_prof.dtype not in (DType.CATEGORICAL, DType.DATE):
                    drop_reason = DropReason.TYPE_MISMATCH
                    drop_detail = f"Cannot group by {col_prof.dtype.value} column '{ref.name}'"
                    break

            if drop_reason:
                dropped_refs.append(
                    DroppedRef(
                        step_index=i,
                        reason=drop_reason,
                        detail=drop_detail,
                        original_step_description=step.description,
                    )
                )
                continue

            # 4. Check Operation Legal for target columns
            # E.g. No correlation on strings
            if step.operation in _NUMERIC_ONLY_OPS:
                for ref in step.target_columns:
                    if profile.columns[ref.name].dtype != DType.NUMERIC:
                        drop_reason = DropReason.TYPE_MISMATCH
                        drop_detail = (
                            f"Operation {step.operation.value} requires NUMERIC, "
                            f"got {profile.columns[ref.name].dtype.value}"
                        )
                        break

            # 4b. group_agg: a sum/mean/median aggregation requires a numeric
            # column. Averaging an identifier (order id, phone number) is
            # meaningless, so drop it — the turn then asks for clarification.
            if step.operation == OperationType.GROUP_AGG and not drop_reason:
                agg_items = step.parameters.get("aggregations", [])
                if agg_items:
                    agg_targets = [
                        item.get("column")
                        for item in agg_items
                        if str(item.get("agg", "sum")).lower() in _NUMERIC_AGGS
                    ]
                else:
                    # The executor falls back to averaging the target columns.
                    agg_targets = [ref.name for ref in step.target_columns]
                for col in agg_targets:
                    if col in profile.columns and profile.columns[col].dtype != DType.NUMERIC:
                        drop_reason = DropReason.TYPE_MISMATCH
                        drop_detail = (
                            f"Cannot aggregate non-numeric column '{col}' "
                            f"({profile.columns[col].dtype.value})"
                        )
                        break

            if drop_reason:
                dropped_refs.append(
                    DroppedRef(
                        step_index=i,
                        reason=drop_reason,
                        detail=drop_detail,
                        original_step_description=step.description,
                    )
                )
                continue

            # 5. Check filter value parsing
            for filter_col, filter_val in step.filters.items():
                dtype = profile.columns[filter_col].dtype
                bad = [v for v in _filter_operands(filter_val) if not _can_parse(v, dtype)]
                if bad:
                    drop_reason = DropReason.TYPE_MISMATCH
                    drop_detail = f"Filter value '{bad[0]}' cannot parse to {dtype.value}"
                    break

            if drop_reason:
                dropped_refs.append(
                    DroppedRef(
                        step_index=i,
                        reason=drop_reason,
                        detail=drop_detail,
                        original_step_description=step.description,
                    )
                )
                continue

            # If all checks pass, keep the step
            cleaned_steps.append(step)

        # Return a modified plan with the cleaned steps
        clean_plan = plan.model_copy(update={"steps": cleaned_steps}, deep=True)

        return clean_plan, dropped_refs
