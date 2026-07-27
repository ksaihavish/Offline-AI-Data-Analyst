import re

from backend.config.enums import OperationType
from backend.models.conversation import Conversation
from backend.models.plan import ColumnRef, Plan, PlanStep


class ReferenceResolver:
    """Deterministic reference resolution helper."""

    def __init__(self) -> None:
        self._same_but_for_pattern = re.compile(r"same\s+but\s+for\s+(\w+)", re.IGNORECASE)
        self._add_pattern = re.compile(r"add\s+(\w+)", re.IGNORECASE)
        self._remove_pattern = re.compile(r"remove\s+(\w+)", re.IGNORECASE)
        self._breakdown_pattern = re.compile(
            r"break\s+(?:that\s+)?down\s+by\s+(\w+)", re.IGNORECASE
        )
        self._remove_outliers_pattern = re.compile(
            r"\b(remove|exclude)\s+(?:the\s+)?outliers\b", re.IGNORECASE
        )
        self._keep_outliers_pattern = re.compile(
            r"\b(keep|restore|include)\s+(?:the\s+)?outliers\b", re.IGNORECASE
        )
        self._go_back_pattern = re.compile(r"\bgo\s+back\b", re.IGNORECASE)

    def resolve_deterministically(
        self, message: str, conversation: Conversation, dataset_columns: list[str]
    ) -> tuple[Plan | None, str | None]:
        """Attempt to resolve references deterministically using regex rules.

        Returns (resolved_plan, resolution_notes). If cannot resolve, returns (None, None).
        """
        msg = message.strip()

        # 1. Go back
        if self._go_back_pattern.search(msg):
            # Find the second to last plan that was executed successfully
            plan_turns = [t for t in conversation.turns if t.plan_json is not None]
            if len(plan_turns) >= 2:
                # Retrieve the plan from the turn before the last
                prev_plan_dict = plan_turns[-2].plan_json
                if prev_plan_dict:
                    return Plan.model_validate(prev_plan_dict), "Restored previous plan."
            return None, None

        # Helper to find last plan
        last_plan_dict = None
        for t in reversed(conversation.turns):
            if t.plan_json is not None:
                last_plan_dict = t.plan_json
                break

        if not last_plan_dict:
            return None, None

        last_plan = Plan.model_validate(last_plan_dict)

        # 2. Outliers control
        if self._remove_outliers_pattern.search(msg):
            # Add outliers removal filter to pinned filters
            outlier_filter = {
                "operation": OperationType.OUTLIERS_IQR.value,
                "parameters": {"action": "remove"},
                "target_columns": [
                    {"name": c} for c in dataset_columns[:1]
                ],  # Default to first column if not specified
            }
            # Find numeric columns to apply outlier removal to
            numeric_cols = [
                step.target_columns[0].name for step in last_plan.steps if step.target_columns
            ]
            if numeric_cols:
                outlier_filter["target_columns"] = [{"name": c} for c in numeric_cols]

            # Save in pinned state
            conversation.pinned_filters = [outlier_filter]

            # Re-generate last plan but with outlier filter prepended
            new_steps = [PlanStep.model_validate(outlier_filter)] + last_plan.steps
            mutated_plan = last_plan.model_copy(update={"steps": new_steps})
            return mutated_plan, "Removed outliers as requested."

        if self._keep_outliers_pattern.search(msg):
            # Lift outlier filters
            conversation.pinned_filters = []
            # Re-generate last plan without outlier filters
            new_steps = [s for s in last_plan.steps if s.operation != OperationType.OUTLIERS_IQR]
            mutated_plan = last_plan.model_copy(update={"steps": new_steps})
            return mutated_plan, "Restored outliers as requested."

        # 3. Same but for X
        match = self._same_but_for_pattern.search(msg)
        if match:
            col_name = match.group(1)
            # Verify col exists
            exact_col = self._find_exact_column(col_name, dataset_columns)
            if not exact_col:
                return None, None

            new_steps = []
            for step in last_plan.steps:
                new_step = step.model_copy(update={"target_columns": [ColumnRef(name=exact_col)]})
                new_steps.append(new_step)
            mutated_plan = last_plan.model_copy(
                update={"steps": new_steps, "title": f"Analysis for {exact_col}"}
            )
            return mutated_plan, f"Substituted column {exact_col}."

        # 4. Add Y
        match = self._add_pattern.search(msg)
        if match:
            col_name = match.group(1)
            exact_col = self._find_exact_column(col_name, dataset_columns)
            if not exact_col:
                return None, None

            # Add col to last step
            if last_plan.steps:
                new_steps = list(last_plan.steps)
                last_step = new_steps[-1]
                new_targets = list(last_step.target_columns) + [ColumnRef(name=exact_col)]
                new_steps[-1] = last_step.model_copy(update={"target_columns": new_targets})
                mutated_plan = last_plan.model_copy(update={"steps": new_steps})
                return mutated_plan, f"Added column {exact_col}."

        # 5. Remove Y
        match = self._remove_pattern.search(msg)
        if match:
            col_name = match.group(1)
            exact_col = self._find_exact_column(col_name, dataset_columns)
            if not exact_col:
                return None, None

            if last_plan.steps:
                new_steps = list(last_plan.steps)
                last_step = new_steps[-1]
                new_targets = [
                    c for c in last_step.target_columns if c.name.lower() != exact_col.lower()
                ]
                new_steps[-1] = last_step.model_copy(update={"target_columns": new_targets})
                mutated_plan = last_plan.model_copy(update={"steps": new_steps})
                return mutated_plan, f"Removed column {exact_col}."

        # 6. Break that down by X
        match = self._breakdown_pattern.search(msg)
        if match:
            col_name = match.group(1)
            exact_col = self._find_exact_column(col_name, dataset_columns)
            if not exact_col:
                return None, None

            # For each step, apply group_by
            new_steps = []
            for step in last_plan.steps:
                # If it's a simple aggregation, we can convert it to group_agg
                op = step.operation
                if op in (
                    OperationType.SUM,
                    OperationType.MEAN,
                    OperationType.MEDIAN,
                    OperationType.COUNT,
                    OperationType.MIN_MAX,
                ):
                    op = OperationType.GROUP_AGG
                new_step = step.model_copy(
                    update={"operation": op, "group_by": [ColumnRef(name=exact_col)]}
                )
                new_steps.append(new_step)
            mutated_plan = last_plan.model_copy(update={"steps": new_steps})
            return mutated_plan, f"Grouped by {exact_col}."

        return None, None

    def _find_exact_column(self, name: str, columns: list[str]) -> str | None:
        """Case-insensitive exact match against dataset columns."""
        for col in columns:
            if col.lower() == name.lower():
                return col
        return None
