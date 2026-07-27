"""LLM Planner implementation."""

import logging

from pydantic import ValidationError

from backend.config.enums import OperationType
from backend.interfaces.base_llm_client import BaseLLMClient
from backend.interfaces.base_planner import BasePlanner
from backend.llm.exceptions import LLMError
from backend.llm.prompt_loader import load_prompt
from backend.models.conversation import ConversationContext
from backend.models.plan import ColumnRef, Plan, PlanStep
from backend.models.profile import DatasetProfile

logger = logging.getLogger(__name__)


class LLMPlanner(BasePlanner):
    """Uses an LLM to generate an execution plan."""

    def __init__(self, llm_client: BaseLLMClient):
        self._llm = llm_client

    def _get_fallback_plan(self, profile: DatasetProfile) -> Plan:
        """Return a safe fallback plan if the LLM fails."""
        # Find the top numeric column
        target = None
        for col_name, col_prof in profile.columns.items():
            if col_prof.dtype.value == "numeric":
                target = col_name
                break

        # If no numeric column, just grab the first column
        if not target and profile.columns:
            target = next(iter(profile.columns.keys()))

        step = PlanStep(
            operation=OperationType.MEAN,
            target_columns=[ColumnRef(name=target)] if target else [],
            description="Default fallback mean analysis",
        )
        return Plan(
            steps=[step],
            title="Fallback Analysis",
            explanation=(
                "The requested plan could not be generated. "
                "Falling back to a default distribution analysis."
            ),
        )

    async def create_plan(
        self,
        message: str,
        context: ConversationContext,
        profile: DatasetProfile,
    ) -> Plan:
        """Create a plan via the LLM or fallback on error."""
        prompt_template = load_prompt("planner")

        # We inject a simplified summary of the context to save tokens if needed,
        # but for now we just pass it as JSON.
        prompt = prompt_template.format(
            profile=profile.profile_json(),
            message=message,
            context=context.model_dump_json(
                exclude={"messages"}
            ),  # Exclude raw messages if we just want history
        )

        try:
            json_response = await self._llm.generate_json(prompt)
            # Pydantic validates the response against the schema
            return Plan.model_validate(json_response)
        except (LLMError, ValidationError) as e:
            logger.warning("Planner failed, returning fallback plan: %s", e)
            return self._get_fallback_plan(profile)
