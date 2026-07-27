"""Abstract base class for the Planner stage."""

from abc import ABC, abstractmethod

from backend.models.conversation import ConversationContext
from backend.models.plan import Plan
from backend.models.profile import DatasetProfile


class BasePlanner(ABC):
    """Contract for translating user intent into an execution Plan."""

    @abstractmethod
    async def create_plan(
        self,
        message: str,
        context: ConversationContext,
        profile: DatasetProfile,
    ) -> Plan:
        """Interpret the user message and return a structured Plan."""
        ...
