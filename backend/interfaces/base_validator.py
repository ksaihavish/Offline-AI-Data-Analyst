"""Abstract base class for the Validator stage."""

from abc import ABC, abstractmethod

from backend.models.plan import Plan
from backend.models.profile import DatasetProfile
from backend.models.result import DroppedRef


class BaseValidator(ABC):
    """Contract for validating a Plan against the dataset profile."""

    @abstractmethod
    def validate(self, plan: Plan, profile: DatasetProfile) -> tuple[Plan, list[DroppedRef]]:
        """Validate the plan; return a cleaned plan and list of dropped references."""
        ...
