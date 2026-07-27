"""Abstract base class for LLM client interactions."""

from abc import ABC, abstractmethod
from typing import Any


class BaseLLMClient(ABC):
    """Contract for all LLM client implementations."""

    @abstractmethod
    async def generate(self, prompt: str, system: str | None = None) -> str:
        """Send a prompt and return the raw text response."""
        ...

    @abstractmethod
    async def generate_json(self, prompt: str, system: str | None = None) -> dict[str, Any]:
        """Send a prompt and return a parsed JSON response."""
        ...

    @abstractmethod
    def get_call_count(self) -> int:
        """Return the total number of LLM calls made in this session."""
        ...

    @abstractmethod
    def reset_call_count(self) -> None:
        """Reset the per-turn call counter to zero."""
        ...
