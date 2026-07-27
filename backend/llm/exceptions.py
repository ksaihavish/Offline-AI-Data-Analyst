"""LLM-specific exceptions."""


class LLMError(Exception):
    """Base exception for LLM operations."""

    pass


class BudgetExceededError(LLMError):
    """Raised when the number of LLM calls exceeds the permitted maximum."""

    pass


class LLMTimeoutError(LLMError):
    """Raised when an LLM call times out."""

    pass


class LLMParseError(LLMError):
    """Raised when the LLM response cannot be parsed into JSON."""

    pass
