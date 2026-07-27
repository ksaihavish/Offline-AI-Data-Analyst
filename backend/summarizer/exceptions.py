"""Custom exceptions for the Summarizer and Guard stage."""


class InventedNumberError(ValueError):
    """Raised when the summary text contains numbers not present in the results or whitelist."""

    pass
