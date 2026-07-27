"""Storage-specific exceptions."""


class StorageError(Exception):
    """Base exception for storage errors."""

    pass


class DatasetNotFoundError(StorageError):
    """Raised when a dataset ID cannot be found."""

    pass


class UnsupportedFormatError(StorageError):
    """Raised when a file format is not supported or incorrectly named."""

    pass


class CorruptFileError(StorageError):
    """Raised when a file is corrupt or cannot be parsed correctly."""

    pass


class RowLimitExceededError(StorageError):
    """Raised when a file exceeds the allowed row limit."""

    pass
