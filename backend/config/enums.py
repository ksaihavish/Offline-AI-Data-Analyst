"""Application-wide enumerations.

Used instead of magic strings throughout the codebase.
"""

from enum import StrEnum, unique


@unique
class ChartType(StrEnum):
    """Supported chart types."""

    LINE = "line"
    BAR = "bar"
    DONUT = "donut"
    SCATTER = "scatter"
    ANOMALY = "anomaly"


@unique
class OperationType(StrEnum):
    """Supported analytical operations."""

    SUM = "sum"
    MEAN = "mean"
    MEDIAN = "median"
    COUNT = "count"
    MIN_MAX = "min_max"
    GROUP_AGG = "group_agg"
    FILTER_ROWS = "filter_rows"
    TOP_N = "top_n"
    TIME_RESAMPLE = "time_resample"
    PCT_CHANGE = "pct_change"
    CORRELATION = "correlation"
    OUTLIERS_IQR = "outliers_iqr"
    DISTRIBUTION = "distribution"


@unique
class DType(StrEnum):
    """Logical data types for column profiling."""

    DATE = "date"
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    IDENTIFIER = "identifier"
    FREE_TEXT = "free_text"
    UNKNOWN = "unknown"


@unique
class DropReason(StrEnum):
    """Reasons a plan step may be dropped by the Validator."""

    COLUMN_NOT_FOUND = "column_not_found"
    TYPE_MISMATCH = "type_mismatch"
    UNSUPPORTED_OPERATION = "unsupported_operation"
    EMPTY_RESULT = "empty_result"
    AMBIGUOUS_REFERENCE = "ambiguous_reference"
    CIRCULAR_DEPENDENCY = "circular_dependency"
    EXCEEDS_ROW_LIMIT = "exceeds_row_limit"
    NUMERIC_LITERAL_IN_REF = "numeric_literal_in_ref"
    INVALID_AGGREGATION = "invalid_aggregation"
    MISSING_REQUIRED_FIELD = "missing_required_field"


@unique
class IntentClass(StrEnum):
    """Classified intent of a user message."""

    ANALYSIS = "analysis"
    FOLLOW_UP = "follow_up"
    CLARIFICATION = "clarification"
    META = "meta"
    CHITCHAT = "chitchat"
    OUT_OF_SCOPE = "out_of_scope"
    UNKNOWN = "unknown"


@unique
class TurnRole(StrEnum):
    """Role of a conversation turn."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
