"""Dataset Profiler implementation."""

import logging
import re
from typing import Any

import diskcache as dc
import polars as pl
from pydantic import ValidationError

from backend.config import constants
from backend.config.constants import CACHE_DIR
from backend.config.enums import DType
from backend.interfaces.base_profiler import BaseProfiler
from backend.models.profile import ColumnProfile, DatasetProfile

logger = logging.getLogger(__name__)


def _to_float(value: Any) -> float | None:
    """Coerce a Polars scalar aggregate to float, preserving None.

    Polars' min/max/mean/... are statically typed as a broad scalar union;
    for numeric columns the value is always a number, so this narrows once
    here instead of at every call site.
    """
    return float(value) if value is not None else None

PROFILER_VERSION = "v1.3"
CACHE = dc.Cache(str(CACHE_DIR / "profiler"))

# Substrings that always denote an identifier, never a measure — averaging a
# phone number or zip code is meaningless even when it is stored as digits.
_STRONG_IDENTIFIER_NAME = re.compile(
    r"(phone|mobile|fax|telephone|ssn|zip|postal|postcode|email|uuid|guid|isbn|imei|vin)",
    re.IGNORECASE,
)
# Final name token that always means identifier, whatever the cardinality:
# "Order ID" with duplicate ids is still an id, never a number to average.
_STRONG_ID_SUFFIX = {"id", "ids", "key", "keys", "uuid", "uuids", "guid", "guids"}
# Final token that means identifier ONLY when the column is also nearly
# all-distinct (e.g. order_number, product_code) — otherwise it may be a code.
_WEAK_ID_SUFFIX = {
    "code", "codes", "num", "nums", "number", "numbers", "acct", "account", "accounts",
}


def _name_tokens(name: str) -> list[str]:
    """Split a column name into lowercase tokens, breaking camelCase too.

    So "OrderID", "order_id" and "Order ID" all yield ["order", "id"].
    """
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    return re.sub(r"[^A-Za-z0-9]+", " ", spaced).lower().split()


class PolarsProfiler(BaseProfiler):
    """Vectorized dataset profiler using Polars."""

    def _infer_semantic_type(self, col: pl.Series) -> DType:
        """Infer the logical semantic type of a column.

        Rules:
        - date: native date/datetime type.
        - categorical: boolean, low-cardinality integer codes, or any string
          that is neither an identifier nor prose.
        - identifier: a string (or id-named number) that is nearly all distinct.
        - free_text: a string whose average length reads as prose.
        - numeric: any other integer/float.

        Deliberately free of cardinality-*ratio* tests for measures. A ratio
        threshold shrinks as the dataset grows: at a million rows a price
        column needs fifty thousand distinct values to stay "numeric", so
        real measures silently turn categorical on exactly the datasets that
        matter most, and the Validator then drops "average unit price" as a
        type mismatch. Type is a property of a column, not of its length.
        """
        dtype = col.dtype
        values = col.drop_nulls()
        n_unique = values.n_unique()
        length = len(values)
        cardinality_ratio = n_unique / length if length > 0 else 0.0

        if dtype in (pl.Date, pl.Datetime):
            return DType.DATE

        if dtype == pl.Boolean:
            return DType.CATEGORICAL

        tokens = _name_tokens(col.name)
        last_token = tokens[-1] if tokens else ""
        name_joined = " ".join(tokens)
        strong_id_name = last_token in _STRONG_ID_SUFFIX or bool(
            _STRONG_IDENTIFIER_NAME.search(name_joined)
        )
        weak_id_name = last_token in _WEAK_ID_SUFFIX
        high_cardinality = cardinality_ratio > constants.IDENTIFIER_MIN_CARDINALITY_RATIO

        if dtype in (pl.Utf8, pl.String):
            if length == 0:
                return DType.UNKNOWN
            if strong_id_name:
                return DType.IDENTIFIER
            avg_len = _to_float(values.str.len_bytes().mean()) or 0.0
            if avg_len > constants.FREE_TEXT_MIN_AVG_LENGTH:
                return DType.FREE_TEXT
            if high_cardinality or (weak_id_name and high_cardinality):
                return DType.IDENTIFIER
            # Everything else is a grouping key. Mid-cardinality strings must
            # land here: classifying "city" as free text would make
            # "revenue by city" un-groupable.
            return DType.CATEGORICAL

        if dtype.is_numeric():
            if length == 0:
                return DType.UNKNOWN
            # An id/key/phone/zip column is an identifier even when stored as
            # digits — and an "*_id" suffix wins regardless of how unique it is.
            if strong_id_name:
                return DType.IDENTIFIER
            if weak_id_name and high_cardinality:
                return DType.IDENTIFIER
            # Only whole numbers can be codes; a float is a measurement.
            if dtype.is_integer() and n_unique <= constants.NUMERIC_CODE_MAX_DISTINCT:
                return DType.CATEGORICAL
            return DType.NUMERIC

        return DType.UNKNOWN

    def profile_column(self, df: pl.DataFrame, column: str) -> ColumnProfile:
        col = df[column]
        row_count = len(col)

        # Base stats
        null_count = col.null_count()
        null_ratio = null_count / row_count if row_count > 0 else 0

        is_all_null = null_count == row_count
        if is_all_null:
            return ColumnProfile(
                name=column,
                dtype=DType.UNKNOWN,
                null_count=null_count,
                null_ratio=1.0,
                unique_count=0,
                cardinality_ratio=0.0,
                is_all_null=True,
            )

        n_unique = col.n_unique()
        cardinality_ratio = n_unique / row_count if row_count > 0 else 0
        semantic_type = self._infer_semantic_type(col)

        samples = col.drop_nulls().head(3).cast(pl.String).to_list()

        profile = ColumnProfile(
            name=column,
            dtype=semantic_type,
            null_count=null_count,
            null_ratio=null_ratio,
            unique_count=n_unique,
            cardinality_ratio=cardinality_ratio,
            sample_values=samples,
        )

        # Numeric stats and IQR outliers
        if semantic_type == DType.NUMERIC:
            # One pass for every scalar aggregate instead of eight separate
            # reductions over the column — the dominant cost when profiling
            # numeric-heavy datasets.
            stats = df.select(
                pl.col(column).min().alias("min"),
                pl.col(column).max().alias("max"),
                pl.col(column).mean().alias("mean"),
                pl.col(column).median().alias("median"),
                pl.col(column).std().alias("std"),
                (pl.col(column) < 0).any().alias("has_neg"),
                pl.col(column).quantile(0.25).alias("q1"),
                pl.col(column).quantile(0.75).alias("q3"),
            ).row(0, named=True)

            profile.min_value = _to_float(stats["min"])
            profile.max_value = _to_float(stats["max"])
            profile.mean = _to_float(stats["mean"])
            profile.median = _to_float(stats["median"])
            profile.std = _to_float(stats["std"])
            profile.has_negatives = bool(stats["has_neg"])

            # IQR outliers. Count via a streaming aggregation (no row is
            # materialised) and take only a capped sample of indices lazily —
            # the old path built the entire outlier frame just to count it,
            # which blows up on large, noisy columns.
            q1 = stats["q1"]
            q3 = stats["q3"]
            if q1 is not None and q3 is not None:
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                is_outlier = (pl.col(column) < lower_bound) | (pl.col(column) > upper_bound)

                profile.outlier_count = int(df.select(is_outlier.sum()).item() or 0)
                if profile.outlier_count > 0:
                    idx = (
                        df.lazy()
                        .with_row_index("idx")
                        .filter(is_outlier)
                        .select("idx")
                        .head(10)
                        .collect()
                    )
                    profile.outlier_indices = idx["idx"].to_list()

        elif semantic_type == DType.CATEGORICAL:
            top_df = col.value_counts(sort=True).head(5)
            # value_counts returns a struct or two columns depending on version.
            # Usually column name and 'count' or 'counts'.
            profile.top_values = top_df[column].cast(pl.String).to_list()

        elif semantic_type == DType.DATE:
            profile.min_date = str(col.min())
            profile.max_date = str(col.max())
            profile.is_monotonic_date = bool(col.is_sorted())

        return profile

    def profile(self, dataset_id: str, df: pl.DataFrame) -> DatasetProfile:
        cache_key = f"profile_{dataset_id}_{PROFILER_VERSION}"
        if cache_key in CACHE:
            try:
                # Return from cache
                cached_data = CACHE[cache_key]
                return DatasetProfile(**cached_data)
            except ValidationError:
                pass  # Model changed, re-profile

        columns = {}
        all_null_cols = []

        for col_name in df.columns:
            try:
                prof = self.profile_column(df, col_name)
                columns[col_name] = prof
                if prof.is_all_null:
                    all_null_cols.append(col_name)
            except Exception as e:
                logger.error(f"Error profiling column {col_name}: {e}")
                columns[col_name] = ColumnProfile(
                    name=col_name,
                    dtype=DType.UNKNOWN,
                    null_count=0,
                    null_ratio=0,
                    unique_count=0,
                    cardinality_ratio=0,
                    profile_error=True,
                )

        dataset_prof = DatasetProfile(
            dataset_id=dataset_id,
            row_count=len(df),
            column_count=len(df.columns),
            columns=columns,
            all_null_columns=all_null_cols,
        )

        # Save to cache
        CACHE[cache_key] = dataset_prof.model_dump()
        return dataset_prof
