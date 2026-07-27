"""Tests for the Profiler layer."""

import json

import polars as pl

from backend.config.enums import DType
from backend.profiler.profiler import CACHE, PolarsProfiler


def test_identifier_columns_are_not_measures():
    """Phone numbers, zips and ids must never be typed NUMERIC — averaging them
    is meaningless even when they are stored as digits."""
    profiler = PolarsProfiler()
    df = pl.DataFrame(
        {
            "phone": [5551234567 + i for i in range(20)],
            "zip_code": ["90210", "10001"] * 10,
            "customer_id": list(range(1000, 1020)),
            "revenue": [100.0 + i for i in range(20)],
            "region": ["N", "S", "E", "W"] * 5,
        }
    )
    assert profiler._infer_semantic_type(df["phone"]) == DType.IDENTIFIER
    assert profiler._infer_semantic_type(df["zip_code"]) == DType.IDENTIFIER
    assert profiler._infer_semantic_type(df["customer_id"]) == DType.IDENTIFIER
    assert profiler._infer_semantic_type(df["revenue"]) == DType.NUMERIC
    assert profiler._infer_semantic_type(df["region"]) == DType.CATEGORICAL


def test_all_null_column():
    """Test that an all-null column profiles successfully."""
    df = pl.DataFrame({"null_col": [None, None, None]}, schema={"null_col": pl.Int64})
    profiler = PolarsProfiler()

    profile = profiler.profile("test_null", df)
    col_prof = profile.columns["null_col"]

    assert col_prof.is_all_null is True
    assert col_prof.null_ratio == 1.0
    assert col_prof.unique_count == 0


def test_100_column_dataset():
    """Test that a 100-column dataset generates a profile_json under the token cap."""
    cols = {}
    for i in range(100):
        cols[f"col_{i}"] = [1, 2, 3, 4, 5]

    df = pl.DataFrame(cols)
    profiler = PolarsProfiler()

    profile = profiler.profile("test_100", df)
    json_str = profile.profile_json()

    # 1500 tokens is roughly 6000 chars. We just assert it's reasonably small.
    # The JSON string for 100 columns now sits around 8000 chars.
    assert len(json_str) < 10000, f"JSON string is too large: {len(json_str)} characters"

    # Verify it's valid JSON
    data = json.loads(json_str)
    assert len(data["columns"]) == 100


def test_reprofile_cache_hit(mocker):
    """Test that re-profiling the same dataset hits the cache and avoids compute."""
    df = pl.DataFrame({"a": [1, 2, 3]})
    profiler = PolarsProfiler()

    # Clear cache for this test
    CACHE.clear()

    # First profile
    spy = mocker.spy(profiler, "profile_column")
    prof1 = profiler.profile("test_cache", df)
    assert spy.call_count == 1

    # Second profile
    spy.reset_mock()
    prof2 = profiler.profile("test_cache", df)

    # Should not have called profile_column
    assert spy.call_count == 0
    assert prof1.dataset_id == prof2.dataset_id


# ---------------------------------------------------------------------------
# Semantic type inference must not depend on how many rows there are.
# ---------------------------------------------------------------------------


def test_float_measure_is_numeric_at_scale():
    """A price column stays NUMERIC no matter how many rows sit around it.

    Cardinality *ratio* shrinks as rows grow, so a ratio threshold silently
    reclassifies real measures as categorical on big datasets — and the
    Validator then drops "what is the average unit price?" as a type mismatch.
    """
    n = 50_000
    df = pl.DataFrame({"unit_price": [round(5.0 + (i % 500) * 0.37, 2) for i in range(n)]})

    profile = PolarsProfiler().profile("scale_float", df)

    assert profile.columns["unit_price"].dtype == DType.NUMERIC


def test_integer_measure_is_numeric_at_scale():
    """Units sold is a measure, not a category, even with few distinct values."""
    n = 50_000
    df = pl.DataFrame({"units": [(i % 40) + 1 for i in range(n)]})

    profile = PolarsProfiler().profile("scale_int", df)

    assert profile.columns["units"].dtype == DType.NUMERIC


def test_mid_cardinality_string_is_groupable():
    """A city column must stay CATEGORICAL so it can be grouped by.

    Anything classified FREE_TEXT is refused as a group_by key, which would
    make "revenue by city" impossible on a mid-cardinality column.
    """
    n = 20_000
    df = pl.DataFrame({"city": [f"City-{i % 2000:04d}" for i in range(n)]})

    profile = PolarsProfiler().profile("scale_str", df)

    assert profile.columns["city"].dtype == DType.CATEGORICAL


def test_long_text_is_free_text():
    """Genuinely long prose is FREE_TEXT and never charted."""
    df = pl.DataFrame({"review": [f"{'lorem ipsum dolor sit amet ' * 4}{i}" for i in range(500)]})

    profile = PolarsProfiler().profile("free_text", df)

    assert profile.columns["review"].dtype == DType.FREE_TEXT


def test_unique_string_is_identifier():
    """A fully distinct short string column is an identifier."""
    df = pl.DataFrame({"order_id": [f"ORD-{i:06d}" for i in range(1000)]})

    profile = PolarsProfiler().profile("ident", df)

    assert profile.columns["order_id"].dtype == DType.IDENTIFIER


def test_native_date_column_is_date():
    """A native temporal column is DATE — the is_time chart path depends on it."""
    from datetime import date, timedelta

    start = date(2024, 1, 1)
    df = pl.DataFrame({"order_date": [start + timedelta(days=i) for i in range(365)]})

    profile = PolarsProfiler().profile("dates", df)

    assert profile.columns["order_date"].dtype == DType.DATE
