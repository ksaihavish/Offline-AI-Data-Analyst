"""Non-ISO date strings must become real Date columns (temporal analysis)."""

from __future__ import annotations

import polars as pl

from backend.storage.date_coercion import coerce_date_columns


def test_us_slash_dates_are_coerced():
    df = pl.DataFrame(
        {
            "Order Date": ["5/28/2010", "12/1/2011", "1/15/2012"],
            "Region": ["North", "South", "East"],
            "Total Revenue": [100.0, 200.0, 300.0],
        }
    )
    out = coerce_date_columns(df)
    assert out["Order Date"].dtype == pl.Date
    # Non-date columns are untouched.
    assert out["Region"].dtype == pl.String
    assert out["Total Revenue"].dtype == pl.Float64


def test_iso_dates_are_coerced():
    df = pl.DataFrame({"d": ["2023-01-01", "2023-06-15", "2024-12-31"]})
    assert coerce_date_columns(df)["d"].dtype == pl.Date


def test_non_date_strings_are_left_alone():
    df = pl.DataFrame({"city": ["New York", "Los Angeles", "Chicago"]})
    assert coerce_date_columns(df)["city"].dtype == pl.String
