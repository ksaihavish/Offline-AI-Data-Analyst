"""Coerce string columns that hold dates into real Date columns.

Polars' ``try_parse_dates`` only recognises ISO-ish formats, so common real
inputs like ``M/D/YYYY`` arrive as strings — the Profiler then types them
CATEGORICAL and every temporal analysis (trends, resampling, line charts)
silently breaks. This detects a date column by trying a set of common formats
against a sample and casts the whole column when one clearly fits.
"""

from __future__ import annotations

import re

import polars as pl

# Tried in order; the first format that parses most of the sample wins. US
# month-first ordering is preferred for ambiguous values (these datasets are
# overwhelmingly US-formatted).
_DATE_FORMATS = (
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%m-%d-%Y",
    "%d-%m-%Y",
    "%m/%d/%y",
    "%d-%b-%Y",
    "%b %d %Y",
    "%d %b %Y",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
)

# Cheap pre-filter: a value worth trying looks like digits with / or - or a
# short month name — avoids running formats against obviously non-date columns.
_DATE_LIKE = re.compile(r"^\s*(\d{1,4}[/-]\d{1,2}[/-]\d{1,4}|\d{1,2}\s*[A-Za-z]{3})", re.ASCII)

_SAMPLE = 200
_THRESHOLD = 0.8


def coerce_date_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Return df with date-like string columns cast to Date."""
    casts = []
    for name in df.columns:
        if df[name].dtype != pl.String:
            continue
        sample = df[name].drop_nulls().head(_SAMPLE)
        if sample.is_empty():
            continue
        first = sample[0]
        if not isinstance(first, str) or not _DATE_LIKE.match(first):
            continue
        for fmt in _DATE_FORMATS:
            parsed = sample.str.to_date(fmt, strict=False)
            if parsed.drop_nulls().len() / sample.len() >= _THRESHOLD:
                casts.append(pl.col(name).str.to_date(fmt, strict=False).alias(name))
                break
    return df.with_columns(casts) if casts else df
