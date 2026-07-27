"""JSON format reader."""

import json
from pathlib import Path
from typing import Any

import polars as pl

from backend.interfaces.base_reader import BaseReader
from backend.storage.exceptions import (
    CorruptFileError,
    RowLimitExceededError,
    UnsupportedFormatError,
)


class JSONReader(BaseReader):
    """Reader for JSON files (array-of-objects only)."""

    def can_read(self, path: Path) -> bool:
        return path.suffix.lower() == ".json"

    def read(self, path: Path, max_rows: int, **kwargs: Any) -> pl.DataFrame:
        if not path.is_file() or path.stat().st_size == 0:
            raise CorruptFileError("File is empty or not found.")

        # Read the file to check its shape first
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise CorruptFileError(f"Invalid JSON: {e}") from e

        if not isinstance(data, list):
            raise UnsupportedFormatError(
                "JSON file must contain an array of objects at the root level."
            )

        if len(data) > 0 and not isinstance(data[0], dict):
            raise UnsupportedFormatError(
                "JSON file must contain an array of objects at the root level."
            )

        if len(data) > max_rows:
            raise RowLimitExceededError(f"Dataset exceeds MAX_ROWS limit of {max_rows}")

        try:
            df = pl.DataFrame(data)
        except Exception as e:
            raise CorruptFileError(f"Failed to parse JSON into dataset: {e}") from e

        return df
