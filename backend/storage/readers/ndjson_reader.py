"""NDJSON / JSONL format reader."""

from pathlib import Path
from typing import Any

import polars as pl

from backend.interfaces.base_reader import BaseReader
from backend.storage.exceptions import CorruptFileError, RowLimitExceededError


class NDJSONReader(BaseReader):
    """Reader for NDJSON/JSONL files (streamed)."""

    def can_read(self, path: Path) -> bool:
        return path.suffix.lower() in (".ndjson", ".jsonl")

    def read(self, path: Path, max_rows: int, **kwargs: Any) -> pl.DataFrame:
        if not path.is_file() or path.stat().st_size == 0:
            raise CorruptFileError("File is empty or not found.")

        try:
            df = pl.scan_ndjson(path).head(max_rows + 1).collect()
        except Exception as e:
            raise CorruptFileError(f"Failed to parse NDJSON: {e}") from e

        if len(df) > max_rows:
            raise RowLimitExceededError(f"Dataset exceeds MAX_ROWS limit of {max_rows}")

        return df
