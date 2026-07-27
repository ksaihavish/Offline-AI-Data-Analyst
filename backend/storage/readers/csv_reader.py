"""CSV/TSV/TXT format reader."""

import csv
from pathlib import Path
from typing import Any

import polars as pl

from backend.interfaces.base_reader import BaseReader
from backend.storage.date_coercion import coerce_date_columns
from backend.storage.exceptions import CorruptFileError, RowLimitExceededError


class CSVReader(BaseReader):
    """Reader for delimited text files."""

    def can_read(self, path: Path) -> bool:
        return path.suffix.lower() in (".csv", ".tsv", ".txt")

    def read(self, path: Path, max_rows: int, **kwargs: Any) -> pl.DataFrame:
        if not path.is_file() or path.stat().st_size == 0:
            raise CorruptFileError("File is empty or not found.")

        # Read first 8KB to sniff
        with open(path, "rb") as f:
            raw_data = f.read(8192)

        encoding = "utf-8"
        if raw_data.startswith(b"\xef\xbb\xbf"):
            encoding = "utf-8-sig"
        else:
            try:
                raw_data.decode("utf-8")
            except UnicodeDecodeError:
                encoding = "latin-1"

        text_data = raw_data.decode(encoding, errors="replace")

        try:
            sniffer = csv.Sniffer()
            dialect = sniffer.sniff(text_data, delimiters=",;\t|")
            delimiter = dialect.delimiter
        except csv.Error:
            # Fallback if sniffing fails
            delimiter = ","

        try:
            df = (
                pl.scan_csv(
                    path,
                    separator=delimiter,
                    infer_schema_length=1000,
                    ignore_errors=True,
                    # Without this every date arrives as a string, the Profiler
                    # types it CATEGORICAL, and the whole temporal path — is_time,
                    # line charts, anomaly charts, time_resample — is unreachable
                    # for CSV, which is the format most datasets arrive in.
                    try_parse_dates=True,
                    encoding="utf8" if encoding == "utf-8-sig" else "utf8-lossy",
                )
                .head(max_rows + 1)
                .collect()
            )
        except Exception as e:
            raise CorruptFileError(f"Failed to parse CSV: {e}") from e

        if len(df) > max_rows:
            raise RowLimitExceededError(f"Dataset exceeds MAX_ROWS limit of {max_rows}")

        # scan_csv's try_parse_dates only handles ISO-ish dates; coerce the
        # common non-ISO formats (M/D/YYYY, etc.) so temporal analysis works.
        return coerce_date_columns(df)
