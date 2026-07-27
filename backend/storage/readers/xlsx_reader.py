"""XLSX format reader."""

from pathlib import Path
from typing import Any

import openpyxl
import polars as pl

from backend.interfaces.base_reader import BaseReader
from backend.storage.exceptions import CorruptFileError, RowLimitExceededError


class XLSXReader(BaseReader):
    """Reader for Excel XLSX files."""

    def can_read(self, path: Path) -> bool:
        return path.suffix.lower() == ".xlsx"

    def get_metadata(self, path: Path) -> dict[str, Any]:
        """List visible sheets."""
        if not path.is_file() or path.stat().st_size == 0:
            raise CorruptFileError("File is empty or not found.")

        try:
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            visible_sheets = [
                sheet.title for sheet in wb.worksheets if sheet.sheet_state == "visible"
            ]
            wb.close()
            return {"sheets": visible_sheets}
        except Exception as e:
            raise CorruptFileError(f"Failed to read XLSX metadata: {e}") from e

    def read(self, path: Path, max_rows: int, **kwargs: Any) -> pl.DataFrame:
        if not path.is_file() or path.stat().st_size == 0:
            raise CorruptFileError("File is empty or not found.")

        sheet_name = kwargs.get("sheet_name")

        try:
            # We use openpyxl engine since it's in our deps and supports sheet selection
            df = pl.read_excel(
                path,
                sheet_name=sheet_name,
                engine="xlsx2csv",  # fast if available, else openpyxl
                read_options={"infer_schema_length": 1000},
            )
        except Exception:
            # Fallback to pure openpyxl if xlsx2csv/calamine is missing
            try:
                df = pl.read_excel(
                    path,
                    sheet_name=sheet_name,
                    engine="openpyxl",
                )
            except Exception as e2:
                raise CorruptFileError(f"Failed to parse XLSX: {e2}") from e2

        if len(df) > max_rows:
            # For excel, we can't easily limit rows before reading, so we enforce after
            raise RowLimitExceededError(f"Dataset exceeds MAX_ROWS limit of {max_rows}")

        return df
