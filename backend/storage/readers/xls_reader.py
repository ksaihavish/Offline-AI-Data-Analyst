"""Legacy XLS format reader."""

import tempfile
from pathlib import Path
from typing import Any

import openpyxl
import polars as pl
import xlrd

from backend.interfaces.base_reader import BaseReader
from backend.storage.exceptions import CorruptFileError
from backend.storage.readers.xlsx_reader import XLSXReader


class XLSReader(BaseReader):
    """Reader for legacy Excel XLS files.

    Converts to XLSX on the fly, then delegates to XLSXReader.
    """

    def can_read(self, path: Path) -> bool:
        return path.suffix.lower() == ".xls"

    def _convert_to_xlsx(self, path: Path, temp_path: Path) -> None:
        """Convert XLS to XLSX using xlrd and openpyxl."""
        try:
            xls_wb = xlrd.open_workbook(str(path))
            xlsx_wb = openpyxl.Workbook()
            xlsx_wb.remove(xlsx_wb.active)  # Remove default sheet

            for sheet_index in range(xls_wb.nsheets):
                xls_sheet = xls_wb.sheet_by_index(sheet_index)

                # Check visibility if possible (xlrd has visibility in sheet.visibility)
                # visibility == 0 means visible
                if xls_sheet.visibility != 0:
                    continue

                xlsx_sheet = xlsx_wb.create_sheet(title=xls_sheet.name)

                for row in range(xls_sheet.nrows):
                    for col in range(xls_sheet.ncols):
                        xlsx_sheet.cell(row=row + 1, column=col + 1).value = xls_sheet.cell_value(
                            row, col
                        )

            xlsx_wb.save(str(temp_path))
        except Exception as e:
            raise CorruptFileError(f"Failed to convert XLS to XLSX: {e}") from e

    def get_metadata(self, path: Path) -> dict[str, Any]:
        """Convert and get metadata."""
        if not path.is_file() or path.stat().st_size == 0:
            raise CorruptFileError("File is empty or not found.")

        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            temp_path = Path(tmp.name)

        try:
            self._convert_to_xlsx(path, temp_path)
            reader = XLSXReader()
            return reader.get_metadata(temp_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def read(self, path: Path, max_rows: int, **kwargs: Any) -> pl.DataFrame:
        if not path.is_file() or path.stat().st_size == 0:
            raise CorruptFileError("File is empty or not found.")

        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            temp_path = Path(tmp.name)

        try:
            self._convert_to_xlsx(path, temp_path)
            reader = XLSXReader()
            return reader.read(temp_path, max_rows, **kwargs)
        finally:
            if temp_path.exists():
                temp_path.unlink()
