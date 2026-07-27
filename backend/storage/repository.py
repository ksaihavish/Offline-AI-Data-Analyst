"""Local storage repository."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, cast

import polars as pl

from backend.config.constants import DATASET_DIR, MAX_ROWS
from backend.interfaces.base_repository import BaseRepository
from backend.storage.exceptions import DatasetNotFoundError, UnsupportedFormatError
from backend.storage.magic_bytes import check_magic_bytes
from backend.storage.readers.csv_reader import CSVReader
from backend.storage.readers.json_reader import JSONReader
from backend.storage.readers.ndjson_reader import NDJSONReader
from backend.storage.readers.parquet_reader import ParquetReader
from backend.storage.readers.xls_reader import XLSReader
from backend.storage.readers.xlsx_reader import XLSXReader

READERS = [
    CSVReader(),
    XLSXReader(),
    XLSReader(),
    JSONReader(),
    NDJSONReader(),
    ParquetReader(),
]


class LocalRepository(BaseRepository):
    """Local file-based dataset repository."""

    def __init__(self, data_dir: Path = DATASET_DIR):
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.registry_file = self.data_dir / "registry.json"

        # In-memory cache of dataframes
        self._dataframes: dict[str, pl.DataFrame] = {}
        self._registry = self._load_registry()

    def _load_registry(self) -> dict[str, dict[str, Any]]:
        if not self.registry_file.exists():
            return {}
        try:
            with open(self.registry_file, encoding="utf-8") as f:
                return cast(dict[str, dict[str, Any]], json.load(f))
        except Exception:
            return {}

    def _save_registry(self) -> None:
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(self._registry, f)

    def _compute_hash(self, path: Path) -> str:
        """Compute SHA-256 of file contents."""
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(8192):
                hasher.update(chunk)
        return hasher.hexdigest()

    def load(self, path: Path) -> list[str]:
        """Load a file, register it, and return dataset IDs."""
        path = Path(path)
        if not path.is_file():
            raise DatasetNotFoundError(f"File not found: {path}")

        # Magic bytes guard
        check_magic_bytes(path)

        # Find reader
        reader = None
        for r in READERS:
            if r.can_read(path):
                reader = r
                break

        if not reader:
            raise UnsupportedFormatError(f"No reader found for {path.suffix}")

        content_hash = self._compute_hash(path)
        metadata = reader.get_metadata(path)
        sheets = metadata.get("sheets", [None])

        dataset_ids = []
        for sheet in sheets:
            # ID is content_hash + sheet_name if sheet exists
            dataset_id = content_hash
            if sheet:
                dataset_id = f"{content_hash}_{sheet}"

            # If already registered and we have it, skip reading
            # Wait, we need to read it into memory if not loaded
            if dataset_id not in self._registry:
                # Copy file to DATASET_DIR
                dest_path = self.data_dir / f"{content_hash}{path.suffix}"
                if not dest_path.exists():
                    shutil.copy2(path, dest_path)

                self._registry[dataset_id] = {
                    "hash": content_hash,
                    "original_name": path.name,
                    "path": str(dest_path),
                    "sheet": sheet,
                }
                self._save_registry()

            dataset_ids.append(dataset_id)

            # Read into memory
            if dataset_id not in self._dataframes:
                entry = self._registry[dataset_id]
                read_kwargs = {}
                if entry["sheet"]:
                    read_kwargs["sheet_name"] = entry["sheet"]

                df = reader.read(Path(entry["path"]), MAX_ROWS, **read_kwargs)
                self._dataframes[dataset_id] = df

        return dataset_ids

    def get_columns(self, dataset_id: str) -> list[str]:
        if dataset_id not in self._dataframes:
            raise DatasetNotFoundError(f"Dataset {dataset_id} not loaded.")
        return self._dataframes[dataset_id].columns

    def get_row_count(self, dataset_id: str) -> int:
        if dataset_id not in self._dataframes:
            raise DatasetNotFoundError(f"Dataset {dataset_id} not loaded.")
        return len(self._dataframes[dataset_id])

    def get_dataframe(self, dataset_id: str) -> pl.DataFrame:
        if dataset_id not in self._dataframes:
            # Try to load it if it's in the registry
            if dataset_id in self._registry:
                entry = self._registry[dataset_id]
                path = Path(entry["path"])

                # Find reader
                reader = None
                for r in READERS:
                    if r.can_read(path):
                        reader = r
                        break

                if reader:
                    read_kwargs = {}
                    if entry["sheet"]:
                        read_kwargs["sheet_name"] = entry["sheet"]
                    df = reader.read(path, MAX_ROWS, **read_kwargs)
                    self._dataframes[dataset_id] = df
                    return df

            raise DatasetNotFoundError(f"Dataset {dataset_id} not loaded.")
        return self._dataframes[dataset_id].clone()

    def list_datasets(self) -> list[str]:
        return list(self._registry.keys())
