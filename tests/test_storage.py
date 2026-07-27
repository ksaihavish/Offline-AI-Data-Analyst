"""Tests for the Storage layer."""

from pathlib import Path

import pytest

from backend.storage.exceptions import CorruptFileError, UnsupportedFormatError
from backend.storage.repository import LocalRepository


def test_duplicate_registration(tmp_path: Path):
    """Test that registering the same file twice yields one dataset ID."""
    repo = LocalRepository(data_dir=tmp_path / "datasets")

    # Create dummy CSV
    csv_path = tmp_path / "test.csv"
    csv_path.write_text("a,b\n1,2\n3,4", encoding="utf-8")

    ids1 = repo.load(csv_path)
    ids2 = repo.load(csv_path)

    assert len(ids1) == 1
    assert len(ids2) == 1
    assert ids1[0] == ids2[0]

    # Check registry only has 1
    assert len(repo.list_datasets()) == 1


def test_renamed_txt_to_csv(tmp_path: Path):
    """Test magic bytes guard prevents renamed text file passing as ZIP/parquet."""
    repo = LocalRepository(data_dir=tmp_path / "datasets")

    # Create fake parquet file with CSV extension
    fake_csv = tmp_path / "fake.csv"
    with open(fake_csv, "wb") as f:
        f.write(b"PAR1\x00\x00some data")

    with pytest.raises(UnsupportedFormatError, match="Expected text file"):
        repo.load(fake_csv)


def test_empty_file(tmp_path: Path):
    """Test empty file returns typed error."""
    repo = LocalRepository(data_dir=tmp_path / "datasets")

    empty_csv = tmp_path / "empty.csv"
    empty_csv.touch()

    with pytest.raises(CorruptFileError, match="empty"):
        repo.load(empty_csv)


def test_json_reader(tmp_path: Path):
    """Test JSON reader works correctly."""
    repo = LocalRepository(data_dir=tmp_path / "datasets")
    json_path = tmp_path / "test.json"
    json_path.write_text('[{"a": 1, "b": 2}, {"a": 3, "b": 4}]', encoding="utf-8")

    ids = repo.load(json_path)
    assert len(ids) == 1
    df = repo.get_dataframe(ids[0])
    assert len(df) == 2
    assert repo.get_row_count(ids[0]) == 2
    assert "a" in repo.get_columns(ids[0])


def test_jsonl_reader(tmp_path: Path):
    """Test JSONL reader works correctly."""
    repo = LocalRepository(data_dir=tmp_path / "datasets")
    jsonl_path = tmp_path / "test.jsonl"
    jsonl_path.write_text('{"a": 1}\n{"a": 2}', encoding="utf-8")

    ids = repo.load(jsonl_path)
    df = repo.get_dataframe(ids[0])
    assert len(df) == 2


def test_invalid_json(tmp_path: Path):
    """Test invalid JSON returns CorruptFileError or UnsupportedFormatError."""
    repo = LocalRepository(data_dir=tmp_path / "datasets")
    json_path = tmp_path / "invalid.json"
    json_path.write_text('{"a": 1}', encoding="utf-8")  # Not an array

    with pytest.raises(UnsupportedFormatError):
        repo.load(json_path)
