"""Magic bytes detection for file format validation."""

from pathlib import Path

from backend.storage.exceptions import UnsupportedFormatError

_MAGIC_BYTES = {
    "zip": b"PK\x03\x04",
    "xls": b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",
    "parquet": b"PAR1",
}


def check_magic_bytes(path: Path) -> None:
    """Verify that a file's content matches its extension.

    Raises:
        UnsupportedFormatError: If the extension and content disagree.
    """
    ext = path.suffix.lower().lstrip(".")
    if not path.is_file() or path.stat().st_size == 0:
        return

    with open(path, "rb") as f:
        head = f.read(8)

    # xlsx is a ZIP file
    if ext == "xlsx":
        if not head.startswith(_MAGIC_BYTES["zip"]):
            raise UnsupportedFormatError(
                "Expected xlsx file, but magic bytes indicate a different format."
            )
    # legacy xls
    elif ext == "xls":
        if not head.startswith(_MAGIC_BYTES["xls"]):
            raise UnsupportedFormatError(
                "Expected xls file, but magic bytes indicate a different format."
            )
    # parquet
    elif ext == "parquet":
        if not head.startswith(_MAGIC_BYTES["parquet"]):
            raise UnsupportedFormatError(
                "Expected parquet file, but magic bytes indicate a different format."
            )
    # json / jsonl / ndjson
    elif ext in ("json", "jsonl", "ndjson"):
        # Just check it's text and starts with a valid JSON char or whitespace
        first_char = head[:1]
        valid_json_starts = (b"{", b"[", b" ", b"\t", b"\n", b"\r", b'"')
        # If it starts with PK, it's a zip/xlsx; otherwise let parsing decide.
        if (
            first_char not in valid_json_starts
            and head.strip()
            and head.startswith(_MAGIC_BYTES["zip"])
        ):
            raise UnsupportedFormatError("Expected json, but found zip/xlsx.")
    # csv / tsv / txt
    elif ext in ("csv", "tsv", "txt"):
        if head.startswith(_MAGIC_BYTES["zip"]):
            raise UnsupportedFormatError("Expected text file, but found zip/xlsx.")
        if head.startswith(_MAGIC_BYTES["xls"]):
            raise UnsupportedFormatError("Expected text file, but found legacy xls.")
        if head.startswith(_MAGIC_BYTES["parquet"]):
            raise UnsupportedFormatError("Expected text file, but found parquet.")
