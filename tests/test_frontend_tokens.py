"""Snapshot test: tokens.css is the ONLY frontend file containing hex colors.

Enforces the design rule that every component references design tokens via
var(); no component may hard-code a colour.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parent.parent / "frontend" / "src"
_HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")
_TOKENS = "tokens.css"


def _source_files() -> list[Path]:
    files: list[Path] = []
    for ext in ("*.css", "*.ts", "*.tsx"):
        files.extend(_SRC.rglob(ext))
    return files


@pytest.mark.skipif(not _SRC.exists(), reason="frontend not present")
def test_only_tokens_css_contains_hex_colors():
    offenders: list[str] = []
    tokens_seen = False
    for path in _source_files():
        text = path.read_text(encoding="utf-8")
        # A hex literal that is a colour, not a URL fragment like "#/components".
        has_hex = any(text[m.start() - 1 : m.start()] != "/" for m in _HEX.finditer(text))
        if not has_hex:
            continue
        if path.name == _TOKENS:
            tokens_seen = True
        else:
            offenders.append(str(path.relative_to(_SRC)))

    assert tokens_seen, "tokens.css must define the palette with hex colours"
    assert not offenders, f"hex colours must live only in tokens.css, found in: {offenders}"


@pytest.mark.skipif(not _SRC.exists(), reason="frontend not present")
def test_tokens_defines_spacing_and_series_ramp():
    tokens = (_SRC / "styles" / _TOKENS).read_text(encoding="utf-8")
    assert "--space-1: 4px" in tokens, "spacing scale must be 4px-based"
    for i in range(1, 7):
        assert f"--series-{i}:" in tokens, f"missing series colour --series-{i}"
