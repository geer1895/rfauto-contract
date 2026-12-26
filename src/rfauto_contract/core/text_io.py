"""BOM-aware text decoding helpers for UTF-32/UTF-16/UTF-8 artifacts."""

from __future__ import annotations

import codecs
from pathlib import Path

# Ordered longest-prefix first because UTF-32 LE BOM starts with UTF-16 LE BOM bytes.
_BOMS: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF32_LE, "utf-32-le"),
    (codecs.BOM_UTF32_BE, "utf-32-be"),
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
    (codecs.BOM_UTF8, "utf-8"),
)


def decode_text_bytes(raw: bytes, *, errors: str = "strict") -> str:
    """Decode raw bytes honoring UTF-32 LE/BE, UTF-16 LE/BE, and UTF-8 BOMs."""
    for bom, encoding in _BOMS:
        if raw.startswith(bom):
            return raw[len(bom) :].decode(encoding, errors=errors)
    return raw.decode("utf-8", errors=errors)


def read_text_auto(path: Path, *, errors: str = "strict") -> str:
    """Read a text file with automatic BOM detection (defaulting to UTF-8)."""
    return decode_text_bytes(Path(path).read_bytes(), errors=errors)
