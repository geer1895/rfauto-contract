"""BOM-aware and progressive-encoding text decoding helpers."""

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

# Progressive fallback order for Touchstone / TS 2.1 / CITIfile / MDIF artifacts.
PROGRESSIVE_ENCODINGS: tuple[str, ...] = ("gb18030", "latin-1")


def decode_text_bytes(
    raw: bytes,
    *,
    errors: str = "strict",
    fallback_encodings: tuple[str, ...] = (),
) -> str:
    """Decode raw bytes honoring BOMs, with optional progressive fallback encodings."""
    for bom, encoding in _BOMS:
        if raw.startswith(bom):
            return raw[len(bom) :].decode(encoding, errors=errors)
    if fallback_encodings:
        for encoding in ("utf-8", *fallback_encodings):
            try:
                return raw.decode(encoding, errors="strict")
            except UnicodeDecodeError:
                continue
    return raw.decode("utf-8", errors=errors)


def read_text_auto(
    path: Path,
    *,
    errors: str = "strict",
    fallback_encodings: tuple[str, ...] = (),
) -> str:
    """Read a text file with automatic BOM detection and optional fallback encodings."""
    return decode_text_bytes(
        Path(path).read_bytes(),
        errors=errors,
        fallback_encodings=fallback_encodings,
    )
