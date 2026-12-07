"""Deterministic decoding for source files from local paths and Git objects."""

from __future__ import annotations

import codecs
import functools
import locale
import sys


class BinarySourceTextError(ValueError):
    """Raised when an index candidate contains a binary NUL byte."""


def _is_utf8_alias(encoding: str) -> bool:
    try:
        return codecs.lookup(encoding).name == "utf-8"
    except LookupError:
        return False


def decode_source_bytes(content: bytes, legacy_encoding: str | None = None) -> str:
    """Decode source text without dropping legacy-encoded repositories.

    Order: UTF-8 (BOM tolerated), then ``legacy_encoding`` when given (and not a UTF-8
    alias), then cp1252, then latin-1. ``None`` keeps the Western-only behaviour that
    Public Code relies on.
    """

    if b"\x00" in content:
        raise BinarySourceTextError("source content contains a NUL byte")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    if legacy_encoding and not _is_utf8_alias(legacy_encoding):
        try:
            return content.decode(legacy_encoding)
        except (UnicodeDecodeError, LookupError):
            pass
    try:
        return content.decode("cp1252")
    except UnicodeDecodeError:
        return content.decode("latin-1")


@functools.cache
def local_legacy_encoding() -> str | None:
    """The machine's ANSI code page on Windows (what MATLAB/Notepad write), else None.

    Chinese Windows reports cp936; gb18030 is its superset, so it is returned instead.
    """

    if sys.platform != "win32":
        return None
    try:
        if hasattr(locale, "getencoding"):
            name = locale.getencoding()
        else:
            import ctypes

            name = "cp%d" % ctypes.windll.kernel32.GetACP()
    except Exception:
        return None
    if not name:
        return None
    if name.lower().replace("-", "").replace("_", "") in {"cp936", "gbk", "gb2312"}:
        return "gb18030"
    return name


def read_source_file(path: str) -> str:
    """Read one source file; newlines are translated exactly like text mode.

    Raises ``BinarySourceTextError`` on a NUL byte and ``OSError`` on I/O failure.
    """

    with open(path, "rb") as handle:
        data = handle.read()
    text = decode_source_bytes(data, local_legacy_encoding())
    return text.replace("\r\n", "\n").replace("\r", "\n")
