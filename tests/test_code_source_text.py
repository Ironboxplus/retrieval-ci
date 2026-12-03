import sys

import pytest

from core.code_kb.source_text import (
    BinarySourceTextError,
    decode_source_bytes,
    local_legacy_encoding,
    read_source_file,
)


def test_decode_source_bytes_prefers_utf8():
    assert decode_source_bytes("变量 = 1\n".encode("utf-8")) == "变量 = 1\n"


def test_decode_source_bytes_accepts_legacy_western_source_comments():
    source = "// Copyright Hervé Brönnimann\nint value = 1;\n"
    assert decode_source_bytes(source.encode("cp1252")) == source


def test_decode_source_bytes_rejects_nul_delimited_binary_content():
    with pytest.raises(BinarySourceTextError, match="NUL"):
        decode_source_bytes(b"int value = 1;\x00binary")


def test_decode_source_bytes_uses_explicit_legacy_encoding_before_cp1252():
    source = "% 中文注释\nfunction y = f(x)\n"
    assert decode_source_bytes(source.encode("gbk"), "gb18030") == source
    # Without the argument the Western fallbacks stay exactly as they were.
    assert decode_source_bytes(source.encode("gbk")) != source


def test_decode_source_bytes_ignores_utf8_alias_and_falls_back_to_cp1252():
    source = "// Hervé\n"
    assert decode_source_bytes(source.encode("cp1252"), "utf-8") == source
    assert decode_source_bytes(source.encode("cp1252"), "cp65001") == source


def test_decode_source_bytes_falls_back_when_legacy_encoding_cannot_decode():
    source = "// Hervé\n"
    # 0xE9 alone is an incomplete gb18030 sequence, so the Western fallback must win.
    assert decode_source_bytes(source.encode("cp1252"), "gb18030") == source
    assert decode_source_bytes(source.encode("cp1252"), "no-such-codec") == source


def test_read_source_file_matches_text_mode_for_utf8_crlf_and_lf(tmp_path):
    crlf = tmp_path / "crlf.m"
    lf = tmp_path / "lf.m"
    crlf.write_bytes("% 中文\r\nfunction y = f(x)\r\n  y = x;\r\nend\r\n".encode("utf-8"))
    lf.write_bytes("% 中文\nfunction y = f(x)\n  y = x;\nend\n".encode("utf-8"))
    for path in (crlf, lf):
        with open(path, encoding="utf-8") as handle:
            expected = handle.read()
        assert read_source_file(str(path)) == expected


def test_read_source_file_translates_lone_cr_like_text_mode(tmp_path):
    path = tmp_path / "cr.m"
    path.write_bytes(b"a = 1;\rb = 2;\r\nc = 3;\n")
    with open(path, encoding="utf-8") as handle:
        expected = handle.read()
    assert read_source_file(str(path)) == expected == "a = 1;\nb = 2;\nc = 3;\n"


def test_read_source_file_decodes_non_utf8_with_the_local_legacy_encoding(tmp_path):
    path = tmp_path / "gbk.m"
    path.write_bytes("% 中文注释\nx = 1;\n".encode("gbk"))
    legacy = local_legacy_encoding()
    assert read_source_file(str(path)) == decode_source_bytes(path.read_bytes(), legacy)
    if legacy == "gb18030":  # Chinese Windows code page: the GBK file must round-trip
        assert read_source_file(str(path)) == "% 中文注释\nx = 1;\n"


def test_local_legacy_encoding_is_none_off_windows_and_never_a_gbk_alias():
    legacy = local_legacy_encoding()
    if sys.platform != "win32":
        assert legacy is None
    else:
        assert legacy is None or legacy.lower() not in {"cp936", "gbk", "gb2312"}


def test_read_source_file_rejects_nul_bytes(tmp_path):
    path = tmp_path / "bin.m"
    path.write_bytes(b"x = 1;\x00\x01")
    with pytest.raises(BinarySourceTextError, match="NUL"):
        read_source_file(str(path))
