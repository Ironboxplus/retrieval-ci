"""Pure-Python code snippet chunker for backend API endpoints (Modules 4B & 5B).

Why NOT ``core/code_kb/chunker.py``:
  - ``core/code_kb/chunker.py`` imports ``chonkie`` / native ``tree_sitter_language_pack``
    in-process. Running native C parsers inside the FastAPI backend process violates
    AGENTS.md §2.4 (shared crash boundary with the serving process).

This chunker is 100% pure Python:
  1. Enforces a hard input cap (``MAX_SNIPPET_CHARS = 64_000``).
  2. Uses ``core/code_kb/symbols.py`` top-level ``SymbolDef`` spans when present, falling
     back to blank-line / line-window slicing (~1,500 non-whitespace chars per chunk).
  3. Passes emitted chunks through ``core/code_kb/vector_records.py::fit_records_to_budget``
     so minified, adversarial, or dense CJK snippets never exceed the BGE-M3 2048-token
     window and trigger ``InputTooLong``.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.code_kb.symbols import extract_file_symbols, normalize_language, normalize_newlines
from core.code_kb.vector_records import CodeChunkVectorRecord, fit_records_to_budget

MAX_SNIPPET_CHARS = 64_000
TARGET_CHUNK_NWS_CHARS = 1500
FALLBACK_WINDOW_LINES = 60
MIN_CHUNK_CHARS = 40


@dataclass(frozen=True)
class SnippetChunk:
    start_line: int
    end_line: int
    label: str
    code: str
    content: str
    language: str


def _nws_len(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


def chunk_code_snippet(
    code: str,
    *,
    language: str | None = None,
    rel_path: str = "snippet",
    max_chunks: int = 24,
) -> list[SnippetChunk]:
    """Split a raw code snippet into token-budget-safe chunks using pure Python only."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code snippet must be non-empty")
    if len(code) > MAX_SNIPPET_CHARS:
        raise ValueError(
            f"code snippet exceeds maximum length of {MAX_SNIPPET_CHARS:,} characters "
            f"(got {len(code):,})"
        )
    if max_chunks < 1:
        raise ValueError("max_chunks must be >= 1")

    lang = normalize_language(language, rel_path)
    normalized = normalize_newlines(code)
    lines = normalized.split("\n")
    n_lines = len(lines)

    syms = extract_file_symbols(normalized, language=lang, path=rel_path)
    top_defs = [d for d in syms.definitions if d.is_top_level]

    raw_spans: list[tuple[int, int, str]] = []
    if top_defs:
        # Build non-overlapping spans aligned to top-level symbol definitions, preserving
        # any substantial module header before the first definition.
        cursor = 1
        for d in sorted(top_defs, key=lambda item: (item.start_line, item.end_line)):
            s_ln = max(1, min(d.start_line, n_lines))
            e_ln = max(s_ln, min(d.end_line, n_lines))
            if e_ln < cursor:
                continue
            s_ln = max(s_ln, cursor)
            if s_ln > cursor:
                gap_text = "\n".join(lines[cursor - 1:s_ln - 1]).strip()
                if len(gap_text) >= MIN_CHUNK_CHARS:
                    raw_spans.append((cursor, s_ln - 1, ""))
            raw_spans.append((s_ln, e_ln, d.name))
            cursor = max(cursor, e_ln + 1)
        if cursor <= n_lines:
            tail_text = "\n".join(lines[cursor - 1:]).strip()
            if len(tail_text) >= MIN_CHUNK_CHARS:
                raw_spans.append((cursor, n_lines, ""))
    else:
        # Blank-line / fixed-line window slicing.
        start = 1
        acc_nws = 0
        for idx, line in enumerate(lines, start=1):
            acc_nws += _nws_len(line)
            span_len = idx - start + 1
            at_blank = not line.strip() and acc_nws >= TARGET_CHUNK_NWS_CHARS // 2
            at_cap = acc_nws >= TARGET_CHUNK_NWS_CHARS or span_len >= FALLBACK_WINDOW_LINES
            if at_blank or at_cap:
                raw_spans.append((start, idx, ""))
                start = idx + 1
                acc_nws = 0
        if start <= n_lines:
            raw_spans.append((start, n_lines, ""))

    records: list[CodeChunkVectorRecord] = []
    for ordinal, (s_ln, e_ln, label) in enumerate(raw_spans):
        slice_lines = list(lines[s_ln - 1:e_ln])
        while slice_lines and not slice_lines[0].strip():
            slice_lines.pop(0)
            s_ln += 1
        while slice_lines and not slice_lines[-1].strip():
            slice_lines.pop()
            e_ln -= 1
        if not slice_lines:
            continue
        chunk_code = "\n".join(slice_lines)
        header = f"# {label}\n" if label else ""
        records.append(CodeChunkVectorRecord(
            rel_path=rel_path,
            language=lang if lang != "generic" else None,
            start_line=s_ln,
            end_line=e_ln,
            label=label,
            content=f"{header}{chunk_code}",
            code=chunk_code,
            chunk_ordinal=ordinal,
        ))

    if not records:
        chunk_code = normalized.strip()
        records.append(CodeChunkVectorRecord(
            rel_path=rel_path,
            language=lang if lang != "generic" else None,
            start_line=1,
            end_line=n_lines,
            label="",
            content=chunk_code,
            code=chunk_code,
            chunk_ordinal=0,
        ))

    fitted = fit_records_to_budget(records)[:max_chunks]
    return [
        SnippetChunk(
            start_line=rec.start_line,
            end_line=rec.end_line,
            label=rec.label,
            code=rec.code,
            content=rec.content,
            language=rec.language or lang,
        )
        for rec in fitted
    ]
