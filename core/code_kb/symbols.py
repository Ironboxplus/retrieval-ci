"""Pure-Python multi-language symbol, export, route, and call-site extraction.

Why this exists instead of relying on ``CodeChunk.label`` or native tree-sitter in the
backend:
  - ``core/code_kb/chunker.py::_label`` only captures the first matching keyword per
    chunk for display (Java ``public static void`` yields ``'static'``; Go methods,
    Rust ``pub(crate) fn``, C++/CUDA ``__global__`` yield ``''``; line shifts across
    chunk boundaries make live symbols appear/disappear).
  - Running native C tree-sitter parsers inside the FastAPI backend process violates
    the native crash-isolation rule (AGENTS.md §2.4).

This module is 100% pure Python:
  - Python uses stdlib ``ast.parse`` (exact multi-line signatures, decorators, routes,
    ``__all__``, and ``ast.Name(Load)`` same-file references excluding self-recursion),
    with a regex/scanner fallback when a split chunk has incomplete syntax.
  - JS/TS, Go, Rust, Java, and C/C++/CUDA use a newline-preserving token scanner that
    blanks comments and string/char literals without breaking Rust lifetimes (``'a``),
    C++14 digit separators (``1'000'000``), JS template interpolations (``${call()}``),
    or JS regex literals containing ``//`` (``/https?:\\/\\//``).
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterable, Sequence

# Generic names that are noisy for doc-staleness, test-gap, and dead-code tracking.
STOP_SYMBOL_NAMES: frozenset[str] = frozenset({
    "init", "main", "run", "close", "open", "start", "stop", "setup", "teardown",
    "build", "parse", "render", "update", "delete", "create", "get", "set", "put",
    "post", "patch", "head", "options", "list", "load", "save", "read", "write",
    "reset", "clear", "check", "valid", "validate", "handle", "process", "execute",
    "apply", "call", "forward", "backward", "step", "train", "eval", "predict",
    "encode", "decode", "format", "serialize", "deserialize", "to_dict", "from_dict",
    "to_json", "from_json", "clone", "copy", "merge", "split", "join", "count",
    "size", "length", "empty", "next", "prev", "first", "last", "default", "config",
    "helper", "utils", "index", "search", "query", "fetch", "send", "recv", "emit",
    "log", "debug", "info", "warn", "error", "static", "final", "public", "private",
    "protected", "const", "async", "export", "return", "struct", "class", "enum",
})

_NON_DECL_KEYWORDS: frozenset[str] = frozenset({
    "if", "else", "for", "while", "switch", "case", "catch", "try", "finally",
    "return", "sizeof", "decltype", "static_assert", "alignof", "typeof", "throw",
    "delete", "new", "do", "goto", "break", "continue", "namespace", "using",
    "typedef", "template", "typename", "operator", "require", "assert", "match",
    "select", "defer", "go", "chan", "package", "import", "from", "with", "yield",
})

_ENTRYPOINT_DECORATOR_PREFIXES: tuple[str, ...] = (
    "router.", "app.", "mcp.", "pytest.", "fixture", "event.", "classmethod",
    "staticmethod", "property", "validator", "field_validator", "model_validator",
    "overload", "abstractmethod", "register", "click.", "typer.", "celery.",
    "task", "route", "get", "post", "put", "patch", "delete", "api_route",
    "websocket", "lru_cache", "cached_property", "contextmanager", "asynccontextmanager",
    "dataclass", "override",
)

_ENTRYPOINT_NAME_PREFIXES: tuple[str, ...] = (
    "test_", "Test", "Benchmark", "Example", "register_", "build_", "create_",
    "init_", "setup_", "teardown_", "on_", "handle_", "make_",
)

_EXT_LANGUAGE: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".mts": "typescript", ".cts": "typescript", ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c", ".h": "c",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp",
    ".cu": "cuda", ".cuh": "cuda",
}

_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_ROUTE_RE = re.compile(
    r"""@(?:router|app)\.(?:get|post|put|patch|delete|api_route|route)\(\s*["']([^"']+)["']""",
)
_ENV_KEY_RE = re.compile(
    r"""(?:os\.environ\[\s*|os\.environ\.get\(\s*|os\.getenv\(\s*)["']([A-Z][A-Z0-9_]{5,})["']""",
)
_HTTP_ROUTE_METHODS = frozenset({"get", "post", "put", "patch", "delete", "api_route", "route"})


@dataclass(frozen=True)
class SymbolDef:
    """One extracted code definition."""
    name: str
    kind: str  # function | class | method | type | interface | const
    start_line: int
    end_line: int
    is_top_level: bool
    is_exported: bool = False
    is_entrypoint: bool = False
    decorators: tuple[str, ...] = ()
    routes: tuple[str, ...] = ()


@dataclass(frozen=True)
class FileSymbols:
    """Structured symbol inventory of one file (or stitched chunks of a file)."""
    language: str
    definitions: tuple[SymbolDef, ...]
    exports: frozenset[str]
    routes: tuple[str, ...]
    config_keys: tuple[str, ...]
    # Identifier -> set of 1-based line numbers where it appears as a non-definition reference
    # (blanked of comments/strings; Python uses AST Load names excluding keyword-arg names).
    reference_lines: dict[str, frozenset[int]]

    def snapshot_symbols(self, *, min_len: int = 5) -> list[str]:
        """Stable sorted symbol/route/config keys for Module 3 staleness snapshots."""
        out: set[str] = set()
        for d in self.definitions:
            if _is_trackable_symbol(d.name, min_len=min_len):
                out.add(d.name)
        for route in self.routes:
            if len(route) >= 3 and route.startswith("/"):
                out.add(route)
        for key in self.config_keys:
            if len(key) >= 6:
                out.add(key)
        return sorted(out)

    def has_same_file_reference(self, sym: SymbolDef) -> bool:
        """True if ``sym.name`` is referenced in this file OUTSIDE its own body span."""
        lines = self.reference_lines.get(sym.name)
        if not lines:
            return False
        return any(ln < sym.start_line or ln > sym.end_line for ln in lines)


def _is_trackable_symbol(name: str, *, min_len: int = 5) -> bool:
    if not name or len(name) < min_len:
        return False
    if name.startswith("__") and name.endswith("__"):
        return False
    if name.lower() in STOP_SYMBOL_NAMES:
        return False
    if name.startswith("test_") or name.startswith("Test"):
        return False
    return True


def normalize_language(language: str | None, path: str = "") -> str:
    """Resolve canonical language family from explicit payload language or file extension."""
    if language:
        low = language.strip().lower()
        if low in ("py", "python3"):
            return "python"
        if low in ("js", "jsx", "mjs", "cjs"):
            return "javascript"
        if low in ("ts", "tsx", "mts", "cts"):
            return "typescript"
        if low in ("golang",):
            return "go"
        if low in ("rs",):
            return "rust"
        if low in ("c++", "cxx", "cc"):
            return "cpp"
        if low in ("cu", "cuh"):
            return "cuda"
        if low in ("python", "javascript", "typescript", "go", "rust", "java", "c", "cpp", "cuda"):
            return low
    if path:
        ext = PurePosixPath(path.replace("\\", "/")).suffix.lower()
        if ext in _EXT_LANGUAGE:
            return _EXT_LANGUAGE[ext]
    return "generic"


def normalize_newlines(source: str) -> str:
    return source.replace("\r\n", "\n").replace("\r", "\n")


# ---------------------------------------------------------------------------
# Newline-preserving comment & string literal blanker (pure Python)
# ---------------------------------------------------------------------------

_REGEX_PREV_CHARS = frozenset("=(,[{:;!?&|+-*~^%<>")
_REGEX_PREV_WORDS = frozenset({
    "return", "case", "throw", "in", "of", "typeof", "void", "delete", "new", "yield", "await",
})


def _prev_sig_token_allows_js_regex(buf: list[str]) -> bool:
    i = len(buf) - 1
    while i >= 0 and buf[i] in (" ", "\t", "\n"):
        i -= 1
    if i < 0:
        return True
    ch = buf[i]
    if ch in _REGEX_PREV_CHARS:
        return True
    if ch.isalnum() or ch in ("_", "$"):
        end = i + 1
        while i >= 0 and (buf[i].isalnum() or buf[i] in ("_", "$")):
            i -= 1
        word = "".join(buf[i + 1:end])
        return word in _REGEX_PREV_WORDS
    return False


def strip_comments_and_strings(source: str, language: str) -> str:
    """Replace comment and string/char literal bytes with spaces, preserving ``\\n`` 1-to-1.

    Carefully preserves:
      - Rust lifetimes (``'a``, ``'static``) and raw strings (``r#"..."#``);
      - C++14 digit separators (``1'000'000``);
      - Go backtick raw strings (no backslash escaping);
      - JS/TS template literal interpolations (``${expr}`` kept active, text blanked);
      - JS/TS regex literals (``/https?:\\/\\//g`` blanked so ``//`` doesn't eat the line).
    """
    src = normalize_newlines(source)
    n = len(src)
    out: list[str] = []
    i = 0
    is_py = language == "python"
    is_js = language in ("javascript", "typescript")
    is_go = language == "go"
    is_rust = language == "rust"
    is_c_like = language in ("c", "cpp", "cuda")
    # Stack of remaining brace depths for active JS template literal `${...}` expressions
    template_expr_braces: list[int] = []

    def emit_blank(text: str) -> None:
        for c in text:
            out.append("\n" if c == "\n" else " ")

    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""

        # Resume JS template literal string tail when closing `}` of `${...}` is reached.
        if is_js and ch == "}" and template_expr_braces and template_expr_braces[-1] == 0:
            template_expr_braces.pop()
            out.append(" ")
            i += 1
            while i < n:
                tc = src[i]
                if tc == "\\" and i + 1 < n:
                    emit_blank(src[i:i + 2])
                    i += 2
                    continue
                if tc == "$" and i + 1 < n and src[i + 1] == "{":
                    out.append(" ")
                    out.append(" ")
                    template_expr_braces.append(0)
                    i += 2
                    break
                if tc == "`":
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if tc == "\n" else " ")
                i += 1
            continue

        if is_js and template_expr_braces:
            if ch == "{":
                template_expr_braces[-1] += 1
            elif ch == "}":
                template_expr_braces[-1] -= 1

        # Python comments and triple-quoted strings
        if is_py:
            if ch == "#":
                while i < n and src[i] != "\n":
                    out.append(" ")
                    i += 1
                continue
            if ch in ("'", '"'):
                triple = src[i:i + 3] in ("'''", '"""')
                quote = src[i:i + 3] if triple else ch
                qlen = len(quote)
                emit_blank(quote)
                i += qlen
                while i < n:
                    if not triple and src[i] == "\n":
                        # Single-line quote in a truncated chunk: never eat the rest of the file.
                        break
                    if src[i] == "\\" and i + 1 < n:
                        emit_blank(src[i:i + 2])
                        i += 2
                        continue
                    if src[i:i + qlen] == quote:
                        emit_blank(quote)
                        i += qlen
                        break
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
                continue
            out.append(ch)
            i += 1
            continue

        # Line comment //
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue

        # Block comment /* ... */ (Rust supports nested block comments)
        if ch == "/" and nxt == "*":
            depth = 1
            out.append(" ")
            out.append(" ")
            i += 2
            while i < n and depth > 0:
                if is_rust and src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    out.append(" ")
                    out.append(" ")
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    out.append(" ")
                    out.append(" ")
                    i += 2
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
            continue

        # JS/TS regex literal /.../flags
        if is_js and ch == "/" and nxt not in ("/", "*") and _prev_sig_token_allows_js_regex(out):
            j = i + 1
            in_class = False
            closed = False
            while j < n and src[j] != "\n":
                rc = src[j]
                if rc == "\\" and j + 1 < n and src[j + 1] != "\n":
                    j += 2
                    continue
                if rc == "[":
                    in_class = True
                elif rc == "]":
                    in_class = False
                elif rc == "/" and not in_class:
                    closed = True
                    j += 1
                    while j < n and src[j].isalpha():
                        j += 1
                    break
                j += 1
            if closed:
                emit_blank(src[i:j])
                i = j
                continue

        # Rust raw string r#"..."# / br#"..."#
        if is_rust and (
            (ch == "r" and nxt in ('"', "#"))
            or (ch == "b" and nxt == "r" and i + 2 < n and src[i + 2] in ('"', "#"))
        ):
            j = i + (2 if ch == "b" else 1)
            hashes = 0
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                closing = '"' + ("#" * hashes)
                end_pos = src.find(closing, j + 1)
                if end_pos != -1:
                    emit_blank(src[i:end_pos + len(closing)])
                    i = end_pos + len(closing)
                    continue

        # Go raw backtick string (no backslash escapes)
        if is_go and ch == "`":
            out.append(" ")
            i += 1
            while i < n:
                if src[i] == "`":
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            continue

        # JS/TS template literal `...${expr}...`
        if is_js and ch == "`":
            out.append(" ")
            i += 1
            while i < n:
                tc = src[i]
                if tc == "\\" and i + 1 < n:
                    emit_blank(src[i:i + 2])
                    i += 2
                    continue
                if tc == "$" and i + 1 < n and src[i + 1] == "{":
                    out.append(" ")
                    out.append(" ")
                    template_expr_braces.append(0)
                    i += 2
                    break
                if tc == "`":
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if tc == "\n" else " ")
                i += 1
            continue

        # Double-quoted string literal (Rust permits multi-line; other languages terminate at \n)
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                sc = src[i]
                if not is_rust and sc == "\n":
                    break
                if sc == "\\" and i + 1 < n:
                    emit_blank(src[i:i + 2])
                    i += 2
                    continue
                if sc == '"':
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if sc == "\n" else " ")
                i += 1
            continue

        # Single-quoted literal: careful with Rust lifetimes & C++14 digit separators!
        if ch == "'":
            if is_js:
                out.append(" ")
                i += 1
                while i < n:
                    sc = src[i]
                    if sc == "\n":
                        break
                    if sc == "\\" and i + 1 < n:
                        emit_blank(src[i:i + 2])
                        i += 2
                        continue
                    if sc == "'":
                        out.append(" ")
                        i += 1
                        break
                    out.append("\n" if sc == "\n" else " ")
                    i += 1
                continue
            if is_c_like and i > 0 and (src[i - 1].isdigit() or src[i - 1] in "abcdefABCDEF"):
                # C++14 digit separator e.g. 1'000'000 or 0xFF'FF
                out.append(" ")
                i += 1
                continue
            # Single-character / escaped char literal (C/C++/CUDA/Java/Go/Rust):
            # Must close on the same line within a tiny char-literal span; otherwise
            # it is a Rust lifetime like `'a` or `'static` -> keep intact.
            char_end = _match_char_literal_end(src, i)
            if char_end is not None:
                emit_blank(src[i:char_end])
                i = char_end
                continue
            out.append(ch)
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _match_char_literal_end(src: str, start: int) -> int | None:
    """If ``src[start]`` opens a char literal (e.g. ``'a'``, ``'\\n'``, ``'\\u{1f}'``),
    return the exclusive end index; return None for Rust lifetimes like ``'a``."""
    n = len(src)
    if start + 2 >= n:
        return None
    if src[start + 1] == "\\":
        # Escaped char literal: '\n', '\x7f', '\u1234', '\u{10ffff}'
        j = start + 2
        if j >= n or src[j] == "\n":
            return None
        j += 1
        while j < n and j - start <= 12 and src[j] not in ("'", "\n"):
            j += 1
        if j < n and src[j] == "'":
            return j + 1
        return None
    if src[start + 1] != "\n" and src[start + 1] != "'" and src[start + 2] == "'":
        return start + 3
    return None


# ---------------------------------------------------------------------------
# Python AST extraction (exact) + regex fallback
# ---------------------------------------------------------------------------

def _decorator_name(dec: ast.expr) -> str:
    if isinstance(dec, ast.Call):
        dec = dec.func
    try:
        return ast.unparse(dec)
    except Exception:
        return ""


def _decorator_is_entrypoint(dec_name: str) -> bool:
    low = dec_name.strip().lstrip("@")
    return any(low == p or low.startswith(p) or f".{p}" in low for p in _ENTRYPOINT_DECORATOR_PREFIXES)


def _name_is_entrypoint(name: str) -> bool:
    if name in ("main", "init", "setup", "teardown"):
        return True
    if name.startswith("__") and name.endswith("__"):
        return True
    if any(name.startswith(p) for p in _ENTRYPOINT_NAME_PREFIXES):
        return True
    if name.startswith("get_") and name.endswith("_service"):
        return True
    return False


def _extract_python_ast(source: str) -> FileSymbols | None:
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError, MemoryError, ValueError):
        return None

    exports: set[str] = set()
    routes: list[str] = []
    config_keys: list[str] = []
    definitions: list[SymbolDef] = []

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    if isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                        for elt in node.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                exports.add(elt.value)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "__all__":
                if isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                    for elt in node.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            exports.add(elt.value)

    def _collect_node_defs(body: Sequence[ast.stmt], *, top_level: bool) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decs = tuple(_decorator_name(d) for d in node.decorator_list)
                sym_routes: list[str] = []
                for d in node.decorator_list:
                    if isinstance(d, ast.Call) and d.args and isinstance(d.func, ast.Attribute):
                        if d.func.attr in _HTTP_ROUTE_METHODS:
                            owner_name = _decorator_name(d.func.value)
                            if owner_name.endswith(("router", "app")):
                                arg0 = d.args[0]
                                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                                    routes.append(arg0.value)
                                    sym_routes.append(arg0.value)
                is_entry = (
                    _name_is_entrypoint(node.name)
                    or any(_decorator_is_entrypoint(d) for d in decs)
                )
                lineno = int(getattr(node, "lineno", 1) or 1)
                end_lineno = int(getattr(node, "end_lineno", None) or lineno)
                definitions.append(SymbolDef(
                    name=node.name,
                    kind="function" if top_level else "method",
                    start_line=lineno,
                    end_line=end_lineno,
                    is_top_level=top_level,
                    is_exported=(node.name in exports),
                    is_entrypoint=is_entry,
                    decorators=decs,
                    routes=tuple(dict.fromkeys(sym_routes)),
                ))
            elif isinstance(node, ast.ClassDef):
                decs = tuple(_decorator_name(d) for d in node.decorator_list)
                is_entry = (
                    _name_is_entrypoint(node.name)
                    or any(_decorator_is_entrypoint(d) for d in decs)
                )
                lineno = int(getattr(node, "lineno", 1) or 1)
                end_lineno = int(getattr(node, "end_lineno", None) or lineno)
                definitions.append(SymbolDef(
                    name=node.name,
                    kind="class",
                    start_line=lineno,
                    end_line=end_lineno,
                    is_top_level=top_level,
                    is_exported=(node.name in exports),
                    is_entrypoint=is_entry,
                    decorators=decs,
                ))
                _collect_node_defs(node.body, top_level=False)

    _collect_node_defs(tree.body, top_level=True)

    # Extract env/config keys from raw source (before AST misses string literals)
    for m in _ENV_KEY_RE.finditer(source):
        config_keys.append(m.group(1))

    # Collect AST Load references (exact: ignores def names, param names, keyword-arg names,
    # comments, and string literals; also ignores `.attr` on arbitrary receivers except
    # `self.<attr>` / `cls.<attr>` so `dict.get()` never rescues a top-level `def get()`).
    ref_map: dict[str, set[int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            ref_map.setdefault(node.id, set()).add(int(getattr(node, "lineno", 1)))
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            if isinstance(node.value, ast.Name) and node.value.id in ("self", "cls"):
                ref_map.setdefault(node.attr, set()).add(int(getattr(node, "lineno", 1)))
        elif isinstance(node, ast.If):
            # Track `if __name__ == "__main__":` as an entrypoint signal? Already handled by loads.
            pass

    return FileSymbols(
        language="python",
        definitions=tuple(definitions),
        exports=frozenset(exports),
        routes=tuple(dict.fromkeys(routes)),
        config_keys=tuple(dict.fromkeys(config_keys)),
        reference_lines={k: frozenset(v) for k, v in ref_map.items()},
    )


# ---------------------------------------------------------------------------
# Multi-language scanner-backed extractor (JS/TS, Go, Rust, Java, C/C++/CUDA, Python fallback)
# ---------------------------------------------------------------------------

def _brace_depths_by_line(stripped: str) -> list[int]:
    """Brace depth at the START of each 1-based line (index 0 = line 1)."""
    depths: list[int] = []
    depth = 0
    for line in stripped.split("\n"):
        depths.append(depth)
        for c in line:
            if c == "{":
                depth += 1
            elif c == "}":
                depth = max(0, depth - 1)
    return depths


def _precompute_brace_ends(
    lines: Sequence[str],
) -> tuple[dict[tuple[int, int], int], set[tuple[int, int]]]:
    """O(N) stack pass keyed by ``(line_idx, brace_depth)`` where ``brace_depth = len(stack)``:
      1. ``end_by_key[(line_idx, brace_depth)]`` -> 1-based closing line number of the block
         opened at ``(line_idx, brace_depth)`` when ``paren_depth == 0``;
      2. ``stmt_end_keys`` -> ``(line_idx, brace_depth)`` pairs containing a ``;`` at
         ``paren_depth == 0`` before any block-opening ``{`` at that ``(line_idx, brace_depth)``.

    Keying by ``brace_depth`` guarantees that ``;`` and nested ``{...}`` inside multi-line
    parameter object types (e.g. ``props: { meta: { id: string; } }`` where ``len(stack) > start_depth``)
    can never prematurely terminate or steal ownership from the outer declaration, while
    saving/restoring ``paren_depth`` on the brace stack isolates unbalanced ``(`` in JSX text
    (e.g. ``<p>:(</p>``) and preserves callbacks/nested blocks.
    """
    n = len(lines)
    stack: list[tuple[int, tuple[int, int] | None, int]] = []  # (open_idx, owner_key, saved_paren)
    end_by_key: dict[tuple[int, int], int] = {}
    stmt_end_keys: set[tuple[int, int]] = set()
    paren_depth = 0
    for idx, line in enumerate(lines):
        claimed_depths: set[int] = set()
        for c in line:
            if c == "(":
                paren_depth += 1
            elif c == ")":
                paren_depth = max(0, paren_depth - 1)
            elif c == ";":
                bdepth = len(stack)
                if paren_depth == 0 and bdepth not in claimed_depths:
                    stmt_end_keys.add((idx, bdepth))
            elif c == "{":
                bdepth = len(stack)
                if paren_depth == 0 and bdepth not in claimed_depths:
                    owner_key: tuple[int, int] | None = (idx, bdepth)
                    claimed_depths.add(bdepth)
                else:
                    owner_key = None
                stack.append((idx, owner_key, paren_depth))
                paren_depth = 0
            elif c == "}" and stack:
                open_idx, owner_key, saved_paren = stack.pop()
                paren_depth = saved_paren
                if owner_key is not None:
                    if open_idx == idx:
                        end_by_key[owner_key] = idx + 1
                        claimed_depths.discard(owner_key[1])
                    else:
                        end_by_key[owner_key] = idx + 1
    for _open_idx, owner_key, _saved in stack:
        if owner_key is not None and (
            owner_key not in end_by_key or end_by_key[owner_key] <= owner_key[0] + 1
        ):
            end_by_key[owner_key] = n
    return end_by_key, stmt_end_keys


def _find_block_end_line(
    lines: Sequence[str],
    start_idx: int,
    *,
    language: str,
    brace_ends: dict[tuple[int, int], int] | None = None,
    stmt_end_keys: set[tuple[int, int]] | None = None,
    start_depth: int = 0,
) -> int:
    """Estimate 1-based inclusive end line of a definition starting at 0-based ``start_idx``."""
    n = len(lines)
    if language == "python":
        base_indent = len(lines[start_idx]) - len(lines[start_idx].lstrip(" \t"))
        end_idx = start_idx
        for idx in range(start_idx + 1, n):
            raw = lines[idx]
            if not raw.strip():
                continue
            indent = len(raw) - len(raw.lstrip(" \t"))
            if indent <= base_indent:
                break
            end_idx = idx
        return end_idx + 1

    # Brace-delimited language: O(1) lookup via precomputed depth-keyed stack pass.
    if brace_ends is not None:
        for idx in range(start_idx, min(n, start_idx + 8)):
            key = (idx, start_depth)
            if key in brace_ends:
                end = brace_ends[key]
                # Follow chained `} {` / `} | {` / `} & {` blocks at the same depth (e.g. TS
                # multi-line return object/union types), using a strict whitelist so same-line
                # `} impl A {` or `} export default {` never get swallowed.
                while (end - 1, start_depth) in brace_ends and brace_ends[(end - 1, start_depth)] > end:
                    if not re.fullmatch(r"\s*\}\s*(?:[|&]\s*)?\{\s*", lines[end - 1]):
                        break
                    end = brace_ends[(end - 1, start_depth)]
                return end
            if stmt_end_keys is not None:
                if key in stmt_end_keys:
                    return idx + 1
            elif ";" in lines[idx] and "{" not in lines[idx]:
                return idx + 1
        return start_idx + 1

    depth = 0
    opened = False
    for idx in range(start_idx, min(n, start_idx + 8)):
        for c in lines[idx]:
            if c == "{":
                depth += 1
                opened = True
            elif c == "}":
                depth -= 1
                if opened and depth <= 0:
                    return idx + 1
        if opened and depth <= 0:
            return idx + 1
        if not opened and ";" in lines[idx]:
            return idx + 1
    if not opened:
        return start_idx + 1
    limit = min(n, start_idx + 2000)
    for idx in range(min(n, start_idx + 8), limit):
        for c in lines[idx]:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth <= 0:
                    return idx + 1
    return limit


def _preceding_ident_before_dot(line: str, dot_idx: int) -> str | None:
    """Linear-time O(ident_len) backward scan for the identifier immediately before ``.``.

    Avoids ``re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", line[:dot_idx])`` which exhibits
    O(N^2) backtracking per dot (O(N^3) on lines like ``"a"*N + ")" + ".b"*(N/2)``).
    """
    j = dot_idx - 1
    while j >= 0 and line[j] in (" ", "\t"):
        j -= 1
    if j < 0:
        return None
    end = j + 1
    while j >= 0 and (line[j].isalnum() or line[j] == "_"):
        j -= 1
    tok_start = j + 1
    if tok_start >= end:
        return None
    first = line[tok_start]
    if not (first.isalpha() or first == "_"):
        return None
    return line[tok_start:end]


def _collect_reference_lines(
    stripped: str, *, def_positions: set[tuple[int, str]],
) -> dict[str, frozenset[int]]:
    """Collect identifier occurrence lines from comment/string-stripped source.

    Skips property accesses like ``obj.foo`` unless preceded by ``self.`` / ``cls.`` /
    ``this.``, and skips the exact declaration token on ``(lineno, name)``.
    """
    ref_map: dict[str, set[int]] = {}
    for lineno, line in enumerate(stripped.split("\n"), start=1):
        for m in _IDENT_RE.finditer(line):
            name = m.group(1)
            if name in _NON_DECL_KEYWORDS:
                continue
            if (lineno, name) in def_positions:
                continue
            start = m.start()
            # Reject property access `.name` unless `self.name` / `cls.name` / `this.name`.
            if start > 0 and line[start - 1] == ".":
                prev_ident = _preceding_ident_before_dot(line, start - 1)
                if prev_ident not in ("self", "cls", "this"):
                    continue
            ref_map.setdefault(name, set()).add(lineno)
    return {k: frozenset(v) for k, v in ref_map.items()}


_MAX_DECL_HEADER_LEN = 512

_PY_FALLBACK_DEF_RE = re.compile(r"^([ \t]*)(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_JS_DEF_RE = re.compile(
    r"^[ \t]*(export\s+(?:default\s+)?)?(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?"
    r"(?:(function)\s*\*?\s+([A-Za-z_$][A-Za-z0-9_$]*)"
    r"|(class|interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)"
    r"|(const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=\n]{1,120})?=\s*"
    r"(?:async\s*)?(?:<[^>\n]{0,120}>\s*)?(?:\([^)\n]{0,200}\)(?:\s*:\s*[^=\n]{1,120})?|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>)"
)
_JS_EXPORT_LIST_RE = re.compile(r"\bexport\s*\{([^}]{1,512})\}")
_GO_DEF_RE = re.compile(
    r"^[ \t]*func\s+(?:\([^)\n]{1,120}\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]\n]{0,120}\])?\s*\("
    r"|^[ \t]*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+"
)
_RUST_DEF_RE = re.compile(
    r"^[ \t]*(pub(?:\([^)\n]{0,60}\))?\s+)?(?:default\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?"
    r"(?:extern\s+(?:\"[^\"\n]{0,30}\"\s+)?)?(fn|struct|enum|trait|type)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_RUST_PUB_USE_RE = re.compile(r"\bpub\s+use\s+[^;\n]{1,200}?::([A-Za-z_][A-Za-z0-9_]*)\s*;")
_JAVA_TYPE_RE = re.compile(
    r"^[ \t]*(?:(?:public|protected|private|static|final|abstract|sealed|non-sealed|strictfp)\s+){0,6}"
    r"(class|interface|enum|record)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_JAVA_METHOD_RE = re.compile(
    r"^[ \t]*(?:(?:public|protected|private|static|final|abstract|synchronized|native|default|strictfp)\s+){1,6}"
    r"(?:<[^>\n]{1,120}>\s+)?"
    r"[A-Za-z_][A-Za-z0-9_<>,.\[\]\?]*(?:[ \t]+[A-Za-z_?][A-Za-z0-9_<>,.\[\]\?]*){0,4}"
    r"[ \t]+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
_CPP_TYPE_RE = re.compile(
    r"^[ \t]*(?:template\s*<[^>\n]{0,120}>\s*)?(?:class|struct|enum(?:\s+class)?)\s+"
    r"(?:[A-Z0-9_]+\s+){0,4}([A-Za-z_][A-Za-z0-9_]*)\s*(?::|\{)"
)
# Single non-overlapping token loop covering qualifiers + return type to avoid exponential
# backtracking on long C/C++/CUDA lines without `(`.
_CPP_FUNC_HEADER_RE = re.compile(
    r"^[ \t]*(?:template\s*<[^>\n]{0,120}>\s*)?"
    r"(?:__launch_bounds__\s*\([^)\n]{0,80}\)\s*)?"
    r"(?:extern\s+(?:\"C\"\s+)?)?"
    r"(?:[A-Za-z_][A-Za-z0-9_:<>,]*[\s*&]+){1,10}"
    r"(?:([A-Za-z_][A-Za-z0-9_]*)::)?([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
_NAMESPACE_OPEN_RE = re.compile(r"\b(?:namespace\b|extern\s+\"C\")")


def _extract_non_python(source: str, language: str) -> FileSymbols:
    stripped = strip_comments_and_strings(source, language)
    raw_lines = normalize_newlines(source).split("\n")
    lines = stripped.split("\n")
    depths = _brace_depths_by_line(stripped)
    brace_ends, stmt_end_keys = (
        (None, None) if language == "python" else _precompute_brace_ends(lines)
    )

    definitions: list[SymbolDef] = []
    exports: set[str] = set()
    routes = list(dict.fromkeys(m.group(1) for m in _ROUTE_RE.finditer(source)))
    config_keys = list(dict.fromkeys(m.group(1) for m in _ENV_KEY_RE.finditer(source)))
    def_positions: set[tuple[int, str]] = set()

    if language in ("javascript", "typescript"):
        for m in _JS_EXPORT_LIST_RE.finditer(stripped):
            for part in m.group(1).split(","):
                tok = part.strip().split(" as ")[0].strip()
                if tok and re.match(r"^[A-Za-z_$][A-Za-z0-9_$]*$", tok):
                    exports.add(tok)

    if language == "rust":
        for m in _RUST_PUB_USE_RE.finditer(stripped):
            exports.add(m.group(1))

    # Track namespace/extern "C" brace depths for C/C++/CUDA so functions inside
    # `namespace foo { ... }` are still recognized as module-level definitions.
    cpp_module_depths: list[int] = [0] * len(lines)
    if language in ("c", "cpp", "cuda"):
        ns_stack: list[int] = []
        depth = 0
        pending_ns = False
        for idx, line in enumerate(lines):
            cpp_module_depths[idx] = len(ns_stack)
            # `stripped` blanks string literals so `"C"` in `extern "C"` becomes spaces;
            # confirm `namespace` / `extern` is real code in `stripped`, and verify `"C"`
            # in `raw_lines[idx]`.
            if (
                re.search(r"\bnamespace\b", line)
                or (re.search(r"\bextern\b", line) and _NAMESPACE_OPEN_RE.search(raw_lines[idx]))
            ):
                pending_ns = True
            for c in line:
                if c == "{":
                    depth += 1
                    if pending_ns:
                        ns_stack.append(depth)
                        pending_ns = False
                elif c == "}":
                    if ns_stack and ns_stack[-1] == depth:
                        ns_stack.pop()
                    depth = max(0, depth - 1)
                elif c == ";":
                    pending_ns = False

    n = len(lines)
    for idx, line in enumerate(lines):
        lineno = idx + 1
        depth = depths[idx]
        # Bound line-anchored declaration header checks so minified 20KB lines stay O(1).
        header = line if len(line) <= _MAX_DECL_HEADER_LEN else line[:_MAX_DECL_HEADER_LEN]

        if language == "python":
            m = _PY_FALLBACK_DEF_RE.match(header)
            if m:
                indent, kw, name = m.group(1), m.group(2), m.group(3)
                top = len(indent) == 0
                end_line = _find_block_end_line(lines, idx, language="python")
                decs: list[str] = []
                sym_routes_fb: list[str] = []
                back = idx - 1
                while back >= 0 and raw_lines[back].lstrip().startswith("@"):
                    raw_dec = raw_lines[back].strip()
                    decs.append(raw_dec.lstrip("@"))
                    rm = _ROUTE_RE.search(raw_dec)
                    if rm:
                        sym_routes_fb.append(rm.group(1))
                    back -= 1
                definitions.append(SymbolDef(
                    name=name,
                    kind=("class" if kw == "class" else ("function" if top else "method")),
                    start_line=lineno,
                    end_line=end_line,
                    is_top_level=top,
                    is_exported=(name in exports),
                    is_entrypoint=(_name_is_entrypoint(name) or any(_decorator_is_entrypoint(d) for d in decs)),
                    decorators=tuple(reversed(decs)),
                    routes=tuple(dict.fromkeys(reversed(sym_routes_fb))),
                ))
                def_positions.add((lineno, name))
            continue

        if language in ("javascript", "typescript"):
            if depth == 0:
                m = _JS_DEF_RE.match(header)
                if m:
                    exported = bool(m.group(1))
                    if m.group(2):
                        kind, name = "function", m.group(3)
                    elif m.group(4):
                        kind, name = ("class" if m.group(4) == "class" else "type"), m.group(5)
                    else:
                        kind, name = "function", m.group(7)
                    if name and name not in _NON_DECL_KEYWORDS:
                        if exported:
                            exports.add(name)
                        end_line = _find_block_end_line(lines, idx, language=language, brace_ends=brace_ends, stmt_end_keys=stmt_end_keys, start_depth=depth)
                        definitions.append(SymbolDef(
                            name=name, kind=kind, start_line=lineno, end_line=end_line,
                            is_top_level=True, is_exported=(exported or name in exports),
                            is_entrypoint=_name_is_entrypoint(name),
                        ))
                        def_positions.add((lineno, name))
            continue

        if language == "go":
            if depth == 0:
                m = _GO_DEF_RE.match(header)
                if m:
                    is_func = m.group(1) is not None
                    name = m.group(1) or m.group(2)
                    if name and name not in _NON_DECL_KEYWORDS:
                        is_method = is_func and line.lstrip().startswith("func (")
                        exported = name[0].isupper()
                        if exported:
                            exports.add(name)
                        end_line = _find_block_end_line(lines, idx, language="go", brace_ends=brace_ends, stmt_end_keys=stmt_end_keys, start_depth=depth)
                        definitions.append(SymbolDef(
                            name=name,
                            kind=("method" if is_method else ("function" if is_func else "type")),
                            start_line=lineno, end_line=end_line,
                            is_top_level=(not is_method),
                            is_exported=exported,
                            is_entrypoint=_name_is_entrypoint(name),
                        ))
                        def_positions.add((lineno, name))
            continue

        if language == "rust":
            m = _RUST_DEF_RE.match(header)
            if m:
                pub_mod, kw, name = m.group(1), m.group(2), m.group(3)
                if name and name not in _NON_DECL_KEYWORDS:
                    top = depth == 0
                    exported = bool(pub_mod) and pub_mod.strip() == "pub"
                    if exported and top:
                        exports.add(name)
                    # Check previous line for #[test] / #[no_mangle] / #[export_name] / #[pyfunction]
                    attr_lines = " ".join(raw_lines[max(0, idx - 2):idx])
                    is_entry = (
                        _name_is_entrypoint(name)
                        or any(a in attr_lines for a in ("#[test]", "#[tokio::test]", "#[no_mangle]", "#[export_name", "#[pyfunction]", "#[wasm_bindgen]"))
                    )
                    end_line = _find_block_end_line(lines, idx, language="rust", brace_ends=brace_ends, stmt_end_keys=stmt_end_keys, start_depth=depth)
                    definitions.append(SymbolDef(
                        name=name,
                        kind=("function" if kw == "fn" and top else ("method" if kw == "fn" else kw)),
                        start_line=lineno, end_line=end_line,
                        is_top_level=top, is_exported=exported, is_entrypoint=is_entry,
                    ))
                    def_positions.add((lineno, name))
            continue

        if language == "java":
            tm = _JAVA_TYPE_RE.match(header)
            if tm:
                kw, name = tm.group(1), tm.group(2)
                if name not in _NON_DECL_KEYWORDS:
                    exported = "public " in header
                    if exported:
                        exports.add(name)
                    end_line = _find_block_end_line(lines, idx, language="java", brace_ends=brace_ends, stmt_end_keys=stmt_end_keys, start_depth=depth)
                    definitions.append(SymbolDef(
                        name=name, kind=("class" if kw == "class" else "type"),
                        start_line=lineno, end_line=end_line,
                        is_top_level=(depth == 0), is_exported=exported,
                        is_entrypoint=_name_is_entrypoint(name),
                    ))
                    def_positions.add((lineno, name))
                continue
            if depth == 1:
                mm = _JAVA_METHOD_RE.match(header)
                if mm:
                    name = mm.group(1)
                    if name not in _NON_DECL_KEYWORDS:
                        attr_lines = " ".join(raw_lines[max(0, idx - 2):idx])
                        is_entry = _name_is_entrypoint(name) or any(
                            a in attr_lines for a in ("@Test", "@Override", "@Bean", "@RequestMapping", "@GetMapping", "@PostMapping")
                        )
                        end_line = _find_block_end_line(lines, idx, language="java", brace_ends=brace_ends, stmt_end_keys=stmt_end_keys, start_depth=depth)
                        definitions.append(SymbolDef(
                            name=name, kind="method", start_line=lineno, end_line=end_line,
                            is_top_level=False, is_exported=("public " in header),
                            is_entrypoint=is_entry,
                        ))
                        def_positions.add((lineno, name))
            continue

        if language in ("c", "cpp", "cuda"):
            if depth <= cpp_module_depths[idx]:
                tm = _CPP_TYPE_RE.match(header)
                if tm:
                    name = tm.group(1)
                    if name not in _NON_DECL_KEYWORDS:
                        end_line = _find_block_end_line(lines, idx, language=language, brace_ends=brace_ends, stmt_end_keys=stmt_end_keys, start_depth=depth)
                        definitions.append(SymbolDef(
                            name=name, kind="class", start_line=lineno, end_line=end_line,
                            is_top_level=True, is_exported=True,
                            is_entrypoint=_name_is_entrypoint(name),
                        ))
                        def_positions.add((lineno, name))
                    continue
                # Support 2-line signatures like `__global__ void\nmy_kernel(...) {`
                cpp_header = header
                header_span = 1
                if "(" not in line and idx + 1 < n and line.strip() and not line.strip().endswith((";", "{", "}")):
                    cpp_header = (line.rstrip() + " " + lines[idx + 1].lstrip())[:_MAX_DECL_HEADER_LEN]
                    header_span = 2
                fm = _CPP_FUNC_HEADER_RE.match(cpp_header)
                if fm:
                    owner_cls, name = fm.group(1), fm.group(2)
                    # Avoid double-emitting when a 2-line signature was already recorded on `idx - 1`
                    if name and name not in _NON_DECL_KEYWORDS and (lineno, name) not in def_positions:
                        # Require a function body `{` (not a bare forward declaration ending in `;`)
                        lookahead = " ".join(lines[idx:min(n, idx + header_span + 4)])
                        brace_pos = lookahead.find("{")
                        semi_pos = lookahead.find(";")
                        if brace_pos != -1 and (semi_pos == -1 or brace_pos < semi_pos):
                            end_line = _find_block_end_line(lines, idx, language=language, brace_ends=brace_ends, stmt_end_keys=stmt_end_keys, start_depth=depth)
                            is_cuda_global = "__global__" in header
                            definitions.append(SymbolDef(
                                name=name,
                                kind=("method" if owner_cls else "function"),
                                start_line=lineno, end_line=end_line,
                                is_top_level=(owner_cls is None),
                                is_exported=(is_cuda_global or "static " not in header),
                                is_entrypoint=(_name_is_entrypoint(name) or is_cuda_global),
                            ))
                            def_positions.add((lineno, name))
                            if header_span == 2:
                                def_positions.add((lineno + 1, name))
            continue

    ref_lines = _collect_reference_lines(stripped, def_positions=def_positions)
    return FileSymbols(
        language=language,
        definitions=tuple(definitions),
        exports=frozenset(exports),
        routes=tuple(routes),
        config_keys=tuple(config_keys),
        reference_lines=ref_lines,
    )


def extract_file_symbols(
    source: str,
    *,
    language: str | None = None,
    path: str = "",
) -> FileSymbols:
    """Extract declarations, exports, routes, config keys, and references from source text."""
    lang = normalize_language(language, path)
    normalized = normalize_newlines(source)
    if lang == "python":
        parsed = _extract_python_ast(normalized)
        if parsed is not None:
            return parsed
    return _extract_non_python(normalized, lang)


def stitch_chunks_source(chunks: Sequence[tuple[int, int, int, str]]) -> str:
    """Reconstruct a line-aligned source string from ``(start_line, end_line, ordinal, code)``.

    Gaps between chunks (e.g. blank lines stripped by chonkie) are padded with empty
    lines, trailing newlines do not shift subsequent chunks by +1, and overlapping line
    windows trim the already-emitted prefix so 1-based line numbers remain exact.
    """
    ordered = sorted(chunks, key=lambda item: (item[0], item[2], item[1]))
    lines: list[str] = []
    for start_line, end_line, _ordinal, code in ordered:
        chunk_lines = normalize_newlines(code or "").splitlines()
        if not chunk_lines:
            continue
        target_len = max(0, int(start_line) - 1)
        if target_len > len(lines):
            lines.extend([""] * (target_len - len(lines)))
        elif target_len < len(lines):
            overlap = len(lines) - target_len
            if int(start_line) == int(end_line) and len(chunk_lines) == 1:
                # Single-line budget split: keep extra fragments appended on their own line
                pass
            elif overlap >= len(chunk_lines):
                continue
            else:
                chunk_lines = chunk_lines[overlap:]
        lines.extend(chunk_lines)
    return "\n".join(lines)


def extract_symbols_from_chunks(
    chunks: Iterable[tuple[int, int, int, str]],
    *,
    language: str | None = None,
    path: str = "",
) -> FileSymbols:
    """Extract symbols from a file's indexed Qdrant chunks without hitting disk."""
    chunk_list = list(chunks)
    if not chunk_list:
        return FileSymbols(
            language=normalize_language(language, path),
            definitions=(), exports=frozenset(), routes=(), config_keys=(),
            reference_lines={},
        )
    stitched = stitch_chunks_source(chunk_list)
    return extract_file_symbols(stitched, language=language, path=path)
