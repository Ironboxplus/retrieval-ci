"""Pure-Python ReDoS-safe validation and matching for Playbook ``anti_pattern`` rules.

Validates user/agent-supplied regex patterns structurally via Python's stdlib
``re._parser`` (or ``sre_parse`` on <3.11) BEFORE compiling or persisting them:
  - length cap <= 256 chars;
  - no backreferences (``GROUPREF`` / ``GROUPREF_EXISTS``);
  - no nested quantifiers or alternation inside repeats (blocks exponential backtracking);
  - no zero-count repeats ``{0}`` and no excessive bounded repeats (``> 50``);
  - no global or scoped DOTALL (``(?s)`` / ``(?s:...)``);
  - unrolls alternation branches, ``{1,1}`` wrappers, and outer optional groups up to
    16 linear paths and validates lookaround bodies identically;
  - models ASCII 0..127 (computed directly from Python's ``re`` engine, including
    Unicode ``\\s`` control separators ``0x1c``–``0x1f``) PLUS 4 disjoint Unicode
    non-ASCII category sentinels (word/digit/space/other), scoped ``(?i:...)`` /
    ``(?a:...)`` / ``(?u:...)`` flags, and all cross-bucket Unicode case folds
    (``İ/ı/ſ/K`` and ``U+0345 ↔ U+0399/U+03B9/U+1FBE``);
  - at most 6 unbounded / variable quantifiers per linear path, no overlapping
    unbounded+variable repeats without a disjoint mandatory separator (IDA), and
    bounded overlapping repeat clusters capped at product <= 64.
"""
from __future__ import annotations

import re

try:  # Python 3.11+
    import re._parser as _re_parser
    import re._constants as _re_const
except ImportError:  # pragma: no cover - Python <3.11 fallback
    import sre_parse as _re_parser  # type: ignore[no-redef]
    import sre_constants as _re_const  # type: ignore[no-redef]

from app.services.scope_paths import normalize_relative_path, path_matches

MAX_ANTI_PATTERN_LEN = 256
MAX_BOUNDED_REPEAT = 50
MAX_UNBOUNDED_QUANTIFIERS = 6
MAX_VARIABLE_REPEATS_PER_PATH = 6
MAX_BRANCH_PATHS = 16
MAX_OVERLAP_BOUNDED_PRODUCT = 64
MAX_GROUP_DEPTH = 6
MAX_SCAN_CHARS = 8192
MAX_LINE_LEN_FOR_SCAN = 500

_POSSESSIVE_REPEAT = getattr(_re_const, "POSSESSIVE_REPEAT", None)
_ATOMIC_GROUP = getattr(_re_const, "ATOMIC_GROUP", None)
_REPEAT_OPS = tuple(
    op for op in (_re_const.MAX_REPEAT, _re_const.MIN_REPEAT, _POSSESSIVE_REPEAT)
    if op is not None
)

# Byte values 0..127 plus 4 disjoint Unicode non-ASCII category sentinels:
#   128 = non-ASCII word (non-digit, e.g. é, 中, K, ſ, İ, ı)
#   129 = non-ASCII digit (also part of Unicode \w, e.g. ٠)
#   130 = non-ASCII whitespace (disjoint from \w and \d, e.g. \u00a0, \u3000)
#   131 = non-ASCII other punctuation/symbols (disjoint from \w, \d, \s)
_NON_ASCII_WORD = 128
_NON_ASCII_DIGIT = 129
_NON_ASCII_SPACE = 130
_NON_ASCII_OTHER = 131
_ALL_NON_ASCII = frozenset({_NON_ASCII_WORD, _NON_ASCII_DIGIT, _NON_ASCII_SPACE, _NON_ASCII_OTHER})
_ALL_CHARS = frozenset(range(132))
_ALL_NON_NL = _ALL_CHARS - {ord("\n")}

# Derive ASCII character classes directly from Python's own `re` engine so Unicode `\s`
# (which includes 0x1c..0x1f file/group/record/unit separators) can never drift from runtime.
_ASCII_DIGIT = frozenset(c for c in range(128) if re.match(r"\d", chr(c), re.ASCII))
_ASCII_SPACE_ASCII = frozenset(c for c in range(128) if re.match(r"\s", chr(c), re.ASCII))
_ASCII_SPACE_UNICODE = frozenset(c for c in range(128) if re.match(r"\s", chr(c)))
_ASCII_WORD = frozenset(c for c in range(128) if re.match(r"\w", chr(c), re.ASCII))

_CATEGORY_ASCII: dict[object, frozenset[int]] = {
    _re_const.CATEGORY_DIGIT: _ASCII_DIGIT,
    _re_const.CATEGORY_NOT_DIGIT: (_ALL_CHARS - _ASCII_DIGIT),
    _re_const.CATEGORY_SPACE: _ASCII_SPACE_ASCII,
    _re_const.CATEGORY_NOT_SPACE: (_ALL_CHARS - _ASCII_SPACE_ASCII),
    _re_const.CATEGORY_WORD: _ASCII_WORD,
    _re_const.CATEGORY_NOT_WORD: (_ALL_CHARS - _ASCII_WORD),
}
_CATEGORY_UNICODE: dict[object, frozenset[int]] = {
    _re_const.CATEGORY_DIGIT: _ASCII_DIGIT | {_NON_ASCII_DIGIT},
    _re_const.CATEGORY_NOT_DIGIT: _ALL_CHARS - _ASCII_DIGIT - {_NON_ASCII_DIGIT},
    _re_const.CATEGORY_SPACE: _ASCII_SPACE_UNICODE | {_NON_ASCII_SPACE},
    _re_const.CATEGORY_NOT_SPACE: _ALL_CHARS - _ASCII_SPACE_UNICODE - {_NON_ASCII_SPACE},
    _re_const.CATEGORY_WORD: _ASCII_WORD | {_NON_ASCII_WORD, _NON_ASCII_DIGIT},
    _re_const.CATEGORY_NOT_WORD: _ALL_CHARS - _ASCII_WORD - {_NON_ASCII_WORD, _NON_ASCII_DIGIT},
}


def _non_ascii_sentinel_for(codepoint: int) -> int:
    """Classify one non-ASCII codepoint into its exact Unicode sentinel bucket."""
    ch = chr(codepoint)
    if re.match(r"\s", ch):
        return _NON_ASCII_SPACE
    if re.match(r"\d", ch):
        return _NON_ASCII_DIGIT
    if re.match(r"\w", ch):
        return _NON_ASCII_WORD
    return _NON_ASCII_OTHER


def _build_cross_bucket_folds() -> tuple[dict[int, frozenset[int]], frozenset[int]]:
    """Build exact cross-bucket Unicode `re.IGNORECASE` fold table directly from Python's
    `re._casefix._EXTRA_CASES` (plus static fallback covering İ/ı/ſ/K and U+0345↔ι/Ι/ι)."""
    folds: dict[int, set[int]] = {
        0x0130: {ord("i"), ord("I"), _NON_ASCII_WORD},
        0x0131: {ord("i"), ord("I"), _NON_ASCII_WORD},
        0x017F: {ord("s"), ord("S"), _NON_ASCII_WORD},
        0x212A: {ord("k"), ord("K"), _NON_ASCII_WORD},
        0x0345: {_NON_ASCII_WORD, _NON_ASCII_OTHER},
        0x0399: {_NON_ASCII_WORD, _NON_ASCII_OTHER},
        0x03B9: {_NON_ASCII_WORD, _NON_ASCII_OTHER},
        0x1FBE: {_NON_ASCII_WORD, _NON_ASCII_OTHER},
    }
    ascii_folding_to_non_ascii: set[int] = {
        ord("i"), ord("I"), ord("s"), ord("S"), ord("k"), ord("K"),
    }
    try:
        import re._casefix as _casefix  # type: ignore[import-not-found]
        extra = getattr(_casefix, "_EXTRA_CASES", {})
    except Exception:  # pragma: no cover - fallback table already complete for Unicode 15/16
        extra = {}
    for cp, others in extra.items():
        group = (cp, *others)
        buckets = {c if c < 128 else _non_ascii_sentinel_for(c) for c in group}
        if len(buckets) > 1:
            for c in group:
                if c < 128:
                    ascii_folding_to_non_ascii.add(c)
                else:
                    folds.setdefault(c, set()).update(buckets)
    return {k: frozenset(v) for k, v in folds.items()}, frozenset(ascii_folding_to_non_ascii)


_CROSS_BUCKET_FOLD, _ASCII_WITH_UNICODE_FOLD = _build_cross_bucket_folds()


def _apply_scoped_flags(flags: int, add_flags: int, del_flags: int) -> int:
    # Python's re._parser emits `(?u:...)` as add_flags=re.UNICODE without putting
    # re.ASCII in del_flags (and vice versa for `(?a:...)`); clear the mutually
    # exclusive flag explicitly so `_atom_charset` matches Python's runtime semantics.
    if add_flags & re.UNICODE:
        flags &= ~re.ASCII
    if add_flags & re.ASCII:
        flags &= ~re.UNICODE
    return (flags | add_flags) & ~del_flags


def _expand_ignorecase(chars: set[int], *, ascii_only: bool) -> frozenset[int]:
    expanded = set(chars)
    for code in list(chars):
        if ord("a") <= code <= ord("z"):
            expanded.add(code - 32)
        elif ord("A") <= code <= ord("Z"):
            expanded.add(code + 32)
    if not ascii_only and (expanded & _ASCII_WITH_UNICODE_FOLD):
        expanded.add(_NON_ASCII_WORD)
    return frozenset(expanded)


def _cat_charset(cat: object, *, ascii_only: bool) -> frozenset[int]:
    table = _CATEGORY_ASCII if ascii_only else _CATEGORY_UNICODE
    return table.get(cat, _ALL_CHARS)


def _atom_charset(op: object, av: object, *, flags: int) -> frozenset[int]:
    """Conservative over-approximation of char-set (ASCII 0..127 + 4 non-ASCII sentinels)."""
    ignorecase = bool(flags & re.IGNORECASE)
    ascii_only = bool(flags & re.ASCII)
    if op == _re_const.LITERAL:
        code = int(av)  # type: ignore[arg-type]
        if 0 <= code < 128:
            return _expand_ignorecase({code}, ascii_only=ascii_only) if ignorecase else frozenset({code})
        sent = _non_ascii_sentinel_for(code)
        if ignorecase and not ascii_only and code in _CROSS_BUCKET_FOLD:
            return frozenset({sent, *_CROSS_BUCKET_FOLD[code]})
        return frozenset({sent})
    if op == _re_const.NOT_LITERAL:
        code = int(av)  # type: ignore[arg-type]
        if 0 <= code < 128:
            drop = _expand_ignorecase({code}, ascii_only=ascii_only) if ignorecase else frozenset({code})
            # Excluding one ASCII char (even i/s/k) still leaves all other non-ASCII chars.
            return (_ALL_CHARS - drop) | _ALL_NON_ASCII
        # Excluding one specific Unicode char still matches every other non-ASCII char!
        return _ALL_CHARS
    if op == _re_const.ANY:
        return _ALL_CHARS if (flags & re.DOTALL) else _ALL_NON_NL
    if op == _re_const.CATEGORY:
        return _cat_charset(av, ascii_only=ascii_only)
    if op == _re_const.IN:
        items = list(av)  # type: ignore[arg-type]
        negated = bool(items) and items[0][0] == _re_const.NEGATE
        if negated:
            items = items[1:]
        acc: set[int] = set()
        unknown_in_negated = False
        for sub_op, sub_av in items:
            if sub_op == _re_const.LITERAL:
                c = int(sub_av)
                if 0 <= c < 128:
                    acc.add(c)
                elif not negated:
                    acc.add(_non_ascii_sentinel_for(c))
                    if ignorecase and not ascii_only and c in _CROSS_BUCKET_FOLD:
                        acc.update(_CROSS_BUCKET_FOLD[c])
            elif sub_op == _re_const.RANGE:
                lo, hi = int(sub_av[0]), int(sub_av[1])
                if lo < 128:
                    acc.update(range(max(0, lo), min(hi, 127) + 1))
                if hi >= 128 and not negated:
                    acc.update(_ALL_NON_ASCII)
                    if ignorecase and not ascii_only:
                        for cp, extra_set in _CROSS_BUCKET_FOLD.items():
                            if lo <= cp <= hi:
                                acc.update(extra_set)
            elif sub_op == _re_const.CATEGORY:
                cat = _cat_charset(sub_av, ascii_only=ascii_only)
                if cat is _ALL_CHARS:
                    if negated:
                        unknown_in_negated = True
                    else:
                        acc.update(_ALL_CHARS)
                else:
                    acc.update(cat)
            else:
                if negated:
                    unknown_in_negated = True
                else:
                    acc.update(_ALL_CHARS)
        if ignorecase:
            acc = set(_expand_ignorecase(acc, ascii_only=ascii_only))
        if negated:
            if unknown_in_negated:
                return _ALL_CHARS
            # Finite negated ranges/literals still match remaining non-ASCII chars unless
            # a full Unicode category explicitly excluded an entire sentinel bucket.
            excluded_cats = frozenset(
                _cat_charset(sub_av, ascii_only=ascii_only)
                for sub_op, sub_av in items
                if sub_op == _re_const.CATEGORY
            )
            keep_non_ascii = set(_ALL_NON_ASCII)
            for cset in excluded_cats:
                keep_non_ascii -= (cset & _ALL_NON_ASCII)
            return (_ALL_CHARS - frozenset(acc)) | frozenset(keep_non_ascii)
        return frozenset(acc)
    if op in _REPEAT_OPS:
        return _seq_charset(av[2], flags=flags)  # type: ignore[index]
    if op == _re_const.SUBPATTERN:
        sub_flags = _apply_scoped_flags(flags, int(av[1]), int(av[2]))  # type: ignore[index]
        return _seq_charset(av[3], flags=sub_flags)  # type: ignore[index]
    if _ATOMIC_GROUP is not None and op == _ATOMIC_GROUP:
        return _seq_charset(av, flags=flags)  # type: ignore[arg-type]
    if op == _re_const.BRANCH:
        out: set[int] = set()
        for branch in av[1]:  # type: ignore[index]
            out.update(_seq_charset(branch, flags=flags))
        return frozenset(out)
    return frozenset()


def _seq_charset(nodes, *, flags: int) -> frozenset[int]:
    out: set[int] = set()
    for op, av in nodes:
        out.update(_atom_charset(op, av, flags=flags))
    return frozenset(out)


def _seq_mandatory_sets(nodes, *, flags: int) -> list[frozenset[int]]:
    """Char-sets guaranteed to be consumed on EVERY match of linear repeat body ``nodes``."""
    out: list[frozenset[int]] = []
    for op, av in nodes:
        if op in (_re_const.LITERAL, _re_const.NOT_LITERAL, _re_const.ANY, _re_const.IN, _re_const.CATEGORY):
            cs = _atom_charset(op, av, flags=flags)
            if cs:
                out.append(cs)
        elif op in _REPEAT_OPS:
            min_c, _max_c, sub = av
            if min_c >= 1:
                out.extend(_seq_mandatory_sets(sub, flags=flags))
        elif op == _re_const.SUBPATTERN:
            sub_flags = _apply_scoped_flags(flags, int(av[1]), int(av[2]))
            out.extend(_seq_mandatory_sets(av[3], flags=sub_flags))
        elif _ATOMIC_GROUP is not None and op == _ATOMIC_GROUP:
            out.extend(_seq_mandatory_sets(av, flags=flags))
    return out


# Each item on an unrolled linear path is:
#   (var_repeat_info, mandatory_sets)
# where var_repeat_info is None OR (charset, is_unbounded, span_choices).
_PathItem = tuple[tuple[frozenset[int], bool, int] | None, list[frozenset[int]]]


def _contains_repeat_or_branch(nodes) -> bool:
    for op, av in nodes:
        if op in _REPEAT_OPS or op == _re_const.BRANCH:
            return True
        if op == _re_const.SUBPATTERN and _contains_repeat_or_branch(av[3]):
            return True
        if _ATOMIC_GROUP is not None and op == _ATOMIC_GROUP and _contains_repeat_or_branch(av):
            return True
    return False


def _unroll_linear_paths(nodes, *, flags: int) -> list[list[_PathItem]]:
    """Unroll alternation branches (and `{1,1}` / outer optional groups) into linear paths
    (bounded by ``MAX_BRANCH_PATHS``), and validate lookaround bodies as well."""
    paths: list[list[_PathItem]] = [[]]
    for op, av in nodes:
        if op == _re_const.SUBPATTERN:
            sub_flags = _apply_scoped_flags(flags, int(av[1]), int(av[2]))
            sub_paths = _unroll_linear_paths(av[3], flags=sub_flags)
            if len(paths) * len(sub_paths) > MAX_BRANCH_PATHS:
                raise ValueError(
                    f"anti_pattern alternation exceeds {MAX_BRANCH_PATHS} linear paths (ReDoS risk)"
                )
            paths = [p + sp for p in paths for sp in sub_paths]
        elif _ATOMIC_GROUP is not None and op == _ATOMIC_GROUP:
            sub_paths = _unroll_linear_paths(av, flags=flags)
            if len(paths) * len(sub_paths) > MAX_BRANCH_PATHS:
                raise ValueError(
                    f"anti_pattern alternation exceeds {MAX_BRANCH_PATHS} linear paths (ReDoS risk)"
                )
            paths = [p + sp for p in paths for sp in sub_paths]
        elif op == _re_const.BRANCH:
            arm_paths: list[list[_PathItem]] = []
            for branch in av[1]:
                bp = _unroll_linear_paths(branch, flags=flags)
                arm_paths.extend(bp)
                if len(paths) * len(arm_paths) > MAX_BRANCH_PATHS:
                    raise ValueError(
                        f"anti_pattern alternation exceeds {MAX_BRANCH_PATHS} linear paths (ReDoS risk)"
                    )
            paths = [p + ap for p in paths for ap in arm_paths]
        elif op in _REPEAT_OPS:
            min_c, max_c, sub = av
            # `{1}` / `{1,1}` wrapper must unroll `sub` directly so it cannot hide inner repeats/branches!
            if min_c == 1 and max_c == 1:
                sub_paths = _unroll_linear_paths(sub, flags=flags)
                if len(paths) * len(sub_paths) > MAX_BRANCH_PATHS:
                    raise ValueError(
                        f"anti_pattern alternation exceeds {MAX_BRANCH_PATHS} linear paths (ReDoS risk)"
                    )
                paths = [p + sp for p in paths for sp in sub_paths]
                continue
            # Outer optional group `(?:...)?` wrapping an inner repeat/branch (e.g. `(?:async\s+)?def\s+\w+`)
            # executes at most once; unroll as 2 linear arms `[empty, sub]` so both arms are fully checked!
            if min_c == 0 and max_c == 1 and _contains_repeat_or_branch(sub):
                sub_paths = _unroll_linear_paths(sub, flags=flags)
                arm_paths = [[], *sub_paths]
                if len(paths) * len(arm_paths) > MAX_BRANCH_PATHS:
                    raise ValueError(
                        f"anti_pattern alternation exceeds {MAX_BRANCH_PATHS} linear paths (ReDoS risk)"
                    )
                paths = [p + ap for p in paths for ap in arm_paths]
                continue
            is_unbounded = max_c == _re_const.MAXREPEAT
            is_variable = is_unbounded or (max_c != min_c)
            msets = _seq_mandatory_sets(sub, flags=flags) if min_c >= 1 else []
            if is_variable:
                cs = _seq_charset(sub, flags=flags) or _ALL_CHARS
                span = 0 if is_unbounded else int(max_c - min_c + 1)
                item: _PathItem = ((cs, is_unbounded, span), msets)
            else:
                item = (None, msets)
            for p in paths:
                p.append(item)
        elif op in (_re_const.ASSERT, _re_const.ASSERT_NOT):
            # Validate lookaround sub-expressions so `(?=(?:a|aa)*22)` cannot bypass branch/ReDoS limits.
            for lp in _unroll_linear_paths(av[1], flags=flags):
                _check_linear_path_redos(lp)
            for p in paths:
                p.append((None, []))
        else:
            msets = _seq_mandatory_sets([(op, av)], flags=flags)
            for p in paths:
                p.append((None, msets))
    return paths


def _check_linear_path_redos(path: list[_PathItem]) -> None:
    """Validate one unrolled linear path against polynomial & exponential backtracking."""
    unbounded_count = sum(1 for vr, _m in path if vr is not None and vr[1])
    if unbounded_count > MAX_UNBOUNDED_QUANTIFIERS:
        raise ValueError(
            f"anti_pattern exceeds {MAX_UNBOUNDED_QUANTIFIERS} unbounded quantifiers per branch"
        )
    var_positions = [idx for idx, (vr, _m) in enumerate(path) if vr is not None]
    if len(var_positions) > MAX_VARIABLE_REPEATS_PER_PATH:
        raise ValueError(
            f"anti_pattern exceeds {MAX_VARIABLE_REPEATS_PER_PATH} variable quantifiers per branch (ReDoS risk)"
        )
    if len(var_positions) < 2:
        return

    # Track adjacency graph of unseparated overlapping bounded repeats to cap cluster product.
    bounded_overlap_adj: dict[int, set[int]] = {}
    for p_idx in range(len(var_positions)):
        i = var_positions[p_idx]
        vi = path[i][0]
        assert vi is not None
        cs_i, unb_i, _span_i = vi
        for q_idx in range(p_idx + 1, len(var_positions)):
            j = var_positions[q_idx]
            vj = path[j][0]
            assert vj is not None
            cs_j, unb_j, _span_j = vj
            if cs_i.isdisjoint(cs_j):
                continue
            between_mandatory: list[frozenset[int]] = []
            for mid in range(i + 1, j):
                between_mandatory.extend(path[mid][1])
            separated = any(
                mset.isdisjoint(cs_i) or mset.isdisjoint(cs_j)
                for mset in between_mandatory
            )
            if separated:
                continue
            if unb_i or unb_j:
                raise ValueError(
                    "anti_pattern has overlapping unbounded quantifiers without a disjoint "
                    "mandatory separator (ReDoS risk)"
                )
            bounded_overlap_adj.setdefault(i, set()).add(j)
            bounded_overlap_adj.setdefault(j, set()).add(i)

    # Connected components of overlapping unseparated bounded variable repeats:
    # product of (max_c - min_c + 1) across a component must stay <= MAX_OVERLAP_BOUNDED_PRODUCT.
    visited: set[int] = set()
    for node in bounded_overlap_adj:
        if node in visited:
            continue
        stack = [node]
        prod = 1
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            vcur = path[cur][0]
            assert vcur is not None
            prod *= max(1, vcur[2])
            if prod > MAX_OVERLAP_BOUNDED_PRODUCT:
                raise ValueError(
                    "anti_pattern has overlapping bounded quantifiers whose backtracking "
                    f"product exceeds {MAX_OVERLAP_BOUNDED_PRODUCT} (ReDoS risk)"
                )
            stack.extend(bounded_overlap_adj.get(cur, ()))


def validate_anti_pattern(pattern: str | None) -> str | None:
    """Validate and normalize an optional regex anti-pattern. Raises ``ValueError`` if unsafe."""
    if pattern is None:
        return None
    cleaned = pattern.strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_ANTI_PATTERN_LEN:
        raise ValueError(
            f"anti_pattern must be <= {MAX_ANTI_PATTERN_LEN} characters, got {len(cleaned)}"
        )
    try:
        parsed = _re_parser.parse(cleaned)
        re.compile(cleaned)
    except re.error as exc:
        raise ValueError(f"invalid anti_pattern regex: {exc}") from exc

    flags = getattr(parsed.state, "flags", 0)
    if flags & re.DOTALL:
        raise ValueError("anti_pattern must not enable DOTALL (?s)")

    def _walk(nodes, *, in_repeat: bool, in_lookaround: bool, depth: int) -> None:
        if depth > MAX_GROUP_DEPTH:
            raise ValueError(f"anti_pattern nesting exceeds depth {MAX_GROUP_DEPTH}")
        for op, av in nodes:
            if op in (_re_const.GROUPREF, _re_const.GROUPREF_EXISTS):
                raise ValueError("anti_pattern must not use backreferences")
            if op in _REPEAT_OPS:
                min_c, max_c, sub = av
                if max_c == 0:
                    raise ValueError("anti_pattern must not contain zero-count repeats {0}")
                is_unbounded = max_c == _re_const.MAXREPEAT
                is_variable_or_multi = is_unbounded or max_c > 1 or min_c != max_c
                if in_lookaround and is_variable_or_multi:
                    raise ValueError("anti_pattern must not place quantifiers inside lookarounds")
                if min_c > MAX_BOUNDED_REPEAT or (not is_unbounded and max_c > MAX_BOUNDED_REPEAT):
                    raise ValueError(
                        f"anti_pattern repeat count exceeds limit {MAX_BOUNDED_REPEAT}"
                    )
                if in_repeat and is_variable_or_multi:
                    raise ValueError("anti_pattern must not contain nested quantifiers")
                # An outer optional group `(?:...)?` (not already inside a repeat) executes at most
                # once and is unrolled into 2 arms `[empty, sub]` by `_unroll_linear_paths`, so
                # patterns like `(?:async\s+)?def\s+\w+` stay safe without tripping nested-quantifier.
                is_outer_optional_group = (
                    not in_repeat
                    and min_c == 0
                    and max_c == 1
                    and _contains_repeat_or_branch(sub)
                )
                child_in_repeat = in_repeat or (is_variable_or_multi and not is_outer_optional_group)
                _walk(
                    sub,
                    in_repeat=child_in_repeat,
                    in_lookaround=in_lookaround,
                    depth=depth + 1,
                )
            elif op == _re_const.SUBPATTERN:
                add_flags = int(av[1])
                if add_flags & re.DOTALL:
                    raise ValueError("anti_pattern must not enable scoped DOTALL (?s:...)")
                _walk(av[3], in_repeat=in_repeat, in_lookaround=in_lookaround, depth=depth + 1)
            elif _ATOMIC_GROUP is not None and op == _ATOMIC_GROUP:
                _walk(av, in_repeat=in_repeat, in_lookaround=in_lookaround, depth=depth + 1)
            elif op == _re_const.BRANCH:
                if in_repeat:
                    raise ValueError("anti_pattern must not place alternation inside a repeat")
                for branch in av[1]:
                    _walk(branch, in_repeat=in_repeat, in_lookaround=in_lookaround, depth=depth + 1)
            elif op in (_re_const.ASSERT, _re_const.ASSERT_NOT):
                _walk(av[1], in_repeat=in_repeat, in_lookaround=True, depth=depth + 1)

    _walk(parsed, in_repeat=False, in_lookaround=False, depth=0)
    for path in _unroll_linear_paths(parsed, flags=flags):
        _check_linear_path_redos(path)
    return cleaned


def validate_applies_to(applies_to: str | None) -> str | None:
    """Validate optional comma-separated relative glob(s) for a Playbook rule."""
    if applies_to is None:
        return None
    parts = [p.strip() for p in applies_to.split(",") if p.strip()]
    if not parts:
        return None
    normalized = [normalize_relative_path(p) for p in parts]
    return ",".join(normalized)


def path_matches_applies_to(rel_path: str, applies_to: str | None, *, case_sensitive: bool = True) -> bool:
    """True when ``applies_to`` is empty or any comma-separated glob matches ``rel_path``."""
    if not applies_to or not applies_to.strip():
        return True
    for raw in applies_to.split(","):
        pat = raw.strip()
        if not pat:
            continue
        try:
            if path_matches(rel_path, pat, case_sensitive=case_sensitive):
                return True
        except ValueError:
            continue
    return False


def _find_inline_comment_start(line: str, *, language: str | None = None) -> int | None:
    """Return the column of a real inline ``#`` or ``//`` comment outside string literals.

    Respects Python (where ``//`` is floor division, never a comment) vs C/JS/Go/Rust/Java
    (where ``//`` is a comment and ``#`` is not).
    """
    lang = (language or "").strip().lower()
    allow_hash = lang in ("", "python", "py", "sh", "bash", "yaml", "yml", "toml", "ruby", "rb")
    allow_slashes = lang not in ("python", "py", "sh", "bash", "yaml", "yml", "toml", "ruby", "rb")
    quote: str | None = None
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            continue
        if allow_hash and ch == "#":
            return i
        if allow_slashes and ch == "/" and i + 1 < n and line[i + 1] == "/":
            # When language is unknown, avoid misclassifying Python floor division `x // 2`
            if lang == "" and i > 0 and line[:i].rstrip().endswith((")", "]", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9")):
                i += 2
                continue
            if lang == "" and i > 0:
                prev_nonspace = line[:i].rstrip()
                if prev_nonspace and (prev_nonspace[-1].isalnum() or prev_nonspace[-1] == "_") and not prev_nonspace.endswith((";", "{", "}", ":")):
                    # Heuristic: `total // 2` has an expression before `//` AND no statement end
                    after = line[i + 2:].lstrip()
                    if after and (after[0].isdigit() or after[0] in ("(", "-")):
                        i += 2
                        continue
            return i
        i += 1
    return None


def _match_is_pure_comment(code: str, start: int, end: int, *, language: str | None = None) -> bool:
    """True if the entire match falls on a pure comment line or after an inline comment
    marker, while keeping real code lines (``*args``, ``*ptr``, Python ``//``) and string
    literals intact."""
    line_start = code.rfind("\n", 0, start) + 1
    line_end = code.find("\n", end)
    if line_end == -1:
        line_end = len(code)
    if "\n" in code[start:end]:
        return False
    line = code[line_start:line_end]
    stripped = line.lstrip()
    if stripped.startswith(("#", "//", "/*", "*/")) or stripped == "*" or stripped.startswith("* "):
        return True
    comment_col = _find_inline_comment_start(line, language=language)
    if comment_col is not None and (start - line_start) >= comment_col:
        return True
    return False


def has_oversized_scan_line(code: str) -> bool:
    """True when ``code[:MAX_SCAN_CHARS]`` contains a ``\\n``-delimited line longer than
    ``MAX_LINE_LEN_FOR_SCAN``.

    Shared by ``match_anti_pattern_on_code`` and ``mistake_guard`` so both agree identically
    on whether a chunk was skipped (using ``split("\\n")`` rather than ``splitlines()`` so
    ``\\r``, ``\\x0c``, ``\\x1c``–``\\x1f``, ``\\u2028`` never cause guard/matcher drift).
    """
    return any(len(line) > MAX_LINE_LEN_FOR_SCAN for line in code[:MAX_SCAN_CHARS].split("\n"))


def match_anti_pattern_on_code(
    pattern: str,
    code: str,
    *,
    language: str | None = None,
) -> tuple[int, str] | None:
    """Safely search ``code`` for ``pattern``; returns ``(0-based line offset, line snippet)``
    or ``None`` if absent, minified, unsafe, or inside a comment."""
    if not code or not pattern:
        return None
    snippet = code[:MAX_SCAN_CHARS]
    if has_oversized_scan_line(snippet):
        return None
    try:
        validated = validate_anti_pattern(pattern)
        if not validated:
            return None
        compiled = re.compile(validated)
    except (ValueError, re.error):
        return None

    for m in compiled.finditer(snippet):
        if _match_is_pure_comment(snippet, m.start(), m.end(), language=language):
            continue
        line_offset = snippet.count("\n", 0, m.start())
        line_start = snippet.rfind("\n", 0, m.start()) + 1
        line_end = snippet.find("\n", m.end())
        if line_end == -1:
            line_end = len(snippet)
        return line_offset, snippet[line_start:line_end].strip()[:140]
    return None
