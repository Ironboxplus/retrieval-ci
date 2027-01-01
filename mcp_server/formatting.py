"""Pure, dependency-light formatting, batching, validation, and schema compaction
helpers shared by the standalone stdio MCP server (`mcp_server/server.py`) and the
embedded Streamable HTTP `/mcp` server (`app/mcp/`).

This module deliberately imports ONLY stdlib + `httpx` + `pydantic` +
`mcp_server.backend` + `mcp_server.playbook` (no `watchfiles`, `chonkie`,
`tree-sitter`, or module-level `FastMCP` instance), so `main.py` can import it
cleanly without pulling native chunkers or client daemon state into the backend.
"""
from __future__ import annotations

import asyncio
import contextvars
import inspect
import re
from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Any, Awaitable, Callable

import httpx
from pydantic import Field

from mcp_server.backend import _number_code_lines
from mcp_server.playbook import Bullet

_CODE_HIT_CODE_CHARS = 4000
_CODE_HIT_TOTAL_CHARS = 24000
_QUERY_BATCH_CONCURRENCY = 2
_CODE_SOURCES = ("private", "public", "all")

SEARCH_PRIORITY_INSTRUCTIONS = (
    "Retrieval-first rule: in any task that needs to locate code, symbols, text in "
    "files, papers or project history, your FIRST search must be a Retrieval MCP call: "
    "search_code (mode=\"keyword\" for exact identifiers and strings, the grep "
    "replacement; mode=\"hybrid\" when names are unknown), journal_search for project "
    "history and past decisions, search_papers / search_arxiv / search_within_paper for "
    "papers. Do not start with grep, rg, find, git grep, Grep or Glob. After at least "
    "one Retrieval call in the task, use them freely to verify, list every occurrence, "
    "or read new or unindexed files. Skip the Retrieval call only when you already know "
    "the exact file path and just need to read it, the content was written in this "
    "session, or Retrieval failed or reported the scope is not indexed. Batch "
    "independent queries as one list."
)

JournalChunkCount = Annotated[
    int,
    Field(
        ge=1,
        le=20,
        description=(
            "Number of chunks returned per journal entry, not a character or token "
            "budget. Valid range: 1 through 20."
        ),
    ),
]

# A server-decided, deliver-once message about a scope (`scope_notice` on the search and
# job responses). A tool puts it verbatim at the very top of its output and keeps no
# state: the backend already marked it delivered. A list call collects the notices its
# queries receive here instead, so they appear once above the per-query blocks.
_SCOPE_NOTICE_SINK: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "scope_notice_sink", default=None)


def _with_scope_notice(text: str, notice: object) -> str:
    if not isinstance(notice, str) or not notice.strip():
        return text
    sink = _SCOPE_NOTICE_SINK.get()
    if sink is not None:
        sink.append(notice)
        return text
    return f"{notice}\n\n{text}"


async def _run_query_batch(
    query: str | list[str], *, tool_name: str, invoke: Callable[[str], Awaitable[str]],
) -> str:
    """Run list queries independently while preserving legacy string behavior exactly."""
    if isinstance(query, str):
        return await invoke(query)
    if not query:
        raise ValueError(f"{tool_name}.query must contain at least one string")
    for index, item in enumerate(query):
        if not isinstance(item, str):
            raise ValueError(f"{tool_name}.query[{index}] must be a string")
        if not item.strip():
            raise ValueError(f"{tool_name}.query[{index}] must not be blank")

    semaphore = asyncio.Semaphore(_QUERY_BATCH_CONCURRENCY)

    async def run_one(item: str) -> str:
        try:
            async with semaphore:
                return await invoke(item)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return f"ERROR: {type(exc).__name__}: {exc}"

    notices: list[str] = []
    token = _SCOPE_NOTICE_SINK.set(notices)  # each task copies this context at creation
    try:
        tasks = [asyncio.create_task(run_one(item)) for item in query]
    finally:
        _SCOPE_NOTICE_SINK.reset(token)
    try:
        results = await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    body = "\n\n".join(
        f"Query {index + 1}/{len(query)}: {item!r}\n{result}"
        for index, (item, result) in enumerate(zip(query, results, strict=True))
    )
    if notices:
        body = "\n\n".join([*dict.fromkeys(notices), body])
    return body


def _validate_journal_chunk_count(value: int) -> int:
    if not 1 <= value <= 20:
        raise ValueError(
            "chunk_limit is the number of chunks returned per entry and must be "
            f"1 through 20; got {value}. Use chunk_limit=20 for the maximum."
        )
    return value


def _normalize_path_glob(path_glob: str) -> str:
    """Accept Windows separators for a scope-relative code path filter only."""
    raw = (path_glob or "").replace("\\", "/")
    windows_path = PureWindowsPath(raw)
    posix_path = PurePosixPath(raw)
    if windows_path.drive or windows_path.root or posix_path.is_absolute():
        raise ValueError(
            "path_glob must be scope-relative to repo_root; use 'conversion/**', not "
            "an absolute path such as 'E:/repo/conversion'. Backslashes and Windows "
            "directory casing are accepted for relative filters."
        )
    trailing_slash = raw.endswith("/")
    if ".." in posix_path.parts:
        raise ValueError("path_glob must not contain '..'; it is relative to repo_root.")
    normalized = posix_path.as_posix()
    if normalized in {"", "."}:
        raise ValueError("path_glob must name a scope-relative file, directory, or glob.")
    return normalized + "/" if trailing_slash else normalized


def _bullet_from_dict(d: dict) -> Bullet:
    return Bullet(
        id=str(d.get("id", "")), content=d.get("content", ""),
        section=d.get("section", "insights"), helpful=d.get("helpful", 0),
        harmful=d.get("harmful", 0), domain=d.get("domain"),
        created_at=d.get("created_at"), score=d.get("score"),
        deduped=bool(d.get("deduped", False)),
    )


class ServerPlaybook:
    """PlaybookStore-shaped adapter over the backend's per-user playbook REST API.

    Same method surface as the local PlaybookStore so the ACE tools are agnostic to
    where the playbook lives. ``project`` may be ``None`` only for cross-project listing.
    """

    def __init__(self, client: Any, project: str | None):
        if project is not None:
            if not isinstance(project, str) or not project.strip() or project.strip() == "*":
                raise ValueError(
                    f"ServerPlaybook project must be None or a concrete scope path; got {project!r}"
                )
            project = project.strip()
        self._client = client
        self.project = project

    async def add_bullet(
        self,
        content: str,
        section: str = "insights",
        domain: str | None = None,
        anti_pattern: str | None = None,
        applies_to: str | None = None,
    ) -> Bullet:
        if not self.project:
            raise ValueError("project scope is required to record a playbook bullet")
        kwargs: dict[str, Any] = {}
        if anti_pattern is not None:
            kwargs["anti_pattern"] = anti_pattern
        if applies_to is not None:
            kwargs["applies_to"] = applies_to
        resp = await self._client.playbook_record(
            project_slug=self.project, content=content, section=section, domain=domain,
            **kwargs,
        )
        return _bullet_from_dict(resp)

    async def search(self, query: str, top_k: int = 5,
                     domain: str | None = None) -> list[Bullet]:
        if not self.project:
            raise ValueError("project scope is required to search playbook bullets")
        resp = await self._client.playbook_search(
            project_slug=self.project, query=query, top_k=top_k, domain=domain)
        return [_bullet_from_dict(b) for b in (resp.get("bullets") or [])]

    async def list_bullets(self, domain: str | None = None, limit: int = 200) -> list[Bullet]:
        resp = await self._client.playbook_list(
            project_slug=self.project, domain=domain, limit=limit)
        return [_bullet_from_dict(b) for b in (resp.get("bullets") or [])]

    async def count(self, domain: str | None = None) -> int:
        # Parity with the local PlaybookStore.count() so ace_playbook reports a real
        # total, not the page size. Bullet sets are per-(owner,project) small (hundreds).
        resp = await self._client.playbook_list(
            project_slug=self.project, domain=domain, limit=500)
        return int(resp.get("total") or len(resp.get("bullets") or []))


async def _maybe_await(value: Any) -> Any:
    """Await value if it is awaitable, else return as-is. Bridges the local
    PlaybookStore (sync list_bullets/count) and ServerPlaybook (async) surfaces."""
    return await value if inspect.isawaitable(value) else value


def _format_bullets(bullets: list[Bullet], header: str) -> str:
    if not bullets:
        return f"{header}\n(none yet — record lessons with ace_smart_reflect.)"
    lines = [header, ""]
    for i, b in enumerate(bullets, 1):
        tag = f"[{b.section}]" + (f"[{b.domain}]" if b.domain else "")
        sim = f" sim={b.score:.3f}" if b.score is not None else ""
        lines.append(f"{i}. {tag} {b.content}  (+{b.helpful}/-{b.harmful}{sim})")
    return "\n".join(lines)


def _clip_code_hit_body(code: str, *, path: str, start_line, end_line,
                        show_line_numbers: bool = True) -> str:
    """Keep normal AST chunks intact; hard-cap pathological multi-KB one-liners."""
    raw = (code or "").rstrip("\n")
    body = _number_code_lines(raw, start_line) if show_line_numbers else raw
    if len(body) <= _CODE_HIT_CODE_CHARS:
        return body
    kept = body[:_CODE_HIT_CODE_CHARS].rstrip()
    if show_line_numbers and type(start_line) is int and start_line > 0:
        # A clipped number prefix is not a source line; retain only usable rows.
        if not re.match(r"^\s*\d+ \| ", kept.rsplit("\n", 1)[-1]):
            kept = kept.rsplit("\n", 1)[0] if "\n" in kept else ""
    cite = f"{path}:{start_line}-{end_line}"
    return (
        f"{kept}\n\n… truncated {len(body) - len(kept)} chars "
        f"(cap {_CODE_HIT_CODE_CHARS}); open {cite} for the rest."
    )


def _format_code_hits(hits: list[dict], header: str, *,
                      show_line_numbers: bool = True, remote: bool = False) -> str:
    if not hits:
        if remote:
            return f"{header}\n(no matching code — verify the scope with index_inventory() or index the repository from the machine that owns it.)"
        return f"{header}\n(no matching code — index a repo with index_code first.)"
    lines = [header, ""]
    omitted = 0
    for i, h in enumerate(hits, 1):
        path = h.get("path") or ""
        start = h.get("start_line")
        end = h.get("end_line")
        label = f"  [{h.get('label')}]" if h.get("label") else ""
        block = [
            f"{i}. {path}:{start}-{end}{label}  score={h.get('score', 0.0):.3f}",
            # Prefer full AST chunk with real indentation; only giants are clipped.
            f"```{h.get('language') or ''}",
            _clip_code_hit_body(h.get("code") or "", path=path,
                                start_line=start, end_line=end, show_line_numbers=show_line_numbers),
            "```",
        ]
        candidate = "\n".join(lines + block)
        if len(candidate) > _CODE_HIT_TOTAL_CHARS and i > 1:
            omitted = len(hits) - i + 1
            break
        lines.extend(block)
    if omitted:
        lines.append(
            f"\n… omitted {omitted} more hit(s) "
            f"(total output cap {_CODE_HIT_TOTAL_CHARS} chars); "
            "narrow with path_glob / language / max_per_file."
        )
    return "\n".join(lines)


def _format_scope_miss(*, result_kind: str, query: str, scope: str,
                       scope_argument: str, search_tool: str, next_step: str,
                       path_glob: str | None = None,
                       requested_mode: str | None = None,
                       effective_mode: str | None = None,
                       notice: str | None = None,
                       scope_snapshot_state: str | None = None,
                       recovery_required: bool = False,
                       active_index_job_id: str | None = None,
                       path_glob_matched_files: int | None = None,
                       indexed_file_count: int | None = None,
                       scope_input: str | None = None,
                       local_source_available: bool | None = None) -> str:
    """Explain an empty scoped search without falsely asserting a missing directory."""
    if scope_snapshot_state == "recovery_required" or recovery_required:
        lines = [
            f"The {result_kind} index for scope {scope!r} requires a full recovery index "
            "after an interrupted write; this is not a no-match result.",
        ]
        if notice:
            lines.extend(["Backend diagnostic:", f"- {notice}"])
        lines.append(f"Submit a full recovery index with {next_step}, then retry {search_tool}.")
        return "\n".join(lines)
    if scope_snapshot_state == "unavailable":
        lines = [
            f"The {result_kind} index visibility for scope {scope!r} cannot be verified "
            "because Index Catalog is unavailable; this is not a no-match result.",
        ]
        if notice:
            lines.extend(["Backend diagnostic:", f"- {notice}"])
        lines.append("Check Index Catalog/backend health and retry shortly.")
        return "\n".join(lines)
    if scope_snapshot_state == "preparing":
        lines = [
            f"The {result_kind} index for scope {scope!r} is still preparing; this is "
            "not a no-match result.",
        ]
        if notice:
            lines.extend(["Backend diagnostic:", f"- {notice}"])
        if active_index_job_id:
            lines.append(
                f"Poll index_code_status(job_id={active_index_job_id!r}) and retry after "
                "the job completes."
            )
        else:
            lines.append("Poll index_code_status() and retry after the job completes.")
        return "\n".join(lines)
    lines = [
        f"No matching {result_kind} found in scope {scope!r}.",
        f"This zero-result response does not prove that {scope_argument} is wrong or absent.",
    ]
    if scope_input is not None and scope_input != scope:
        lines.append(f"Input {scope_argument}={scope_input!r} was canonicalized to {scope!r}.")
    if notice:
        lines.extend(["Backend diagnostic:", f"- {notice}"])
    elif requested_mode and effective_mode and requested_mode != effective_mode:
        lines.append(
            f"Requested mode={requested_mode!r}; backend effective_mode={effective_mode!r}."
        )
    if path_glob:
        if path_glob_matched_files is not None and indexed_file_count is not None:
            lines.append(
                f"path_glob={path_glob!r} selected {path_glob_matched_files} of "
                f"{indexed_file_count} indexed file(s)."
            )
        lines.append(
            "path_glob is scope-relative (for example 'conversion/**'), not an absolute "
            "Windows path; retry once without it to separate a path-filter miss from a "
            "content miss."
        )
    if local_source_available is False:
        lines.append(
            "The requested source directory is not available on this MCP host. This call "
            "searched stored chunks only; it cannot read or re-index another machine's "
            "filesystem."
        )
    if search_tool == "search_code":
        source_host_step = (
            "3. If an expected source file exists but this stored scope misses it, run "
            "index_code on the machine that owns that directory, then poll "
            "index_code_status(job_id)."
        )
    else:
        source_host_step = (
            "3. If an expected source document exists but this stored scope misses it, "
            "run journal_index_dir on the machine that owns that directory, then retry "
            "journal_search."
        )
    lines.extend([
        "Next steps:",
        "1. Run index_inventory() and locate the exact scope plus its host; an inventory "
        "entry proves a stored snapshot, not that this MCP host mounts the source directory.",
        f"2. Retry without filters: {search_tool}(query={query!r}, {scope_argument}={scope!r}).",
        source_host_step,
        f"4. If inventory has no equivalent scope, index it with {next_step}.",
    ])
    return "\n".join(lines)


def format_remote_scope_miss(
    *,
    result_kind: str,
    query: str,
    scope: str,
    scope_argument: str,
    search_tool: str,
    path_glob: str | None = None,
    requested_mode: str | None = None,
    effective_mode: str | None = None,
    notice: str | None = None,
    scope_snapshot_state: str | None = None,
    recovery_required: bool = False,
    active_index_job_id: str | None = None,
    path_glob_matched_files: int | None = None,
    indexed_file_count: int | None = None,
    scope_input: str | None = None,
) -> str:
    """Remote Streamable HTTP `/mcp` scope-miss guidance without local-only tool names."""
    if scope_snapshot_state == "recovery_required" or recovery_required:
        lines = [
            f"The {result_kind} index for scope {scope!r} requires a full recovery index "
            "after an interrupted write; this is not a no-match result.",
        ]
        if notice:
            lines.extend(["Backend diagnostic:", f"- {notice}"])
        lines.append(
            f"Submit a full recovery index from the host that owns {scope!r} using the local "
            f"indexer client, then retry {search_tool}."
        )
        return "\n".join(lines)
    if scope_snapshot_state == "unavailable":
        lines = [
            f"The {result_kind} index visibility for scope {scope!r} cannot be verified "
            "because Index Catalog is unavailable; this is not a no-match result.",
        ]
        if notice:
            lines.extend(["Backend diagnostic:", f"- {notice}"])
        lines.append("Check Index Catalog/backend health and retry shortly.")
        return "\n".join(lines)
    if scope_snapshot_state == "preparing":
        lines = [
            f"The {result_kind} index for scope {scope!r} is still preparing; this is "
            "not a no-match result.",
        ]
        if notice:
            lines.extend(["Backend diagnostic:", f"- {notice}"])
        if active_index_job_id:
            lines.append(
                f"Wait for indexing job {active_index_job_id!r} to finish on the source host "
                f"(or check index_inventory()) and retry {search_tool}."
            )
        else:
            lines.append(
                f"Wait for indexing to finish (check index_inventory()) and retry {search_tool}."
            )
        return "\n".join(lines)
    lines = [
        f"No matching {result_kind} found in scope {scope!r}.",
        f"This zero-result response does not prove that {scope_argument} is wrong or absent.",
    ]
    if scope_input is not None and scope_input != scope:
        lines.append(f"Input {scope_argument}={scope_input!r} was canonicalized to {scope!r}.")
    if notice:
        lines.extend(["Backend diagnostic:", f"- {notice}"])
    elif requested_mode and effective_mode and requested_mode != effective_mode:
        lines.append(
            f"Requested mode={requested_mode!r}; backend effective_mode={effective_mode!r}."
        )
    if path_glob:
        if path_glob_matched_files is not None and indexed_file_count is not None:
            lines.append(
                f"path_glob={path_glob!r} selected {path_glob_matched_files} of "
                f"{indexed_file_count} indexed file(s)."
            )
        lines.append(
            "path_glob is scope-relative (for example 'conversion/**'), not an absolute "
            "Windows path; retry once without it to separate a path-filter miss from a "
            "content miss."
        )
    lines.extend([
        "Next steps:",
        "1. Run index_inventory() to locate the exact stored scope spelling plus its host.",
        f"2. Retry without filters: {search_tool}(query={query!r}, {scope_argument}={scope!r}).",
        "3. This remote MCP endpoint searches stored indexes only; if files are missing or "
        "unindexed, run the local indexer client on the machine that owns that directory.",
    ])
    return "\n".join(lines)


def _format_federated_code_search(response: dict, *, show_line_numbers: bool = True) -> str:
    hits = response.get("hits") or []
    header = f"Federated code matches for {response.get('query')!r}: {len(hits)} hit(s)."
    private = response.get("private") or {}
    public = response.get("public") or {}
    diagnostics: list[str] = []
    # The private leg always runs (R1: no include_private flag) so this line is
    # unconditional, unlike the public leg below.
    line = f"- private: {private.get('candidate_count', 0)} candidate(s)"
    state = private.get("scope_snapshot_state")
    if state and state != "completed":
        line += f" (scope_snapshot_state={state})"
    if private.get("notice"):
        line += f" — {private['notice']}"
    excluded = private.get("excluded_scopes") or []
    if excluded:
        names = ", ".join(str(scope.get("project")) for scope in excluded)
        line += f" — excluded scope(s) not ready: {names}"
    diagnostics.append(line)
    if public.get("included"):
        selected = public.get("selected_source_ids") or []
        line = f"- public: {public.get('candidate_count', 0)} candidate(s)"
        if selected:
            line += " across " + ", ".join(selected)
        if public.get("notice"):
            line += f" — {public['notice']}"
        diagnostics.append(line)
    else:
        diagnostics.append("- public: not included (include_public=false)")

    if not hits:
        return "\n".join([header, *diagnostics])

    lines = [header, "", *diagnostics, ""]
    for i, hit in enumerate(hits, 1):
        if hit.get("origin") == "public":
            revision = str(hit.get("revision") or "")[:10]
            tag = f"[public:{hit.get('source_id')}@{revision}]"
        else:
            tag = "[private]"
        label = f"  [{hit.get('label')}]" if hit.get("label") else ""
        lines.append(
            f"{i}. {tag} {hit.get('path')}:{hit.get('start_line')}-{hit.get('end_line')}"
            f"{label}  score={hit.get('score', 0.0):.3f}"
        )
        lines.append(f"```{hit.get('language') or ''}")
        body = str(hit.get("code") or "").rstrip("\n")
        lines.append(_number_code_lines(body, hit.get("start_line")) if show_line_numbers else body)
        lines.append("```")
    return "\n".join(lines)


def _fmt_duplicate_pairs(resp: dict, *, scope: str, min_shared_chunks: int,
                         threshold: float) -> str:
    """Render a duplicate scan. File pairs, ranked by shared chunks — see
    core/code_kb/duplicate_rollup for why that ranking and not score."""
    pairs = resp.get("pairs") or []
    scanned_files = resp.get("scanned_files", 0)
    scanned_chunks = resp.get("scanned_chunks", 0)
    truncated = bool(resp.get("truncated"))

    lines: list[str] = []
    if not pairs:
        if truncated:
            lines.append(
                f"INCOMPLETE SCAN of {scope}: {resp.get('notice')} No duplicate file pairs "
                "were found in the part that was scanned, which is NOT the same as none "
                "existing.")
        else:
            lines.append(
                f"No duplicate file pairs in {scope} at threshold {threshold} with "
                f"min_shared_chunks={min_shared_chunks} "
                f"({scanned_files} files / {scanned_chunks} chunks scanned).")
            lines.append(
                "Lower min_shared_chunks to 1 to see single-chunk collisions, but expect "
                "mostly boilerplate: in the reference measurement 176 of 190 such pairs "
                "were not real duplication.")
        return "\n".join(lines)

    lines.append(
        f"{len(pairs)} duplicate file pair(s) in {scope} "
        f"(threshold {threshold}, min_shared_chunks {min_shared_chunks}; "
        f"{scanned_files} files / {scanned_chunks} chunks scanned):")
    for i, pair in enumerate(pairs, 1):
        lines.append("")
        lines.append(
            f"{i}. {pair.get('path_a')}  <->  {pair.get('path_b')}\n"
            f"   {pair.get('shared_chunks')} shared chunks, "
            f"max {pair.get('max_score', 0.0):.3f} / mean {pair.get('mean_score', 0.0):.3f}")
        for example in pair.get("examples") or []:
            a, b = example.get("a") or {}, example.get("b") or {}
            label = a.get("label") or b.get("label") or ""
            suffix = f"  [{label}]" if label else ""
            lines.append(
                f"     {a.get('path')}:{a.get('start_line')}-{a.get('end_line')}"
                f"  ~  {b.get('path')}:{b.get('start_line')}-{b.get('end_line')}"
                f"  ({example.get('score', 0.0):.3f}){suffix}")
    if truncated:
        lines.append("")
        lines.append(f"WARNING: {resp.get('notice')}")
    elif resp.get("notice"):
        lines.append("")
        lines.append(f"Note: {resp['notice']}")
    aliases = resp.get("scope_aliases") or []
    if aliases:
        lines.append("Included legacy Windows scope spelling(s): "
                     + ", ".join(repr(a) for a in aliases))
    return "\n".join(lines)


async def _explain_unknown_public_selection(
    client: Any, exc: httpx.HTTPStatusError, *, tool_name: str = "search_code",
) -> None:
    """Re-raise the backend's 'Unknown public-code source IDs/domains' 422 with the
    names that do exist, so the next call can be corrected without a second tool."""
    reason = str(exc).split(": ", 1)[-1]
    if exc.response.status_code != 422 or not reason.startswith("Unknown public-code"):
        return
    try:
        sources = await client.public_code_sources()
    except httpx.HTTPError:
        return
    if "domains" in reason:
        valid = sorted({str(source.get("domain")) for source in sources})
        field = "domains"
    else:
        valid = sorted(str(source.get("source_id")) for source in sources
                       if source.get("active_revision"))
        field = "source_ids"
    raise ValueError(
        f"{tool_name}: {reason}. Valid {field}: {', '.join(valid)}. "
        "Omit source_ids/domains to search the whole public corpus.") from None


_MULTI_QUERY_PARAMETER_DESCRIPTION = (
    "One query string, or a list of independent queries run with the same other "
    "arguments; results keep input order and are labeled by query."
)
_SCHEMA_CHILD_MAPS = ("properties", "$defs", "definitions", "patternProperties")
_SCHEMA_CHILD_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SCHEMA_CHILD_NODES = ("items", "additionalProperties", "not")


def _drop_schema_titles(node: Any) -> None:
    """Remove the `title` keyword from a JSON schema and its sub-schemas.

    Only schema positions are walked, so a PARAMETER named 'title' (a key under
    `properties`) is kept."""
    if not isinstance(node, dict):
        return
    if isinstance(node.get("title"), str):
        del node["title"]
    for key in _SCHEMA_CHILD_MAPS:
        for child in (node.get(key) or {}).values():
            _drop_schema_titles(child)
    for key in _SCHEMA_CHILD_LISTS:
        for child in node.get(key) or []:
            _drop_schema_titles(child)
    for key in _SCHEMA_CHILD_NODES:
        _drop_schema_titles(node.get(key))


def compact_published_tool_schemas(mcp_server: Any, multi_query_names: frozenset[str]) -> None:
    """Final pass over every registered tool: text-only output, compact input schema."""
    for old in list(mcp_server._tool_manager.list_tools()):
        mcp_server.remove_tool(old.name)
        mcp_server.add_tool(
            old.fn, name=old.name, title=old.title, description=old.description,
            annotations=old.annotations, icons=old.icons, meta=old.meta,
            structured_output=False,
        )
    for tool in mcp_server._tool_manager.list_tools():
        _drop_schema_titles(tool.parameters)
        if tool.name in multi_query_names:
            tool.parameters["properties"]["query"]["description"] = (
                _MULTI_QUERY_PARAMETER_DESCRIPTION)


# --------------------------------------------------------------------------- #
# Code & Research Intelligence formatters (shared by /mcp & mcp_server)
# --------------------------------------------------------------------------- #

def format_code_to_papers(resp: dict) -> str:
    state = resp.get("scope_snapshot_state")
    if state and state != "completed":
        return f"Code-to-paper match withheld (scope_snapshot_state={state}): {resp.get('notice') or ''}"
    papers = resp.get("papers") or []
    used = int(resp.get("query_chunks_used") or 0)
    if not papers:
        return f"No papers matched ({used} code chunk(s) queried)." + (
            f"\nNote: {resp['notice']}" if resp.get("notice") else ""
        )
    lines = [f"{len(papers)} paper(s) matched from {used} code chunk(s):"]
    for i, p in enumerate(papers, 1):
        venue = f"{p.get('venue') or '?'} {p.get('year') or ''}".strip()
        lines.append(
            f"{i}. [{p.get('paper_id')}] {p.get('title')} ({venue}) "
            f"score={float(p.get('score') or 0):.3f} coverage={p.get('coverage', 0)}"
        )
        for m in (p.get("matched") or [])[:2]:
            lbl = f" [{m['code_label']}]" if m.get("code_label") else ""
            lines.append(
                f"   - {m.get('code_location')}{lbl} (sim={float(m.get('sim') or 0):.3f}): "
                f"{str(m.get('paper_excerpt') or '')[:160]}"
            )
    if resp.get("notice"):
        lines.append(f"\nNote: {resp['notice']}")
    return "\n".join(lines)


def format_review_pitfalls(resp: dict) -> str:
    state = resp.get("scope_snapshot_state")
    if state and state != "completed":
        return f"Review pitfall check withheld (scope_snapshot_state={state}): {resp.get('notice') or ''}"
    reviews = resp.get("reviews") or []
    lines = []
    if resp.get("coverage_note"):
        lines.append(resp["coverage_note"])
    if not reviews:
        lines.append("No high-relevance OpenReview critiques matched.")
        if resp.get("notice"):
            lines.append(f"Note: {resp['notice']}")
        return "\n".join(lines)
    lines.append(
        f"\n{len(reviews)} relevant OpenReview critique example(s) "
        f"(rerank={'yes' if resp.get('rerank_applied') else 'no'}):"
    )
    for i, r in enumerate(reviews, 1):
        cats = ", ".join(r.get("categories") or ()) or "general"
        venue = f"{r.get('venue') or '?'} {r.get('year') or ''}".strip()
        lines.append(
            f"\n{i}. [{r.get('paper_id')}] {r.get('title')} ({venue}) "
            f"score={float(r.get('score') or 0):.3f} [{cats}]"
        )
        lines.append(f"   {str(r.get('excerpt') or '').strip()[:450]}")
    return "\n".join(lines)


def format_radar_watches(resp: dict) -> str:
    watches = resp.get("watches") or []
    if not watches:
        return "No Research Radar watches configured. Use manage_research_radar(action='watch', ...) to add one."
    lines = [f"{len(watches)} Research Radar watch(es):"]
    for w in watches:
        target = w.get("project") or f"topic:{str(w.get('topic_query') or '')[:60]}"
        status = "enabled" if w.get("enabled") else "disabled"
        last_tid = f" last_delta=#{w['last_run_task_id']}" if w.get("last_run_task_id") else ""
        lines.append(
            f"- id={w.get('id')} [{status}] '{w.get('label')}' -> {target} "
            f"(min_score={float(w.get('min_score') or 0):.2f}, max={w.get('max_papers')}){last_tid}"
        )
    return "\n".join(lines)


def format_radar_hits(resp: dict) -> str:
    hits = resp.get("hits") or []
    if not hits:
        return "No Research Radar hits recorded yet."
    lines = [f"{len(hits)} Research Radar hit(s):"]
    for i, h in enumerate(hits, 1):
        scope = f" [{h['project']}]" if h.get("project") else ""
        lines.append(
            f"{i}. [{h.get('paper_id')}] {h.get('title')} "
            f"(score={float(h.get('score') or 0):.3f}, cov={h.get('coverage', 1)}, "
            f"delta=#{h.get('delta_task_id')}){scope}"
        )
    return "\n".join(lines)


def format_radar_run(resp: dict) -> str:
    if resp.get("already_completed"):
        return (
            f"Research Radar delta #{resp.get('delta_task_id')} already completed "
            f"({resp.get('papers_scanned', 0)} papers, {resp.get('hits_found', 0)} hits)."
        )
    header = (
        f"Research Radar delta #{resp.get('delta_task_id')}: scanned {resp.get('papers_scanned', 0)} "
        f"paper(s) across {resp.get('watches_evaluated', 0)} watch(es) "
        f"(skipped={resp.get('watches_skipped', 0)}) -> {resp.get('hits_found', 0)} hit(s)."
    )
    hits = resp.get("hits") or []
    if not hits:
        return header
    return header + "\n" + format_radar_hits({"hits": hits})


def format_cross_private_reuse(resp: dict) -> str:
    state = resp.get("scope_snapshot_state")
    if state and state != "completed":
        return f"Cross-private reuse scan withheld (scope_snapshot_state={state}): {resp.get('notice') or ''}"
    exact = resp.get("exact_copies") or []
    similar = resp.get("similar_implementations") or []
    lines = [
        f"Cross-private reuse ({resp.get('scanned_chunks', 0)} chunks scanned): "
        f"{len(similar)} similar implementation(s), {len(exact)} exact copy pair(s)."
    ]
    if resp.get("excluded_clone_scopes"):
        lines.append("Excluded same-repo clones/worktrees: " + ", ".join(resp["excluded_clone_scopes"]))
    if similar:
        lines.append("\nSimilar implementations across your other repos:")
        for i, item in enumerate(similar, 1):
            lines.append(
                f"{i}. {item['local_path']} <-> {item['other_project']} :: {item['other_path']} "
                f"({item['shared_chunks']} shared chunks, max={item['max_score']:.3f})"
            )
    if exact:
        lines.append("\nExact copies across other repos (score >= 0.995):")
        for i, item in enumerate(exact, 1):
            lines.append(
                f"{i}. {item['local_path']} == {item['other_project']} :: {item['other_path']} "
                f"({item['shared_chunks']} chunks, max={item['max_score']:.3f})"
            )
    if resp.get("notice"):
        lines.append(f"\nNote: {resp['notice']}")
    return "\n".join(lines)


def format_oss_reference(resp: dict) -> str:
    state = resp.get("scope_snapshot_state")
    if state and state != "completed":
        return f"OSS reference search withheld (scope_snapshot_state={state}): {resp.get('notice') or ''}"
    refs = resp.get("reference_implementations") or []
    vendored = resp.get("vendored_or_fork_copies") or []
    lines = [
        f"Public Code OSS reference ({resp.get('query_chunks_used', 0)} chunk(s) queried, "
        f"rerank={'yes' if resp.get('rerank_applied') else 'no'}): "
        f"{len(refs)} reference(s), {len(vendored)} vendored/fork copy(ies)."
    ]
    if refs:
        lines.append("\nReference implementations:")
        for i, item in enumerate(refs, 1):
            rev = str(item.get("revision") or "")[:10]
            rr = f" rerank={item['rerank_score']:.3f}" if "rerank_score" in item else ""
            lines.append(
                f"{i}. {item['source_id']}@{rev}:{item['path']} [{item.get('domain') or ''}] "
                f"({item['matched_chunks']} chunk(s), max={item['max_score']:.3f}{rr})"
            )
            for p in (item.get("pairs") or [])[:2]:
                lines.append(
                    f"   - {p['local_location']} <-> lines {p['oss_lines']} "
                    f"[{p.get('oss_label') or ''}] (sim={p['score']:.3f})"
                )
    if vendored:
        lines.append("\nVendored / fork copies (score >= 0.995):")
        for i, item in enumerate(vendored[:5], 1):
            rev = str(item.get("revision") or "")[:10]
            lines.append(
                f"{i}. {item['source_id']}@{rev}:{item['path']} "
                f"({item['matched_chunks']} chunk(s), max={item['max_score']:.3f})"
            )
    if resp.get("notice"):
        lines.append(f"\nNote: {resp['notice']}")
    return "\n".join(lines)


def format_test_gaps(resp: dict) -> str:
    state = resp.get("scope_snapshot_state")
    if state and state != "completed":
        return f"Test-gap scan withheld (scope_snapshot_state={state}): {resp.get('notice') or ''}"
    gaps = resp.get("gaps") or []
    header = (
        f"Semantic test gaps: {len(gaps)} file(s) flagged "
        f"(scanned {resp.get('prod_files_scanned', 0)} prod file(s) / "
        f"{resp.get('prod_chunks_scanned', 0)} chunk(s) against "
        f"{resp.get('test_files_count', 0)} test file(s) / {resp.get('test_chunks_scanned', 0)} chunk(s))."
    )
    if not gaps:
        return header + (f"\nNote: {resp['notice']}" if resp.get("notice") else "")
    lines = [header]
    for i, g in enumerate(gaps, 1):
        lines.append(
            f"\n{i}. {g['path']} (risk={g['risk_score']}, "
            f"untested={g['untested_symbol_count']}/tested={g['tested_symbol_count']}, "
            f"max_test_sim={g['max_test_similarity']:.2f})"
        )
        syms = ", ".join(f"{s['name']}({s['lines']})" for s in (g.get("untested_symbols") or [])[:5])
        if syms:
            lines.append(f"   untested: {syms}")
        tpl = g.get("recommended_template")
        if tpl:
            tfiles = ", ".join(tpl.get("test_files") or ())
            if tpl.get("reason") == "same_file_existing_tests":
                lines.append(f"   template: add tests to existing {tfiles}")
            else:
                lines.append(
                    f"   template: mirror {tpl.get('sibling_path')}::{tpl.get('sibling_symbol')} "
                    f"(sim={tpl.get('similarity', 0):.2f}) -> {tfiles}"
                )
        elif g.get("nearest_test_file"):
            lines.append(f"   nearest test file: {g['nearest_test_file']}")
    if resp.get("notice"):
        lines.append(f"\nNote: {resp['notice']}")
    return "\n".join(lines)


def format_code_health(resp: dict) -> str:
    state = resp.get("scope_snapshot_state")
    if state and state != "completed":
        return f"Code health scan withheld (scope_snapshot_state={state}): {resp.get('notice') or ''}"
    lines = [
        f"Code health report (7A files={resp.get('files_analyzed_7a', 0)}, "
        f"7B ref_files={resp.get('files_scanned_7b', 0)}):"
    ]
    misplaced = resp.get("misplaced_files") or []
    if misplaced:
        lines.append(f"\nMisplaced file candidates ({len(misplaced)}/{resp.get('misplaced_total', len(misplaced))}):")
        for i, m in enumerate(misplaced, 1):
            lines.append(
                f"{i}. {m['path']} ({m['current_dir']} -> {m['suggested_dir']}; "
                f"{m['foreign_count']}/{m['top_k']} neighbors, "
                f"home_sim={m['home_sim']:.2f} vs foreign_sim={m['foreign_sim']:.2f})"
            )
    unref = resp.get("orphan_unreferenced") or []
    test_only = resp.get("test_only_orphan") or []
    if resp.get("dead_code_skipped_reason"):
        lines.append(f"\nDead-code scan skipped: {resp['dead_code_skipped_reason']}")
    elif unref or test_only:
        if unref:
            lines.append(
                f"\nOrphan unreferenced candidates ({len(unref)}/{resp.get('orphan_unreferenced_total', len(unref))}):"
            )
            for i, item in enumerate(unref, 1):
                lines.append(f"{i}. {item['path']}:{item['lines']} {item['kind']} `{item['name']}`")
        if test_only:
            lines.append(
                f"\nTest-only orphan candidates ({len(test_only)}/{resp.get('test_only_orphan_total', len(test_only))}):"
            )
            for i, item in enumerate(test_only, 1):
                tfs = ", ".join(item.get("test_files") or ())
                lines.append(f"{i}. {item['path']}:{item['lines']} {item['kind']} `{item['name']}` (only in {tfs})")
        if resp.get("dead_code_caveat"):
            lines.append(f"Caveat: {resp['dead_code_caveat']}")
    ds = resp.get("doc_staleness") or []
    if ds:
        lines.append(f"\nPotentially stale docs ({len(ds)}):")
        for i, d in enumerate(ds[:10], 1):
            refs = ", ".join(d.get("missing_refs") or ())
            lines.append(f"{i}. {d['doc_title']} [{d.get('confidence')}]: missing {refs}")
    alerts = [a for a in (resp.get("alerts") or []) if not a.get("invalidated")]
    if alerts:
        lines.append(f"\nPersisted background alerts ({len(alerts)}):")
        for a in alerts:
            tag = "PENDING" if a.get("pending") else "delivered"
            txt = " ".join(str(a.get("text") or "").split())[:200]
            lines.append(f"- [{a['kind']}] ({tag}): {txt}")
    if len(lines) == 1:
        lines.append("No misplaced files, dead-code candidates, stale docs, or active alerts found.")
    if resp.get("notice"):
        lines.append(f"\nNote: {resp['notice']}")
    return "\n".join(lines)
