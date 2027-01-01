"""FastMCP server with the 33 pure server-side tools mounted at `/mcp`.

Every tool:
  - reads the caller's `(client, server)` tuple from FastMCP's official `ctx: Context`
    (never `os.getcwd()`, never ambient `ContextVar` guesswork, never local disk);
  - dispatches in-process over `httpx.ASGITransport` with explicit `anyio.fail_after`
    timeout budgets and structured timing/5xx logs via `app.mcp.dispatch.run_remote_tool`;
  - enforces explicit absolute scope paths via `resolve_remote_scope` (no `"."` default,
    no `~` expansion);
  - publishes text-only output (`structured_output=False`) and compacted JSON schemas.
"""
from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import quote

import httpx
from mcp.server.fastmcp import Context, FastMCP

from app.mcp.descriptions import REMOTE_DESCRIPTIONS, REMOTE_INSTRUCTIONS
from app.mcp.dispatch import (
    TIMEOUT_DUPLICATES_S,
    TIMEOUT_HEAVY_DOC_S,
    TIMEOUT_INTERACTIVE_S,
    TIMEOUT_SEARCH_CODE_S,
    resolve_remote_scope,
    run_remote_tool,
)
from mcp_server.backend import (
    _INLINE_DOCUMENT_MARKDOWN_MAX_BYTES,
    _document_id,
    _format_inventory_summary,
    _is_document_id,
    format_journal_recent,
    format_journal_record,
    format_journal_search,
    format_match_results,
    format_public_code_job,
    format_public_code_search,
    format_public_code_sources,
    format_search_results,
    format_stats,
)
from mcp_server.formatting import (
    JournalChunkCount,
    ServerPlaybook,
    _CODE_SOURCES,
    _explain_unknown_public_selection,
    _fmt_duplicate_pairs,
    _format_bullets,
    _format_code_hits,
    _format_federated_code_search,
    _normalize_path_glob,
    _run_query_batch,
    _validate_journal_chunk_count,
    _with_scope_notice,
    compact_published_tool_schemas,
    format_code_health,
    format_code_to_papers,
    format_cross_private_reuse,
    format_oss_reference,
    format_radar_hits,
    format_radar_run,
    format_radar_watches,
    format_remote_scope_miss,
    format_review_pitfalls,
    format_test_gaps,
)

REMOTE_MULTI_QUERY_TOOL_NAMES = frozenset({
    "search_papers",
    "search_arxiv",
    "search_within_paper",
    "journal_search",
    "search_code",
})

REMOTE_TOOL_NAMES = frozenset(REMOTE_DESCRIPTIONS.keys())
REMOTE_MAX_QUERY_BATCH = 10


async def _run_remote_query_batch(
    query: str | list[str], *, tool_name: str, invoke,
) -> str:
    """Cap remote batch fan-out so one HTTP request cannot monopolize backend threads."""
    if isinstance(query, list) and len(query) > REMOTE_MAX_QUERY_BATCH:
        raise ValueError(
            f"{tool_name}.query accepts at most {REMOTE_MAX_QUERY_BATCH} queries per call "
            f"on the remote MCP endpoint; got {len(query)}."
        )
    return await _run_query_batch(query, tool_name=tool_name, invoke=invoke)


def build_remote_mcp(app: Any) -> FastMCP:
    """Build the FastMCP instance exposing the 33 remote server-side tools."""
    mcp = FastMCP(
        "retrieval",
        instructions=REMOTE_INSTRUCTIONS,
        stateless_http=True,
        json_response=True,
    )

    # ------------------------------------------------------------------ #
    # Group 1: Papers / arXiv / Reviews (9 tools)
    # ------------------------------------------------------------------ #

    @mcp.tool(name="search_papers", description=REMOTE_DESCRIPTIONS["search_papers"])
    async def search_papers(
        ctx: Context,
        query: str | list[str],
        top_k: int = 10,
        venue: str | None = None,
        year: int | None = None,
        title_only: bool = False,
        source_type: str | None = None,
    ) -> str:
        async def _one(q: str) -> str:
            async def _call(client):
                resp = await client.search_papers(
                    query=q,
                    top_k=top_k,
                    venue=venue,
                    year=year,
                    title_only=title_only,
                    source_type=source_type,
                )
                return format_search_results(resp)

            return await run_remote_tool(
                app, ctx, tool_name="search_papers",
                timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
            )

        return await _run_remote_query_batch(query, tool_name="search_papers", invoke=_one)

    @mcp.tool(name="search_arxiv", description=REMOTE_DESCRIPTIONS["search_arxiv"])
    async def search_arxiv(
        ctx: Context,
        query: str | list[str],
        top_k: int = 10,
        year: int | None = None,
        include_withdrawn: bool = False,
    ) -> str:
        async def _one(q: str) -> str:
            async def _call(client):
                resp = await client.search_papers(
                    query=q,
                    top_k=top_k,
                    year=year,
                    venue_tier="preprint",
                    include_withdrawn=include_withdrawn,
                )
                return format_search_results(resp)

            return await run_remote_tool(
                app, ctx, tool_name="search_arxiv",
                timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
            )

        return await _run_remote_query_batch(query, tool_name="search_arxiv", invoke=_one)

    @mcp.tool(name="search_within_paper", description=REMOTE_DESCRIPTIONS["search_within_paper"])
    async def search_within_paper(
        ctx: Context,
        paper_id: str,
        query: str | list[str],
        top_k: int = 20,
    ) -> str:
        async def _one(q: str) -> str:
            async def _call(client):
                resp = await client.search_within_paper(paper_id, q, top_k=top_k)
                return format_search_results(resp)

            return await run_remote_tool(
                app, ctx, tool_name="search_within_paper",
                timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
            )

        return await _run_remote_query_batch(query, tool_name="search_within_paper", invoke=_one)

    @mcp.tool(name="get_paper_markdown", description=REMOTE_DESCRIPTIONS["get_paper_markdown"])
    async def get_paper_markdown(ctx: Context, paper_id: str) -> str:
        async def _call(client):
            if _is_document_id(paper_id):
                doc_id = _document_id(paper_id)
                size = await client.document_markdown_size(doc_id)
                if size is not None and size > _INLINE_DOCUMENT_MARKDOWN_MAX_BYTES:
                    return (
                        f"Document '{paper_id}' has {size:,} bytes of Markdown, over the "
                        f"{_INLINE_DOCUMENT_MARKDOWN_MAX_BYTES:,}-byte inline limit. "
                        f"Use search_within_paper(paper_id=\"{paper_id}\", query=...) to "
                        "pull only the passages you need, or fetch "
                        f"GET /api/documents/{quote(doc_id, safe='')}/markdown via HTTP."
                    )
            payload = await client.get_paper_markdown(paper_id)
            return str(payload.get("content") or "")

        return await run_remote_tool(
            app, ctx, tool_name="get_paper_markdown",
            timeout_s=TIMEOUT_HEAVY_DOC_S, fn=_call,
        )

    @mcp.tool(name="match_document", description=REMOTE_DESCRIPTIONS["match_document"])
    async def match_document(ctx: Context, text: str, top_k: int = 10) -> str:
        async def _call(client):
            resp = await client.match_document(text, top_k=top_k)
            return format_match_results(resp)

        return await run_remote_tool(
            app, ctx, tool_name="match_document",
            timeout_s=TIMEOUT_HEAVY_DOC_S, fn=_call,
        )

    @mcp.tool(name="match_paper", description=REMOTE_DESCRIPTIONS["match_paper"])
    async def match_paper(ctx: Context, paper_id: str, top_k: int = 10) -> str:
        async def _call(client):
            receipt = await client.match_paper(paper_id, top_k=top_k)
            job_id = receipt.get("task_id")
            return (
                f"Exact match job {job_id} [{receipt.get('status', 'pending')}] queued for "
                f"paper {paper_id!r}. Poll match_paper_status(task_id={job_id})."
            )

        return await run_remote_tool(
            app, ctx, tool_name="match_paper",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(name="match_paper_status", description=REMOTE_DESCRIPTIONS["match_paper_status"])
    async def match_paper_status(ctx: Context, task_id: int, cancel: bool = False) -> str:
        async def _call(client):
            task = await client.match_paper_status(task_id, cancel=cancel)
            status = str(task.get("status") or "unknown")
            result = task.get("result")
            if status == "completed" and isinstance(result, dict):
                return format_match_results(result)
            line = (
                f"Exact match job {task_id} [{status}] "
                f"progress={int(task.get('progress') or 0)}/{int(task.get('total') or 0)}"
            )
            error = task.get("error")
            if error:
                line += f" error={error}"
            return line

        return await run_remote_tool(
            app, ctx, tool_name="match_paper_status",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(name="list_conferences", description=REMOTE_DESCRIPTIONS["list_conferences"])
    async def list_conferences(ctx: Context) -> str:
        async def _call(client):
            resp = await client.list_conferences()
            confs = resp.get("conferences") or []
            lines = [f"{len(confs)} venues:"]
            for c in confs:
                years = c.get("years") or []
                yr = f"{min(years)}-{max(years)}" if years else "?"
                lines.append(
                    f"- {c.get('title', c.get('sub', '?'))} "
                    f"[{c.get('venue_tier', '?')}] {yr}"
                )
            return "\n".join(lines)

        return await run_remote_tool(
            app, ctx, tool_name="list_conferences",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(name="corpus_stats", description=REMOTE_DESCRIPTIONS["corpus_stats"])
    async def corpus_stats(ctx: Context) -> str:
        async def _call(client):
            resp = await client.corpus_stats()
            return format_stats(resp)

        return await run_remote_tool(
            app, ctx, tool_name="corpus_stats",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    # ------------------------------------------------------------------ #
    # Group 2: Journal (3 tools)
    # ------------------------------------------------------------------ #

    @mcp.tool(name="journal_record", description=REMOTE_DESCRIPTIONS["journal_record"])
    async def journal_record(
        ctx: Context,
        body: str,
        scope_dir: str,
        title: str | None = None,
        source_kind: str = "memory",
        tags: list[str] | None = None,
    ) -> str:
        project = resolve_remote_scope(scope_dir, arg_name="scope_dir")

        async def _call(client):
            resp = await client.record_journal(
                project_slug=project,
                client="mcp",
                source_kind=source_kind,
                title=title,
                body=body,
                tags=tags or [],
            )
            return format_journal_record(resp)

        return await run_remote_tool(
            app, ctx, tool_name="journal_record",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(name="journal_search", description=REMOTE_DESCRIPTIONS["journal_search"])
    async def journal_search(
        ctx: Context,
        query: str | list[str],
        scope_dir: str,
        top_k: int = 5,
        mode: str = "keyword",
        dedup_by_entry: bool = True,
        chunk_limit: JournalChunkCount = 3,
        path_glob: str | None = None,
    ) -> str:
        validated_chunk_limit = _validate_journal_chunk_count(chunk_limit)
        project = resolve_remote_scope(scope_dir, arg_name="scope_dir")
        normalized_path_glob = _normalize_path_glob(path_glob) if path_glob else None

        async def _one(q: str) -> str:
            async def _call(client):
                resp = await client.search_journal(
                    project_slug=project,
                    query=q,
                    top_k=top_k,
                    mode=mode,
                    dedup_by_entry=dedup_by_entry,
                    include_chunks=True,
                    chunk_limit=validated_chunk_limit,
                    path_glob=normalized_path_glob,
                )
                notice = resp.get("scope_notice")
                if not (resp.get("hits") or []):
                    guidance = format_remote_scope_miss(
                        result_kind="journal entries",
                        query=q,
                        scope=project,
                        scope_argument="scope_dir",
                        search_tool="journal_search",
                        path_glob=normalized_path_glob,
                        scope_input=scope_dir,
                    )
                    rendered = f"{resp['notice']}\n\n{guidance}" if resp.get("notice") else guidance
                    return _with_scope_notice(rendered, notice)
                return _with_scope_notice(
                    format_journal_search(resp, max_chunks=validated_chunk_limit), notice,
                )

            return await run_remote_tool(
                app, ctx, tool_name="journal_search",
                timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
            )

        return await _run_remote_query_batch(query, tool_name="journal_search", invoke=_one)

    @mcp.tool(name="journal_recent", description=REMOTE_DESCRIPTIONS["journal_recent"])
    async def journal_recent(
        ctx: Context,
        scope_dir: str,
        limit: int = 10,
    ) -> str:
        project = resolve_remote_scope(scope_dir, arg_name="scope_dir")

        async def _call(client):
            resp = await client.recent_journal_entries(project_slug=project, limit=limit)
            return format_journal_recent(resp)

        return await run_remote_tool(
            app, ctx, tool_name="journal_recent",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    # ------------------------------------------------------------------ #
    # Group 3: ACE Playbook (5 tools)
    # ------------------------------------------------------------------ #

    @mcp.tool(name="ace_context_aware", description=REMOTE_DESCRIPTIONS["ace_context_aware"])
    async def ace_context_aware(
        ctx: Context,
        query: str,
        scope_dir: str,
        domain: str | None = None,
        top_k: int = 5,
    ) -> str:
        project = resolve_remote_scope(scope_dir, arg_name="scope_dir")

        async def _call(client):
            bullets = await ServerPlaybook(client, project=project).search(
                query, top_k=top_k, domain=domain,
            )
            return _format_bullets(bullets, f"Playbook context for: {query!r}")

        return await run_remote_tool(
            app, ctx, tool_name="ace_context_aware",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(name="ace_enhance_prompt", description=REMOTE_DESCRIPTIONS["ace_enhance_prompt"])
    async def ace_enhance_prompt(
        ctx: Context,
        prompt: str,
        scope_dir: str,
        focus_area: str | None = None,
    ) -> str:
        project = resolve_remote_scope(scope_dir, arg_name="scope_dir")

        async def _call(client):
            bullets = await ServerPlaybook(client, project=project).search(
                focus_area or prompt, top_k=5,
            )
            if not bullets:
                return prompt
            guide = "\n".join(f"- {b.content}" for b in bullets)
            return f"{prompt}\n\n# Playbook guidelines (learned for this project)\n{guide}"

        return await run_remote_tool(
            app, ctx, tool_name="ace_enhance_prompt",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(name="ace_smart_generate", description=REMOTE_DESCRIPTIONS["ace_smart_generate"])
    async def ace_smart_generate(
        ctx: Context,
        prompt: str,
        scope_dir: str,
        context: str | None = None,
        auto_enhance: bool = True,
    ) -> str:
        project = resolve_remote_scope(scope_dir, arg_name="scope_dir")

        async def _call(client):
            bullets = (
                await ServerPlaybook(client, project=project).search(context or prompt, top_k=6)
                if auto_enhance else []
            )
            guidance = _format_bullets(bullets, "Apply these learned playbook bullets:")
            enhanced = prompt
            if bullets:
                guide = "\n".join(f"- {b.content}" for b in bullets)
                enhanced = f"{prompt}\n\n# Playbook guidelines\n{guide}"
            return f"{guidance}\n\n--- enhanced prompt for your model ---\n{enhanced}"

        return await run_remote_tool(
            app, ctx, tool_name="ace_smart_generate",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(name="ace_smart_reflect", description=REMOTE_DESCRIPTIONS["ace_smart_reflect"])
    async def ace_smart_reflect(
        ctx: Context,
        code: str,
        scope_dir: str,
        auto_suggest: bool = True,
        section: str = "insights",
        domain: str | None = None,
        anti_pattern: str | None = None,
        applies_to: str | None = None,
    ) -> str:
        del auto_suggest  # Accepted for drop-in signature compatibility; ignored.
        project = resolve_remote_scope(scope_dir, arg_name="scope_dir")
        lesson = (code or "").strip()
        if not lesson:
            return "Nothing to reflect: empty input."

        async def _call(client):
            b = await ServerPlaybook(client, project=project).add_bullet(
                lesson,
                section=section,
                domain=domain,
                anti_pattern=anti_pattern,
                applies_to=applies_to,
            )
            verb = "reinforced existing" if b.deduped else "added new"
            return (
                f"Playbook {verb} bullet [{b.section}] id={b.id} "
                f"(+{b.helpful}/-{b.harmful}): {b.content}"
            )

        return await run_remote_tool(
            app, ctx, tool_name="ace_smart_reflect",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(name="ace_playbook", description=REMOTE_DESCRIPTIONS["ace_playbook"])
    async def ace_playbook(
        ctx: Context,
        scope_dir: str,
        domain: str | None = None,
        limit: int = 50,
    ) -> str:
        scope = resolve_remote_scope(scope_dir, arg_name="scope_dir", allow_wildcard=True)
        project = None if scope == "*" else scope

        async def _call(client):
            pb = ServerPlaybook(client, project=project)
            bullets = await pb.list_bullets(domain=domain, limit=limit)
            count = await pb.count(domain=domain) if len(bullets) >= limit else len(bullets)
            return _format_bullets(bullets, f"Playbook ({count} bullets):")

        return await run_remote_tool(
            app, ctx, tool_name="ace_playbook",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    # ------------------------------------------------------------------ #
    # Group 4: Code KB (3 tools)
    # ------------------------------------------------------------------ #

    @mcp.tool(name="search_code", description=REMOTE_DESCRIPTIONS["search_code"])
    async def search_code(
        ctx: Context,
        query: str | list[str],
        top_k: int = 8,
        repo_root: str | list[str] | None = None,
        mode: str = "hybrid",
        rerank: bool = False,
        language: str | None = None,
        path_glob: str | None = None,
        max_per_file: int | None = None,
        sources: str = "private",
        source_ids: list[str] | None = None,
        domains: list[str] | None = None,
        show_line_numbers: bool = True,
    ) -> str:
        if sources not in _CODE_SOURCES:
            raise ValueError(
                f"search_code.sources must be one of {', '.join(_CODE_SOURCES)}; got {sources!r}"
            )
        if sources == "private" and (source_ids or domains):
            raise ValueError(
                "search_code.source_ids/domains filter the public corpus; "
                "pass sources='public' or sources='all'"
            )
        if sources == "public" and (path_glob or max_per_file):
            raise ValueError(
                "search_code.path_glob/max_per_file filter your private code; "
                "they cannot be used with sources='public'"
            )
        if sources == "public" and repo_root is not None:
            raise ValueError(
                "search_code.repo_root filters your private code; "
                "omit repo_root when sources='public' or pass sources='all'"
            )

        normalized_path_glob = _normalize_path_glob(path_glob) if path_glob else None
        single_private_project: str | None = None
        federated_projects: list[str] | None = None

        if sources in ("private", "all"):
            if isinstance(repo_root, list):
                if not repo_root:
                    raise ValueError(
                        "search_code.repo_root must not be an empty list; pass explicit "
                        "absolute path(s) or '*'"
                    )
                federated_projects = [
                    resolve_remote_scope(item, arg_name="repo_root", allow_wildcard=False)
                    for item in repo_root
                ]
            else:
                resolved = resolve_remote_scope(
                    repo_root, arg_name="repo_root", allow_wildcard=True,
                )
                if sources == "private" and resolved != "*":
                    single_private_project = resolved
                else:
                    federated_projects = [] if resolved == "*" else [resolved]

        async def _one(q: str) -> str:
            async def _call(client):
                if sources == "public":
                    try:
                        resp = await client.search_public_code(
                            query=q,
                            source_ids=source_ids or [],
                            domains=domains or [],
                            top_k=top_k,
                            mode=mode,
                            language=language,
                            rerank=rerank,
                        )
                    except httpx.HTTPStatusError as exc:
                        await _explain_unknown_public_selection(client, exc)
                        raise
                    return format_public_code_search(
                        resp, show_line_numbers=show_line_numbers,
                    )

                if single_private_project is not None:
                    resp = await client.code_search(
                        query=q,
                        project=single_private_project,
                        top_k=top_k,
                        mode=mode,
                        rerank=rerank,
                        language=language,
                        path_glob=normalized_path_glob,
                        max_per_file=max_per_file,
                    )
                    hits = resp.get("hits") or []
                    header = f"Code matches for: {q!r}"
                    if hits:
                        rendered = _format_code_hits(
                            hits, header,
                            show_line_numbers=show_line_numbers, remote=True,
                        )
                        if resp.get("notice"):
                            rendered += f"\n\nSearch diagnostic: {resp['notice']}"
                        requested_mode = resp.get("requested_mode")
                        effective_mode = resp.get("effective_mode")
                        if requested_mode and effective_mode and requested_mode != effective_mode:
                            rendered += (
                                f"\nEffective mode: {effective_mode!r} "
                                f"(requested {requested_mode!r})."
                            )
                        aliases = resp.get("scope_aliases") or []
                        if aliases:
                            rendered += (
                                "\nIncluded legacy Windows scope spelling(s): "
                                + ", ".join(repr(a) for a in aliases)
                            )
                    else:
                        rendered = f"{header}\n\n" + format_remote_scope_miss(
                            result_kind="code",
                            query=q,
                            scope=single_private_project,
                            scope_argument="repo_root",
                            search_tool="search_code",
                            path_glob=normalized_path_glob,
                            requested_mode=resp.get("requested_mode", mode),
                            effective_mode=resp.get("effective_mode"),
                            notice=resp.get("notice"),
                            scope_snapshot_state=resp.get("scope_snapshot_state"),
                            recovery_required=bool(resp.get("recovery_required")),
                            active_index_job_id=resp.get("active_index_job_id"),
                            path_glob_matched_files=resp.get("path_glob_matched_files"),
                            indexed_file_count=resp.get("indexed_file_count"),
                            scope_input=repo_root if isinstance(repo_root, str) else None,
                        )
                    return _with_scope_notice(rendered, resp.get("scope_notice"))

                try:
                    resp = await client.federated_code_search(
                        query=q,
                        projects=federated_projects or [],
                        include_public=(sources == "all"),
                        source_ids=source_ids,
                        domains=domains,
                        top_k=top_k,
                        mode=mode,
                        language=language,
                        path_glob=normalized_path_glob,
                        max_per_file=max_per_file,
                        rerank=rerank,
                    )
                except httpx.HTTPStatusError as exc:
                    await _explain_unknown_public_selection(
                        client, exc, tool_name="find_oss_reference",
                    )
                    raise
                return _format_federated_code_search(
                    resp, show_line_numbers=show_line_numbers,
                )

            return await run_remote_tool(
                app, ctx, tool_name="search_code",
                timeout_s=TIMEOUT_SEARCH_CODE_S, fn=_call,
            )

        return await _run_remote_query_batch(query, tool_name="search_code", invoke=_one)

    @mcp.tool(name="find_duplicate_code", description=REMOTE_DESCRIPTIONS["find_duplicate_code"])
    async def find_duplicate_code(
        ctx: Context,
        repo_root: str,
        threshold: float = 0.92,
        min_shared_chunks: int = 2,
        max_pairs: int = 50,
        max_examples: int = 3,
        exclude_globs: list[str] | None = None,
    ) -> str:
        proj = resolve_remote_scope(repo_root, arg_name="repo_root")

        async def _call(client):
            resp = await client.code_duplicates(
                project=proj,
                threshold=threshold,
                min_shared_chunks=min_shared_chunks,
                max_pairs=max_pairs,
                max_examples=max_examples,
                exclude_globs=exclude_globs,
            )
            return _fmt_duplicate_pairs(
                resp, scope=proj, min_shared_chunks=min_shared_chunks, threshold=threshold,
            )

        return await run_remote_tool(
            app, ctx, tool_name="find_duplicate_code",
            timeout_s=TIMEOUT_DUPLICATES_S, fn=_call,
        )

    @mcp.tool(name="index_inventory", description=REMOTE_DESCRIPTIONS["index_inventory"])
    async def index_inventory(
        ctx: Context,
        host: str | None = None,
        project: str | None = None,
        limit: int = 40,
    ) -> str:
        async def _call(client):
            resp = await client.index_inventory(host=host, project_contains=project or None)
            return _format_inventory_summary(resp, project=project, limit=limit)

        return await run_remote_tool(
            app, ctx, tool_name="index_inventory",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    # ------------------------------------------------------------------ #
    # Group 5: Public Code Admin (6 tools)
    # ------------------------------------------------------------------ #

    @mcp.tool(
        name="list_public_code_sources",
        description=REMOTE_DESCRIPTIONS["list_public_code_sources"],
    )
    async def list_public_code_sources(ctx: Context) -> str:
        async def _call(client):
            return format_public_code_sources(await client.public_code_sources())

        return await run_remote_tool(
            app, ctx, tool_name="list_public_code_sources",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(
        name="add_public_code_source",
        description=REMOTE_DESCRIPTIONS["add_public_code_source"],
    )
    async def add_public_code_source(
        ctx: Context,
        source_id: str,
        domain: str,
        upstream_url: str,
        relative_path: str,
        default_ref: str = "HEAD",
        proxy_profile: str | None = None,
        credential_profile: str | None = None,
        language_overrides: dict[str, str] | None = None,
        update_policy: str = "manual",
        update_interval_minutes: int | None = None,
        index_now: bool = True,
    ) -> str:
        async def _call(client):
            response = await client.add_public_code_source(
                source_id=source_id,
                domain=domain,
                upstream_url=upstream_url,
                relative_path=relative_path,
                default_ref=default_ref,
                proxy_profile=proxy_profile,
                credential_profile=credential_profile,
                language_overrides=language_overrides,
                update_policy=update_policy,
                update_interval_minutes=update_interval_minutes,
                index_now=index_now,
            )
            lines = [format_public_code_sources([response.get("source") or {}])]
            if response.get("index_job"):
                lines.append(format_public_code_job(response["index_job"]))
            return "\n".join(lines)

        return await run_remote_tool(
            app, ctx, tool_name="add_public_code_source",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(
        name="check_public_code_updates",
        description=REMOTE_DESCRIPTIONS["check_public_code_updates"],
    )
    async def check_public_code_updates(
        ctx: Context,
        source_ids: list[str] | None = None,
        domains: list[str] | None = None,
    ) -> str:
        async def _call(client):
            job = await client.check_public_code_updates(
                source_ids=source_ids or [], domains=domains or [],
            )
            return format_public_code_job(job)

        return await run_remote_tool(
            app, ctx, tool_name="check_public_code_updates",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(
        name="index_public_code_sources",
        description=REMOTE_DESCRIPTIONS["index_public_code_sources"],
    )
    async def index_public_code_sources(
        ctx: Context,
        source_ids: list[str] | None = None,
        domains: list[str] | None = None,
    ) -> str:
        async def _call(client):
            job = await client.index_public_code_sources(
                source_ids=source_ids or [], domains=domains or [],
            )
            return format_public_code_job(job)

        return await run_remote_tool(
            app, ctx, tool_name="index_public_code_sources",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(
        name="set_public_code_update_policy",
        description=REMOTE_DESCRIPTIONS["set_public_code_update_policy"],
    )
    async def set_public_code_update_policy(
        ctx: Context,
        source_id: str,
        update_policy: str = "manual",
        update_interval_minutes: int | None = None,
    ) -> str:
        async def _call(client):
            source = await client.set_public_code_update_policy(
                source_id=source_id,
                update_policy=update_policy,
                update_interval_minutes=update_interval_minutes,
            )
            return format_public_code_sources([source])

        return await run_remote_tool(
            app, ctx, tool_name="set_public_code_update_policy",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(
        name="public_code_job_status",
        description=REMOTE_DESCRIPTIONS["public_code_job_status"],
    )
    async def public_code_job_status(
        ctx: Context,
        job_id: str | None = None,
        limit: int = 20,
    ) -> str:
        async def _call(client):
            if job_id:
                return format_public_code_job(await client.public_code_job(job_id))
            jobs = await client.public_code_jobs(limit=limit)
            if not jobs:
                return "No public-code jobs found."
            return "\n".join(format_public_code_job(job) for job in jobs)

        return await run_remote_tool(
            app, ctx, tool_name="public_code_job_status",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    # ------------------------------------------------------------------ #
    # Group 6: Code & Research Intelligence (7 tools)
    # ------------------------------------------------------------------ #

    @mcp.tool(name="match_code_to_papers", description=REMOTE_DESCRIPTIONS["match_code_to_papers"])
    async def match_code_to_papers(
        ctx: Context,
        repo_root: str | None = None,
        path_glob: str | None = None,
        code: str | None = None,
        language: str | None = None,
        include_papers: bool = True,
        include_arxiv: bool = True,
        venue: str | None = None,
        year: int | None = None,
        top_k: int = 10,
    ) -> str:
        if bool(repo_root) == bool(code):
            raise ValueError("match_code_to_papers: pass exactly one of repo_root or code.")
        project = resolve_remote_scope(repo_root, arg_name="repo_root") if repo_root else None
        norm_glob = _normalize_path_glob(path_glob) if path_glob else None

        async def _call(client):
            resp = await client.code_match_papers(
                project=project,
                path_glob=norm_glob,
                code=code,
                language=language,
                include_papers=include_papers,
                include_arxiv=include_arxiv,
                venue=venue,
                year=year,
                top_k=top_k,
            )
            return format_code_to_papers(resp)

        return await run_remote_tool(
            app, ctx, tool_name="match_code_to_papers",
            timeout_s=TIMEOUT_DUPLICATES_S, fn=_call,
        )

    @mcp.tool(name="check_review_pitfalls", description=REMOTE_DESCRIPTIONS["check_review_pitfalls"])
    async def check_review_pitfalls(
        ctx: Context,
        query: str | None = None,
        repo_root: str | None = None,
        path_glob: str | None = None,
        venue: str | None = None,
        year: int | None = None,
        top_k: int = 10,
        rerank: bool = True,
    ) -> str:
        if not (query and query.strip()) and not repo_root:
            raise ValueError("check_review_pitfalls: provide query, repo_root, or both.")
        project = resolve_remote_scope(repo_root, arg_name="repo_root") if repo_root else None
        norm_glob = _normalize_path_glob(path_glob) if path_glob else None

        async def _call(client):
            resp = await client.code_review_pitfalls(
                query=query,
                project=project,
                path_glob=norm_glob,
                venue=venue,
                year=year,
                top_k=top_k,
                rerank=rerank,
            )
            return format_review_pitfalls(resp)

        return await run_remote_tool(
            app, ctx, tool_name="check_review_pitfalls",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(name="research_radar", description=REMOTE_DESCRIPTIONS["research_radar"])
    async def research_radar(
        ctx: Context,
        action: str = "latest",
        repo_root: str | None = None,
        watch_id: int | None = None,
        delta_task_id: int | None = None,
        force: bool = False,
        limit: int = 20,
    ) -> str:
        act = (action or "latest").strip().lower()
        if act not in ("latest", "watches", "run"):
            raise ValueError("research_radar.action must be 'latest', 'watches', or 'run'.")
        project = resolve_remote_scope(repo_root, arg_name="repo_root") if repo_root else None

        async def _call(client):
            if act == "watches":
                return format_radar_watches(await client.radar_watches())
            if act == "run":
                return format_radar_run(
                    await client.radar_run(delta_task_id=delta_task_id, all_owners=False, force=force)
                )
            return format_radar_hits(
                await client.radar_hits(
                    watch_id=watch_id, project=project, delta_task_id=delta_task_id, limit=limit,
                )
            )

        return await run_remote_tool(
            app, ctx, tool_name="research_radar",
            timeout_s=(TIMEOUT_DUPLICATES_S if act == "run" else TIMEOUT_INTERACTIVE_S),
            fn=_call,
        )

    @mcp.tool(name="manage_research_radar", description=REMOTE_DESCRIPTIONS["manage_research_radar"])
    async def manage_research_radar(
        ctx: Context,
        action: str = "watch",
        repo_root: str | None = None,
        topic_query: str | None = None,
        label: str | None = None,
        watch_id: int | None = None,
        min_score: float | None = None,
        max_papers: int = 5,
    ) -> str:
        act = (action or "watch").strip().lower()
        if act not in ("watch", "unwatch"):
            raise ValueError("manage_research_radar.action must be 'watch' or 'unwatch'.")
        if act == "unwatch":
            if watch_id is None:
                raise ValueError("manage_research_radar: watch_id is required when action='unwatch'.")
            project = None
        else:
            if not repo_root and not (topic_query and topic_query.strip()):
                raise ValueError("manage_research_radar: provide repo_root or topic_query when action='watch'.")
            project = resolve_remote_scope(repo_root, arg_name="repo_root") if repo_root else None

        async def _call(client):
            if act == "unwatch":
                resp = await client.radar_delete_watch(int(watch_id))  # type: ignore[arg-type]
                return f"Removed Research Radar watch id={resp.get('watch_id')}."
            resp = await client.radar_upsert_watch(
                project=project,
                topic_query=topic_query,
                label=label,
                min_score=min_score,
                max_papers=max_papers,
            )
            return format_radar_watches({"watches": [resp.get("watch") or {}]})

        return await run_remote_tool(
            app, ctx, tool_name="manage_research_radar",
            timeout_s=TIMEOUT_INTERACTIVE_S, fn=_call,
        )

    @mcp.tool(name="find_oss_reference", description=REMOTE_DESCRIPTIONS["find_oss_reference"])
    async def find_oss_reference(
        ctx: Context,
        repo_root: str | None = None,
        path_glob: str | None = None,
        code: str | None = None,
        sources: str = "public",
        source_ids: list[str] | None = None,
        domains: list[str] | None = None,
        language: str | None = None,
        threshold: float | None = None,
        top_k: int = 10,
        rerank: bool = False,
    ) -> str:
        src = (sources or "public").strip().lower()
        if src not in _CODE_SOURCES:
            raise ValueError(f"find_oss_reference.sources must be one of {_CODE_SOURCES}, got {sources!r}")
        if src == "private" and (source_ids or domains):
            raise ValueError("find_oss_reference: source_ids and domains apply only when sources is 'public' or 'all'.")
        if src in ("private", "all") and code is not None:
            raise ValueError("find_oss_reference: raw `code` is supported only with sources='public'; pass repo_root for private/all.")
        if bool(repo_root) == bool(code):
            raise ValueError("find_oss_reference: pass exactly one of repo_root or code.")
        project = resolve_remote_scope(repo_root, arg_name="repo_root") if repo_root else None
        norm_glob = _normalize_path_glob(path_glob) if path_glob else None

        async def _call(client):
            async def _run_public() -> str:
                try:
                    oss_resp = await client.code_oss_reference(
                        project=project,
                        path_glob=norm_glob,
                        code=code,
                        source_ids=source_ids,
                        domains=domains,
                        language=language,
                        threshold=(0.78 if threshold is None else threshold),
                        top_k=top_k,
                        rerank=rerank,
                    )
                except httpx.HTTPStatusError as exc:
                    await _explain_unknown_public_selection(
                        client, exc, tool_name="find_oss_reference",
                    )
                    raise
                return format_oss_reference(oss_resp)

            async def _run_private() -> str:
                assert project is not None
                priv_resp = await client.code_cross_project_reuse(
                    project=project,
                    path_glob=norm_glob,
                    threshold=(0.90 if threshold is None else threshold),
                    max_pairs=top_k,
                )
                return format_cross_private_reuse(priv_resp)

            if src == "public":
                return await _run_public()
            if src == "private":
                return await _run_private()

            pub_task = asyncio.create_task(_run_public())
            priv_task = asyncio.create_task(_run_private())
            try:
                pub_text = await pub_task
                priv_text = await priv_task
            except BaseException:
                for task in (pub_task, priv_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(pub_task, priv_task, return_exceptions=True)
                raise
            return f"{pub_text}\n\n{priv_text}"

        return await run_remote_tool(
            app, ctx, tool_name="find_oss_reference",
            timeout_s=TIMEOUT_DUPLICATES_S, fn=_call,
        )

    @mcp.tool(name="find_untested_code", description=REMOTE_DESCRIPTIONS["find_untested_code"])
    async def find_untested_code(
        ctx: Context,
        repo_root: str,
        path_glob: str | None = None,
        min_lines: int = 10,
        semantic_threshold: float = 0.68,
        max_results: int = 20,
        exclude_globs: list[str] | None = None,
        test_globs: list[str] | None = None,
    ) -> str:
        project = resolve_remote_scope(repo_root, arg_name="repo_root")
        norm_glob = _normalize_path_glob(path_glob) if path_glob else None

        async def _call(client):
            resp = await client.code_test_gaps(
                project=project,
                path_glob=norm_glob,
                min_lines=min_lines,
                semantic_threshold=semantic_threshold,
                max_results=max_results,
                exclude_globs=exclude_globs,
                test_globs=test_globs,
            )
            return format_test_gaps(resp)

        return await run_remote_tool(
            app, ctx, tool_name="find_untested_code",
            timeout_s=TIMEOUT_DUPLICATES_S, fn=_call,
        )

    @mcp.tool(name="analyze_code_health", description=REMOTE_DESCRIPTIONS["analyze_code_health"])
    async def analyze_code_health(
        ctx: Context,
        repo_root: str,
        path_glob: str | None = None,
        include_misplaced: bool = True,
        include_dead_code: bool = True,
        include_doc_staleness: bool = True,
        include_alerts: bool = True,
        max_results: int = 20,
        max_chunks: int = 10000,
        exclude_globs: list[str] | None = None,
    ) -> str:
        project = resolve_remote_scope(repo_root, arg_name="repo_root")
        norm_glob = _normalize_path_glob(path_glob) if path_glob else None

        async def _call(client):
            resp = await client.code_health(
                project=project,
                path_glob=norm_glob,
                include_misplaced=include_misplaced,
                include_dead_code=include_dead_code,
                include_doc_staleness=include_doc_staleness,
                include_alerts=include_alerts,
                max_results=max_results,
                max_chunks=max_chunks,
                exclude_globs=exclude_globs,
            )
            return format_code_health(resp)

        return await run_remote_tool(
            app, ctx, tool_name="analyze_code_health",
            timeout_s=TIMEOUT_DUPLICATES_S, fn=_call,
        )

    # ------------------------------------------------------------------ #
    # Final compaction & fail-closed surface verification
    # ------------------------------------------------------------------ #

    compact_published_tool_schemas(mcp, REMOTE_MULTI_QUERY_TOOL_NAMES)

    registered = mcp._tool_manager.list_tools()  # noqa: SLF001
    registered_names = {tool.name for tool in registered}
    if registered_names != REMOTE_TOOL_NAMES:
        raise RuntimeError(
            "remote MCP tool surface mismatch: "
            f"missing={sorted(REMOTE_TOOL_NAMES - registered_names)}, "
            f"extra={sorted(registered_names - REMOTE_TOOL_NAMES)}"
        )
    for tool in registered:
        if tool.context_kwarg != "ctx":
            raise RuntimeError(
                f"remote MCP tool {tool.name!r} failed Context injection detection "
                f"(context_kwarg={tool.context_kwarg!r})"
            )
        props = (tool.parameters or {}).get("properties") or {}
        if "ctx" in props:
            raise RuntimeError(
                f"remote MCP tool {tool.name!r} leaked 'ctx' into published JSON schema"
            )

    return mcp
