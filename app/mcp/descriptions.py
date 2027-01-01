"""Canonical instructions and tool descriptions for the embedded remote Streamable
HTTP `/mcp` server (26 pure server-side tools).

Kept separate from `mcp_plugin/retrieval_mcp_tool_contract.py` so remote agents
never receive instructions mentioning excluded local-host tools, `save_path`, or
default local working directories.
"""
from __future__ import annotations

from mcp_server.formatting import SEARCH_PRIORITY_INSTRUCTIONS

REMOTE_INSTRUCTIONS = (
    f"{SEARCH_PRIORITY_INSTRUCTIONS}\n\n"
    "Remote endpoint rules: this server has no access to your local filesystem or "
    "working directory. Always pass explicit absolute paths (e.g. 'C:/Users/Arc/Prd/retrival' "
    "or '/srv/project') for scope_dir / repo_root — never '.', '~', or relative paths. "
    "Call index_inventory() first if you are unsure of an indexed scope path. "
    "Stateless JSON responses are used (no server-side streaming progress notifications)."
)

REMOTE_DESCRIPTIONS: dict[str, str] = {
    "search_papers": (
        "Semantic hybrid (dense + sparse) search over 95k+ top-venue CS papers.\n\n"
        "Phrase the query as a full, specific description, not a bare keyword — e.g.\n"
        "\"retrieval-augmented generation with reranking for long documents\" beats \"RAG\".\n"
        "Returns title + venue/year + paper_id + best snippet; feed a paper_id into\n"
        "search_within_paper / match_paper.\n\n"
        "Args:\n"
        "    query: Natural-language description of what you're looking for.\n"
        "    top_k: How many papers to return.\n"
        "    venue: Optional venue filter, e.g. \"NeurIPS\", \"CVPR\", \"ACL\" (default: all venues).\n"
        "    year: Optional publication-year filter, e.g. 2024 (default: all years).\n"
        "    title_only: If true, match only against titles (default false = full text).\n"
        "        Only meaningful for source_type=\"paper\" — uploads and webpages have no\n"
        "        title chunk, so combining it with them returns cover pages at score 0.\n"
        "    source_type: Restrict to one kind of source: \"paper\" (the CS corpus),\n"
        "        \"upload\" (uploaded documents — whole books live here), \"webpage\", or\n"
        "        \"review\". Default: every source.\n\n"
        "Example: search_papers(query=\"mixture-of-experts routing stability\",\n"
        "                       venue=\"ICLR\", year=2024, top_k=5)"
    ),
    "search_arxiv": (
        "search_papers for arXiv computer-science preprints, which search_papers leaves out:\n"
        "use it for recent work that may not be published at a venue yet. Returns paper_ids\n"
        "like \"arxiv-2606.32000\" that search_within_paper and get_paper_markdown accept.\n\n"
        "Withdrawn papers are left out; include_withdrawn=true brings them back, marked\n"
        "[WITHDRAWN]. search_within_paper on a withdrawn paper_id works either way.\n\n"
        "Example: search_arxiv(query=\"test-time compute scaling for reasoning language models\",\n"
        "                      year=2026, top_k=5)"
    ),
    "search_within_paper": (
        "Search INSIDE one paper and get every matching passage with its score.\n\n"
        "Use it to locate specific claims/methods/numbers within a paper you already found\n"
        "via search_papers or search_arxiv.\n\n"
        "Args:\n"
        "    paper_id: The id exactly as search_papers printed it. Papers use their canonical\n"
        "        paper_id; uploaded documents and webpages come back as \"doc:<number>\".\n"
        "    query: What to find inside that paper.\n"
        "    top_k: How many passages to return."
    ),
    "get_paper_markdown": (
        "Return one paper's COMPLETE extracted Markdown inline (whole text, not\n"
        "search_within_paper's chunks, never truncated).\n\n"
        "For uploaded books (\"doc:<number>\" ids) exceeding the inline byte limit, this tool\n"
        "refuses to dump millions of characters into context and tells you to use\n"
        "search_within_paper instead (or fetch GET /api/documents/{doc_id}/markdown via HTTP).\n\n"
        "Args:\n"
        "    paper_id: Canonical paper_id or \"doc:<number>\" from search results."
    ),
    "match_document": (
        "Find corpus papers whose CONTENT is most similar to a passage you paste in —\n"
        "related-work discovery from an abstract or paragraph. Results aggregate per paper\n"
        "by how much of it the passage covers.\n\n"
        "Args:\n"
        "    text: The passage or abstract to match against the corpus.\n"
        "    top_k: How many papers to return."
    ),
    "match_paper": (
        "Queue an exact, durable content-neighbour match for an indexed paper.\n\n"
        "Returns quickly with a numeric task_id; poll match_paper_status for progress and\n"
        "final results.\n\n"
        "Args:\n"
        "    paper_id: Canonical id of the seed paper from a search result.\n"
        "    top_k: How many neighbours to return."
    ),
    "match_paper_status": (
        "Poll or cancel one durable exact match-paper job queued by match_paper.\n\n"
        "Args:\n"
        "    task_id: Numeric job id returned by match_paper.\n"
        "    cancel: Request cancellation before reading status."
    ),
    "list_conferences": (
        "List every venue in the corpus with its CCF tier and the years available.\n\n"
        "No arguments. Use it to discover valid `venue` values for search_papers."
    ),
    "corpus_stats": (
        "Report corpus size: number of papers, text chunks, vectors, and the embedding\n"
        "model in use."
    ),
    "journal_record": (
        "Record detailed work memory into the server-side journal so it is searchable later\n"
        "via journal_search.\n\n"
        "Args:\n"
        "    body: The memory content (what changed, root cause, how verified). Required.\n"
        "    scope_dir: Explicit absolute path of the project namespace (e.g.\n"
        "        \"C:/Users/Arc/Prd/retrival\" or \"/srv/repo\"). Required; relative paths and\n"
        "        '~' are rejected.\n"
        "    title: Optional short title for the entry.\n"
        "    source_kind: \"memory\" (default; accumulates) or \"doc\" (latest-wins).\n"
        "    tags: Optional list of tags, e.g. [\"bugfix\", \"retrieval\"]."
    ),
    "journal_search": (
        "Search server-side journal memory and stored project documents.\n\n"
        "Args:\n"
        "    query: Free text or exact terms to search.\n"
        "    scope_dir: Explicit absolute path of the project namespace (e.g.\n"
        "        \"C:/Users/Arc/Prd/retrival\"). Required; use index_inventory() to discover\n"
        "        stored scope paths.\n"
        "    top_k: Max entries to return.\n"
        "    mode: \"keyword\" (default FTS5 exact terms), \"hybrid\" (dense + sparse),\n"
        "        \"dense\", or \"sparse\".\n"
        "    dedup_by_entry: One best hit per entry (default true).\n"
        "    chunk_limit: Number of chunks returned per entry (1-20; default 3).\n"
        "    path_glob: Optional scope-relative subtree/file/glob filter (e.g. \"docs/\")."
    ),
    "journal_recent": (
        "List the most recent journal entries for a project scope (newest first).\n\n"
        "Args:\n"
        "    scope_dir: Explicit absolute path of the project namespace. Required.\n"
        "    limit: How many entries to list."
    ),
    "ace_context_aware": (
        "ACE: retrieve the playbook bullets most relevant to a query for a project scope.\n\n"
        "Args:\n"
        "    query: What you're about to do (a task or question).\n"
        "    scope_dir: Explicit absolute path of the project namespace. Required.\n"
        "    domain: Optional tag filter, e.g. \"qdrant\", \"frontend\".\n"
        "    top_k: How many bullets to return."
    ),
    "ace_enhance_prompt": (
        "ACE: augment a prompt with the project's most relevant playbook bullets (does not\n"
        "call any LLM itself).\n\n"
        "Args:\n"
        "    prompt: The prompt you intend to run.\n"
        "    scope_dir: Explicit absolute path of the project namespace. Required.\n"
        "    focus_area: Optional text to bias retrieval (default: prompt)."
    ),
    "ace_smart_generate": (
        "ACE: return playbook-grounded guidance plus an enhanced prompt for a task.\n\n"
        "Args:\n"
        "    prompt: The task you're about to do.\n"
        "    scope_dir: Explicit absolute path of the project namespace. Required.\n"
        "    context: Optional extra text to bias retrieval.\n"
        "    auto_enhance: If true (default), retrieve and attach relevant bullets."
    ),
    "ace_smart_reflect": (
        "ACE: curate a transferable lesson into a project's playbook (grow-and-refine\n"
        "dedup; no LLM is called).\n\n"
        "Args:\n"
        "    code: The lesson or observation to record (required).\n"
        "    scope_dir: Explicit absolute path of the project namespace. Required.\n"
        "    auto_suggest: Accepted for drop-in compatibility; ignored.\n"
        "    section: patterns | best_practices | insights | failure_mode.\n"
        "    domain: Optional tag to group the lesson.\n"
        "    anti_pattern: Optional ReDoS-safe regex rule checked deterministically on\n"
        "        changed code by Mistake-Memory Guard (zero false positives).\n"
        "    applies_to: Optional comma-separated relative path globs scoping the rule\n"
        "        (e.g. \"core/storage/*.py\")."
    ),
    "ace_playbook": (
        "ACE: list curated playbook bullets with helpful/harmful counters.\n\n"
        "Args:\n"
        "    scope_dir: Explicit absolute path of the project namespace, or \"*\" to list\n"
        "        bullets across all projects. Required.\n"
        "    domain: Optional tag filter.\n"
        "    limit: Max bullets to list."
    ),
    "search_code": (
        "Search indexed code and return syntax-aware chunks with `path:line` citations:\n"
        "your stored repositories (\"private\"), the curated Public Code corpus (\"public\"),\n"
        "or both fused (\"all\").\n\n"
        "Modes: \"keyword\" (exact symbols/identifiers), \"hybrid\" (default semantic +\n"
        "keyword RRF), or \"dense\" (semantic only).\n\n"
        "Args:\n"
        "    query: What the code does, or an exact symbol for keyword mode.\n"
        "    top_k: How many chunks to return (1-50).\n"
        "    repo_root: Required when sources is \"private\" or \"all\": an explicit absolute\n"
        "        scope path (e.g. \"C:/Users/Arc/Prd/retrival\"), a list of absolute paths,\n"
        "        or \"*\" for every stored scope you own. Omit when sources=\"public\".\n"
        "        Use index_inventory() to discover stored scope paths.\n"
        "    mode: \"keyword\" | \"hybrid\" (default) | \"dense\".\n"
        "    rerank: Cross-encoder re-scoring for higher precision (slower).\n"
        "    language: Optional tree-sitter language filter, e.g. \"python\", \"rust\", \"go\".\n"
        "    path_glob: Optional scope-relative path filter (private code only).\n"
        "    max_per_file: Optional cap on hits per file (private code only).\n"
        "    sources: \"private\" (default) | \"public\" | \"all\".\n"
        "    source_ids: Public side only: restrict to curated repository ids.\n"
        "    domains: Public side only: restrict to curated domains.\n"
        "    show_line_numbers: Prefix code lines with source line numbers (default true)."
    ),
    "find_duplicate_code": (
        "Find duplicated code and duplicated design inside one stored code repository:\n"
        "pairs of files sharing similar logic, reported with `path:line` ranges.\n\n"
        "Args:\n"
        "    repo_root: Explicit absolute path of the stored repository scope (required;\n"
        "        call index_inventory() to confirm the stored path).\n"
        "    threshold: Chunk cosine similarity threshold (0-1, default 0.92).\n"
        "    min_shared_chunks: Minimum shared chunks per file pair (default 2).\n"
        "    max_pairs: Cap on reported file pairs (1-500).\n"
        "    max_examples: Shared chunk citations per pair (1-20).\n"
        "    exclude_globs: Optional gitignore-syntax globs to skip (omit for defaults,\n"
        "        pass [] to scan everything)."
    ),
    "index_inventory": (
        "List stored indexed projects: one line per indexed directory with file count and\n"
        "last-indexed time, grouped by host. Use this to discover exact absolute scope\n"
        "paths for search_code, journal_search, find_duplicate_code, and ace_* tools.\n\n"
        "Args:\n"
        "    host: Optional host filter.\n"
        "    project: Optional substring filter on project paths, e.g. \"retrival\".\n"
        "    limit: Max projects to list."
    ),
    "list_public_code_sources": (
        "List curated public repositories, domains, active revisions, coverage counts,\n"
        "update policies, and check failures. Admin/internal access required."
    ),
    "add_public_code_source": (
        "Register one curated Git repository and optionally queue its first index.\n\n"
        "Proxy and credential arguments are SERVER-SIDE profile names only. Never pass raw\n"
        "cookies, tokens, passwords, private keys, or Authorization header values."
    ),
    "check_public_code_updates": (
        "Queue non-blocking upstream revision checks for curated public repositories.\n"
        "Empty selections check all sources."
    ),
    "index_public_code_sources": (
        "Queue mirror refresh, AST chunking, embedding, validation, and promotion for\n"
        "selected curated public repositories. Empty selections index all sources."
    ),
    "set_public_code_update_policy": (
        "Set a curated public repository to manual or scheduled update checks."
    ),
    "public_code_job_status": (
        "Poll one curated public-code job by job_id, or list recent durable jobs when\n"
        "job_id is omitted."
    ),
    "match_code_to_papers": (
        "Map an indexed repository, subdirectory/file, or raw code snippet to the closest\n"
        "research papers and arXiv preprints using multi-chunk coverage aggregation.\n\n"
        "Pass exactly one of `repo_root` (an explicit absolute scope path) or `code`.\n\n"
        "Args:\n"
        "    repo_root: Explicit absolute path of an indexed scope (mutually exclusive with code).\n"
        "    path_glob: Optional scope-relative filter when using repo_root.\n"
        "    code: Optional raw code snippet (up to 64,000 chars; mutually exclusive with repo_root).\n"
        "    language: Optional language hint for raw code snippets.\n"
        "    include_papers: Include conference/journal papers (default true).\n"
        "    include_arxiv: Include arXiv CS preprints (default true).\n"
        "    venue: Optional venue filter.\n"
        "    year: Optional publication year filter.\n"
        "    top_k: Max papers to return (1-50, default 10)."
    ),
    "check_review_pitfalls": (
        "Search indexed OpenReview reviewer critiques for recurring objections (ablations,\n"
        "baselines, scalability, failure boundaries) relevant to a research method or\n"
        "stored code repository. Returns qualitative critique examples with coverage notes.\n\n"
        "Args:\n"
        "    query: Method or proposal description (provide query, repo_root, or both).\n"
        "    repo_root: Optional explicit absolute path of a stored code scope.\n"
        "    path_glob: Optional scope-relative filter when using repo_root.\n"
        "    venue: Optional venue filter.\n"
        "    year: Optional year filter.\n"
        "    top_k: Max critique examples to return (1-30, default 10).\n"
        "    rerank: Cross-encoder rescoring for precision (default true)."
    ),
    "research_radar": (
        "Read daily arXiv Research Radar hits, list your active watches, or trigger a\n"
        "radar sweep against the latest completed daily arXiv delta run.\n\n"
        "Args:\n"
        "    action: \"latest\" (list matched papers, default), \"watches\" (list watches),\n"
        "        or \"run\" (score your watches against a completed arXiv delta task).\n"
        "    repo_root: Optional explicit absolute scope path filter for \"latest\".\n"
        "    watch_id: Optional watch ID filter for \"latest\".\n"
        "    delta_task_id: Optional specific arXiv delta task ID for \"latest\" or \"run\".\n"
        "    force: Re-run watches already scored for delta_task_id (default false).\n"
        "    limit: Max hits to return for \"latest\" (1-200, default 20)."
    ),
    "manage_research_radar": (
        "Create, update, or remove a daily arXiv Research Radar watch for a stored\n"
        "repository scope or a free-text research topic.\n\n"
        "Args:\n"
        "    action: \"watch\" (add or update a watch) or \"unwatch\" (delete by watch_id).\n"
        "    repo_root: Explicit absolute path of a stored code scope to watch.\n"
        "    topic_query: Free-text research topic to watch.\n"
        "    label: Optional short display name for the watch.\n"
        "    watch_id: Required when action=\"unwatch\".\n"
        "    min_score: Optional cosine score floor (0-1; default 0.50 scope / 0.62 topic).\n"
        "    max_papers: Max matched papers stored per daily delta (1-50, default 5)."
    ),
    "find_oss_reference": (
        "Compare your stored code or a raw snippet against 88+ curated Public Code OSS\n"
        "repositories (PyTorch, vLLM, Qdrant, etc.) and/or your other private scopes.\n"
        "Separates vendored/exact copies (>=0.995) from genuine references.\n\n"
        "Args:\n"
        "    repo_root: Explicit absolute path of an indexed scope (required for private/all;\n"
        "        mutually exclusive with code).\n"
        "    path_glob: Optional scope-relative path filter when using repo_root.\n"
        "    code: Optional raw code snippet (public mode only; mutually exclusive with repo_root).\n"
        "    sources: \"public\" (default, curated OSS; admin required), \"private\" (your other\n"
        "        private repos), or \"all\" (both; admin required).\n"
        "    source_ids: Public side only: restrict to specific OSS repo IDs.\n"
        "    domains: Public side only: restrict to specific curated domains.\n"
        "    language: Optional language filter.\n"
        "    threshold: Minimum similarity threshold (0-1, default 0.78 public / 0.90 private).\n"
        "    top_k: Max file matches per leg (1-50, default 10).\n"
        "    rerank: Public side only: cross-encoder rescore references (default false)."
    ),
    "find_untested_code": (
        "Find production functions and routes in a stored code repository that lack both\n"
        "lexical and semantic test coverage, and recommend the nearest already-tested\n"
        "sibling function and its test file as a template.\n\n"
        "Args:\n"
        "    repo_root: Explicit absolute path of the stored code scope (required).\n"
        "    path_glob: Optional scope-relative filter on production files (tests stay visible).\n"
        "    min_lines: Minimum function/class line span to evaluate (default 10).\n"
        "    semantic_threshold: Cosine threshold above which a function counts as semantically\n"
        "        covered by tests (0-1, default 0.68).\n"
        "    max_results: Max flagged files to return (1-100, default 20).\n"
        "    exclude_globs: Optional gitignore-syntax globs to exclude (omit for defaults).\n"
        "    test_globs: Optional scope-relative globs defining custom test file paths."
    ),
    "analyze_code_health": (
        "Run an on-demand codebase health report on a stored repository: semantically\n"
        "misplaced files, full-scope orphan/test-only dead-code candidates, doc-code path\n"
        "staleness, and persisted background alerts (clone drift, mistake guard, radar).\n\n"
        "Args:\n"
        "    repo_root: Explicit absolute path of the stored code scope (required).\n"
        "    path_glob: Optional scope-relative filter on reported files (full scope still\n"
        "        checked for references and cross-directory neighbors).\n"
        "    include_misplaced: Include misplaced-file analysis (default true).\n"
        "    include_dead_code: Include orphan/test-only dead-code candidates (default true;\n"
        "        skipped honestly if full scope exceeds max_chunks).\n"
        "    include_doc_staleness: Include doc-code path staleness scan (default true).\n"
        "    include_alerts: Include persisted background alerts without consuming delivery\n"
        "        (default true).\n"
        "    max_results: Max items per section (1-100, default 20).\n"
        "    max_chunks: Safety chunk cap for health scans (100-25000, default 10000).\n"
        "    exclude_globs: Optional gitignore-syntax globs to exclude (omit for defaults)."
    ),
}
