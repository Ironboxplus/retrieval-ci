"""Module 1: Diff-driven Clone Drift / Missed Sibling Fix detector.

Why diff-driven (not vector-threshold-only):
  - Fixing a 1-line bug inside one file of a standing near-duplicate pair often keeps
    chunk cosine above 0.92, so a vector-drop-only check silently misses the exact bug
    pattern it was designed to catch.
  - Conversely, relying only on ``shared_chunks`` counts fluctuates across asymmetric
    incremental scans and false-triggers when shared logic is extracted into a helper
    file ``C`` or when an unrelated function is appended to ``A``.

How this detector works with near-zero false positives and 0 Qdrant search RPCs:
  1. Start ONLY from standing historical duplicate pairs (``stored``) where EXACTLY ONE
     side was modified (``edited_path`` in ``changed``) and the other side
     (``sibling_path``) was NOT modified, NOT removed, and is still live in the catalog.
  2. Suppress extract-to-helper moves: if ``found`` now contains a NEW pair ``(C, B)``
     (not previously in ``stored``) where ``C`` was also changed in this batch, the logic
     was extracted rather than missed.
  3. Scroll ONLY the candidate pairs' files in ONE batched Qdrant ``scroll`` (deduped with
     ``_SpanClaims``, ``with_vectors=["dense"]`` when sparse is enabled else ``True``,
     immediately packed into contiguous ``np.float32``), and compute exact chunk-to-chunk
     cosine ``E @ S.T`` with greedy 1-to-1 matching so an appended unrelated chunk cannot
     collide against an already-matched sibling chunk.
  4. Compare matched pairs via ``difflib`` (ignoring whitespace/CRLF-only edits and
     unrelated rewrites below ratio floor): detect BOTH targeted 1–25 line diffs
     (including ``sim >= 0.92``!) AND vector divergence into ``[0.78, 0.92)``.
  5. Track cooldown per ``(edited_path, sibling_path, sibling_hash)`` and automatically
     invalidate stale undelivered drift alerts when a later edit updates ``sibling_path``.
"""
from __future__ import annotations

import difflib
import hashlib
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Sequence

import numpy as np

from app.services.code_kb.analysis_store import (
    KIND_CLONE_DRIFT,
    CodeAnalysisStore,
    StoredPair,
)
from app.services.code_kb.duplicates import ScanGuard, UNGUARDED, _SpanClaims
from app.services.code_kb.vector_store import CodeVectorStore
from core.code_kb.duplicate_rollup import DuplicateFilePair

logger = logging.getLogger("code_kb.clone_drift")

DRIFT_SIM_LOW = 0.78
DRIFT_SIM_HIGH = 0.92
# Minimum SequenceMatcher text ratio so semantically adjacent but unrelated functions
# never produce noisy diffs.
TEXT_RATIO_FLOOR_SAME_TIER = 0.55
TEXT_RATIO_FLOOR_DIVERGED = 0.45
MAX_CANDIDATE_PAIRS = 20
MAX_FILE_CHUNKS = 200
MAX_DIFF_COMPARE_LINES = 250
MAX_DIFF_PREVIEW_LINES = 6
MAX_DIFF_PREVIEW_CHARS = 280
SUMMARY_DRIFTS = 3
_SCROLL_PAGE = 500
_PAYLOAD_FIELDS = ["path", "start_line", "end_line", "label", "project", "code"]


@dataclass(frozen=True)
class _FileChunk:
    point_id: Any
    path: str
    start_line: int
    end_line: int
    label: str
    code: str
    vector: np.ndarray  # unit-normalized float32


@dataclass(frozen=True)
class CloneDriftFinding:
    edited_path: str
    sibling_path: str
    edited_start_line: int
    edited_end_line: int
    sibling_start_line: int
    sibling_end_line: int
    prior_max_score: float
    current_score: float
    text_ratio: float
    drift_kind: str  # "targeted_diff" | "vector_divergence"
    diff_preview: str
    sibling_hash: str

    def to_json(self) -> dict[str, Any]:
        return {
            "edited_path": self.edited_path,
            "sibling_path": self.sibling_path,
            "edited_lines": f"{self.edited_start_line}-{self.edited_end_line}",
            "sibling_lines": f"{self.sibling_start_line}-{self.sibling_end_line}",
            "prior_max_score": round(self.prior_max_score, 4),
            "current_score": round(self.current_score, 4),
            "text_ratio": round(self.text_ratio, 4),
            "drift_kind": self.drift_kind,
            "diff_preview": self.diff_preview,
        }


@dataclass
class CloneDriftResult:
    findings: list[CloneDriftFinding] = field(default_factory=list)
    checked_pairs: int = 0
    suppressed_refactors: int = 0
    suppressed_cooldown: int = 0
    invalidated_previous: bool = False


def _norm_key(path: str, *, case_sensitive: bool) -> str:
    return path if case_sensitive else path.casefold()


def _norm_pair_key(a: str, b: str, *, case_sensitive: bool) -> tuple[str, str]:
    na = _norm_key(a, case_sensitive=case_sensitive)
    nb = _norm_key(b, case_sensitive=case_sensitive)
    return (na, nb) if na <= nb else (nb, na)


def _normalize_lines(code: str) -> list[str]:
    return code.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _stripped_nonempty(code: str) -> list[str]:
    return [line.strip() for line in _normalize_lines(code) if line.strip()]


def _build_diff_preview(sibling_code: str, edited_code: str) -> tuple[float, str, int]:
    """Compare ``sibling_code`` -> ``edited_code`` (``+`` = added in edited, ``-`` = removed).

    Returns ``(similarity_ratio, clipped_preview, changed_line_count)``.
    """
    if _stripped_nonempty(sibling_code) == _stripped_nonempty(edited_code):
        return 1.0, "", 0
    sib_lines = _normalize_lines(sibling_code)[:MAX_DIFF_COMPARE_LINES]
    ed_lines = _normalize_lines(edited_code)[:MAX_DIFF_COMPARE_LINES]
    matcher = difflib.SequenceMatcher(None, sib_lines, ed_lines, autojunk=False)
    ratio = float(matcher.ratio())

    raw_diff = list(difflib.unified_diff(sib_lines, ed_lines, fromfile="sibling", tofile="edited", lineterm="", n=1))
    # Skip only the 2 unified-diff file header lines and hunk markers, NEVER real code lines
    # beginning with `--` (SQL comments) or `++` (C++/JS increment).
    body_lines = [
        line for line in raw_diff[2:]
        if not line.startswith("@@ ")
    ]
    changed = sum(1 for ln in body_lines if ln.startswith(("+", "-")))
    preview_lines = [ln for ln in body_lines if ln.startswith(("+", "-"))][:MAX_DIFF_PREVIEW_LINES]
    preview = "\n".join(preview_lines)
    if len(preview) > MAX_DIFF_PREVIEW_CHARS:
        preview = preview[:MAX_DIFF_PREVIEW_CHARS - 3].rstrip() + "..."
    return ratio, preview, changed


def _extract_dense_vector(raw_vector: Any) -> np.ndarray | None:
    vec = raw_vector.get("dense") if isinstance(raw_vector, dict) else raw_vector
    if not vec:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not np.isfinite(norm):
        return None
    return arr / norm


def _scroll_candidate_files(
    vector_store: CodeVectorStore,
    *,
    owner_user_id: str,
    aliases: Sequence[str],
    paths: Sequence[str],
    case_sensitive: bool,
    guard: ScanGuard,
) -> dict[str, list[_FileChunk]]:
    """Fetch chunks + unit-normalized ``np.float32`` dense vectors for candidate files.

    Returned dict is keyed by ``_norm_key(path, case_sensitive=case_sensitive)`` so
    Windows case-variant spellings match cleanly.
    """
    path_list = list(dict.fromkeys(p for p in paths if p))
    if not path_list:
        return {}
    store = vector_store.store
    with_vectors: Any = ["dense"] if store.supports_sparse else True
    scope_dict: dict[str, Any] = {
        "owner_user_id": owner_user_id,
        "project": aliases[0] if len(aliases) == 1 else list(aliases),
        "path": path_list,
    }
    qf = store._build_filter(scope_dict)
    claims = _SpanClaims()
    by_path: dict[str, list[_FileChunk]] = {}
    offset: Any = None
    while True:
        with guard.batch():
            rows, offset = store.client.scroll(
                vector_store.collection_name,
                scroll_filter=qf,
                limit=_SCROLL_PAGE,
                offset=offset,
                with_payload=_PAYLOAD_FIELDS,
                with_vectors=with_vectors,
            )
        for row in rows:
            payload = row.payload or {}
            path = str(payload.get("path") or "")
            if not path:
                continue
            start_line = int(payload.get("start_line") or 0)
            end_line = int(payload.get("end_line") or 0)
            label = str(payload.get("label") or "")
            proj = str(payload.get("project") or "")
            pnorm = _norm_key(path, case_sensitive=case_sensitive)
            if not claims.admit((pnorm, start_line, end_line, label), proj):
                continue
            vec = _extract_dense_vector(row.vector)
            if vec is None:
                continue
            by_path.setdefault(pnorm, []).append(_FileChunk(
                point_id=row.id,
                path=path,
                start_line=start_line,
                end_line=end_line,
                label=label,
                code=str(payload.get("code") or ""),
                vector=vec,
            ))
        if offset is None:
            break
    for key, chunks in list(by_path.items()):
        chunks.sort(key=lambda c: (c.start_line, c.end_line, c.label))
        if len(chunks) > MAX_FILE_CHUNKS:
            by_path[key] = chunks[:MAX_FILE_CHUNKS]
    return by_path


def _fallback_file_hash(chunks: Sequence[_FileChunk]) -> str:
    h = hashlib.sha256()
    for ch in chunks:
        h.update(f"{ch.start_line}:{ch.end_line}:{ch.code}\n".encode("utf-8", errors="replace"))
    return h.hexdigest()[:32]


def _greedy_match_chunks(
    edited_chunks: Sequence[_FileChunk],
    sibling_chunks: Sequence[_FileChunk],
    *,
    min_sim: float = DRIFT_SIM_LOW,
) -> list[tuple[float, _FileChunk, _FileChunk]]:
    """Greedy 1-to-1 cosine matching so an appended unrelated chunk cannot steal a
    sibling chunk already matched at ~1.0."""
    if not edited_chunks or not sibling_chunks:
        return []
    e_mat = np.stack([c.vector for c in edited_chunks], axis=0)
    s_mat = np.stack([c.vector for c in sibling_chunks], axis=0)
    if e_mat.shape[1] != s_mat.shape[1]:
        return []
    sims = e_mat @ s_mat.T
    rows, cols = np.where(sims >= min_sim)
    if rows.size == 0:
        return []
    candidates = sorted(
        ((float(sims[i, j]), int(i), int(j)) for i, j in zip(rows.tolist(), cols.tolist())),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    used_e: set[int] = set()
    used_s: set[int] = set()
    matched: list[tuple[float, _FileChunk, _FileChunk]] = []
    for sim, i, j in candidates:
        if i in used_e or j in used_s:
            continue
        used_e.add(i)
        used_s.add(j)
        matched.append((sim, edited_chunks[i], sibling_chunks[j]))
    return matched


def _examples_unchanged(
    stored_pair: StoredPair,
    found_pair: DuplicateFilePair | None,
    matched: Sequence[tuple[float, _FileChunk, _FileChunk]],
) -> bool:
    """True when the standing pair still matches at identical scores on its recorded top
    examples (indicating the edit touched an unrelated part of ``edited_path``)."""
    if found_pair is None or found_pair.shared_chunks < stored_pair.shared_chunks:
        return False
    if not stored_pair.examples:
        return False
    if any(DRIFT_SIM_LOW <= sim < DRIFT_SIM_HIGH for sim, _e, _s in matched):
        return False
    prior_scores = sorted((float(ex.get("score") or 0.0) for ex in stored_pair.examples), reverse=True)
    current_scores = sorted((sim for sim, _e, _s in matched), reverse=True)[:len(prior_scores)]
    if len(current_scores) < len(prior_scores):
        return False
    # Allow small float32-vs-TurboQuant tolerance (~1e-3) while still catching real drift.
    return all(abs(a - b) <= 1e-3 for a, b in zip(prior_scores, current_scores))


def summarize_clone_drift(findings: Sequence[CloneDriftFinding]) -> str | None:
    if not findings:
        return None
    n = len(findings)
    header = (
        f"[Clone drift] {n} historical clone sibling{'s were' if n != 1 else ' was'} "
        "not updated after the last edit:"
    )
    lines = [header]
    for f in findings[:SUMMARY_DRIFTS]:
        lines.append(
            f"- {f.edited_path}:{f.edited_start_line}-{f.edited_end_line} edited, "
            f"sibling {f.sibling_path}:{f.sibling_start_line}-{f.sibling_end_line} unchanged "
            f"(sim {f.prior_max_score:.2f}->{f.current_score:.2f}, {f.drift_kind})"
        )
        if f.diff_preview:
            compact = " | ".join(ln.strip() for ln in f.diff_preview.splitlines()[:3])
            if len(compact) > 180:
                compact = compact[:177].rstrip() + "..."
            lines.append(f"  diff: {compact}")
    if n > SUMMARY_DRIFTS:
        lines.append(f"... {n - SUMMARY_DRIFTS} more (see GET /api/code/analysis/alerts)")
    return "\n".join(lines)


def detect_clone_drift(
    *,
    vector_store: CodeVectorStore,
    store: CodeAnalysisStore,
    owner_user_id: str,
    project: str,
    aliases: Sequence[str],
    changed_paths: Sequence[str],
    removed_paths: Sequence[str],
    stored_pairs: Mapping[tuple[str, str], StoredPair],
    found_pairs: Mapping[tuple[str, str], DuplicateFilePair],
    case_sensitive: bool = True,
    guard: ScanGuard = UNGUARDED,
    now: datetime,
) -> CloneDriftResult:
    """Detect asymmetrically edited standing clones and manage cooldown / invalidation."""
    result = CloneDriftResult()
    changed_by_norm: dict[str, list[str]] = {}
    for p in changed_paths:
        if p:
            changed_by_norm.setdefault(_norm_key(p, case_sensitive=case_sensitive), []).append(p)
    changed_norm = set(changed_by_norm)
    removed_norm = {_norm_key(p, case_sensitive=case_sensitive) for p in removed_paths if p}

    # Reset cooldown rows ONLY when a path was the untouched sibling that finally updated
    # (or either side was removed). Preserve (edited_path, sibling_path) cooldowns across
    # repeat edits to edited_path while sibling_path remains untouched!
    if changed_paths or removed_paths:
        store.clear_clone_drift_history(
            owner_user_id,
            project,
            sibling_paths=changed_paths,
            removed_paths=removed_paths,
            case_sensitive=case_sensitive,
        )

    # Read any currently undelivered drift pairs so a sibling catch-up edit does not
    # fire a reverse boomerang alert against the already-fixed file.
    pending_reverse_pairs: set[tuple[str, str]] = set()
    prev_state = store.get_state(owner_user_id, project, kind=KIND_CLONE_DRIFT)
    if (
        prev_state is not None
        and prev_state.version > prev_state.delivered_version
        and isinstance(prev_state.summary, dict)
    ):
        for item in prev_state.summary.get("pairs") or ():
            if isinstance(item, dict):
                ed_prev = _norm_key(str(item.get("edited_path") or ""), case_sensitive=case_sensitive)
                sib_prev = _norm_key(str(item.get("sibling_path") or ""), case_sensitive=case_sensitive)
                if ed_prev and sib_prev:
                    pending_reverse_pairs.add((sib_prev, ed_prev))

    # Identify candidate standing pairs where EXACTLY ONE side changed and the sibling
    # was neither edited nor removed.
    candidates: list[tuple[str, str, StoredPair, DuplicateFilePair | None]] = []
    stored_keys_norm = {
        _norm_pair_key(a, b, case_sensitive=case_sensitive)
        for a, b in stored_pairs
    }
    found_by_norm = {
        _norm_pair_key(a, b, case_sensitive=case_sensitive): pair
        for (a, b), pair in found_pairs.items()
    }
    found_keys_norm = set(found_by_norm)

    for (path_a, path_b), spair in stored_pairs.items():
        na = _norm_key(path_a, case_sensitive=case_sensitive)
        nb = _norm_key(path_b, case_sensitive=case_sensitive)
        a_changed = na in changed_norm
        b_changed = nb in changed_norm
        a_removed = na in removed_norm
        b_removed = nb in removed_norm
        if a_removed or b_removed or (a_changed == b_changed):
            continue
        edited_path, sibling_path = (path_a, path_b) if a_changed else (path_b, path_a)
        sib_norm = _norm_key(sibling_path, case_sensitive=case_sensitive)
        ed_norm = _norm_key(edited_path, case_sensitive=case_sensitive)

        # Suppress boomerang alert when this edit is the sibling catching up to an
        # active undelivered drift alert in the opposite direction.
        if (ed_norm, sib_norm) in pending_reverse_pairs:
            continue

        # Suppress extract-to-helper moves: a NEW pair (C, sibling) where C is another
        # changed file in this batch and (C, sibling) was NOT already standing.
        extracted = False
        for c_norm in changed_norm:
            if c_norm in (ed_norm, sib_norm):
                continue
            cand_key = _norm_pair_key(c_norm, sib_norm, case_sensitive=True)
            if cand_key in found_keys_norm and cand_key not in stored_keys_norm:
                extracted = True
                break
        if extracted:
            result.suppressed_refactors += 1
            continue

        candidates.append((
            edited_path,
            sibling_path,
            spair,
            found_by_norm.get(_norm_pair_key(path_a, path_b, case_sensitive=case_sensitive)),
        ))

    if not candidates:
        result.invalidated_previous = _maybe_invalidate_previous_drift(
            store, owner_user_id, project, changed_norm=changed_norm,
            removed_norm=removed_norm, case_sensitive=case_sensitive, now=now,
        )
        return result

    # Prioritize highest historical similarity & shared chunk count, bounded for .88 RAM.
    candidates.sort(key=lambda item: (-item[2].shared_chunks, -item[2].max_score, item[0], item[1]))
    candidates = candidates[:MAX_CANDIDATE_PAIRS]

    # Verify siblings are still live in catalog and collect their content_hashes.
    sibling_paths = [sib for _ed, sib, _sp, _fp in candidates]
    live_hashes = store.catalog_live_hashes(
        owner_user_id, aliases, sibling_paths, case_sensitive=case_sensitive,
    )
    live_candidates = [
        item for item in candidates
        if _norm_key(item[1], case_sensitive=case_sensitive) in live_hashes
    ]
    if not live_candidates:
        result.invalidated_previous = _maybe_invalidate_previous_drift(
            store, owner_user_id, project, changed_norm=changed_norm,
            removed_norm=removed_norm, case_sensitive=case_sensitive, now=now,
        )
        return result

    # Include both stored spellings and current changed_paths spellings for Qdrant scroll.
    all_paths: list[str] = []
    for ed, sib, _sp, _fp in live_candidates:
        all_paths.append(ed)
        all_paths.extend(changed_by_norm.get(_norm_key(ed, case_sensitive=case_sensitive), ()))
        all_paths.append(sib)
    chunks_by_path = _scroll_candidate_files(
        vector_store, owner_user_id=owner_user_id, aliases=aliases,
        paths=all_paths, case_sensitive=case_sensitive, guard=guard,
    )
    guard.finish()

    cooldowns = store.clone_drift_cooldowns(
        owner_user_id,
        project,
        [(ed, sib) for ed, sib, _sp, _fp in live_candidates],
        case_sensitive=case_sensitive,
    )

    recorded_cooldowns: list[tuple[str, str, str]] = []
    for edited_path, sibling_path, spair, fpair in live_candidates:
        result.checked_pairs += 1
        ed_norm = _norm_key(edited_path, case_sensitive=case_sensitive)
        sib_norm = _norm_key(sibling_path, case_sensitive=case_sensitive)
        ed_chunks = chunks_by_path.get(ed_norm) or []
        sib_chunks = chunks_by_path.get(sib_norm) or []
        if not ed_chunks or not sib_chunks:
            continue

        sibling_hash = live_hashes.get(sib_norm) or _fallback_file_hash(sib_chunks)
        prev_cd = cooldowns.get((ed_norm, sib_norm))
        if prev_cd is not None and prev_cd[0] == sibling_hash:
            result.suppressed_cooldown += 1
            continue

        matched = _greedy_match_chunks(ed_chunks, sib_chunks, min_sim=DRIFT_SIM_LOW)
        if not matched:
            continue
        if _examples_unchanged(spair, fpair, matched):
            continue

        best_finding: CloneDriftFinding | None = None
        for sim, ed_c, sib_c in matched:
            ratio, preview, changed_lines = _build_diff_preview(sib_c.code, ed_c.code)
            if changed_lines == 0 or not preview:
                continue
            if sim < DRIFT_SIM_HIGH:
                if ratio < TEXT_RATIO_FLOOR_DIVERGED:
                    continue
                drift_kind = "vector_divergence"
            else:
                if ratio < TEXT_RATIO_FLOOR_SAME_TIER:
                    continue
                # Skip only clear convergence upward (e.g. sibling edited to match, 0.93 -> 0.99);
                # allow small float32-vs-TurboQuant score deltas (~0.01) on 1-line fixes.
                if sim > spair.max_score + 0.03:
                    continue
                drift_kind = "targeted_diff"
            cand = CloneDriftFinding(
                edited_path=edited_path,
                sibling_path=sibling_path,
                edited_start_line=ed_c.start_line,
                edited_end_line=ed_c.end_line,
                sibling_start_line=sib_c.start_line,
                sibling_end_line=sib_c.end_line,
                prior_max_score=spair.max_score,
                current_score=sim,
                text_ratio=ratio,
                drift_kind=drift_kind,
                diff_preview=preview,
                sibling_hash=sibling_hash,
            )
            if best_finding is None or (
                cand.drift_kind == "vector_divergence" and best_finding.drift_kind != "vector_divergence"
            ) or (
                cand.drift_kind == best_finding.drift_kind and cand.text_ratio > best_finding.text_ratio
            ):
                best_finding = cand

        if best_finding is not None:
            result.findings.append(best_finding)
            recorded_cooldowns.append((edited_path, sibling_path, sibling_hash))

    if result.findings:
        store.record_clone_drift_alerts(
            owner_user_id, project, recorded_cooldowns, now=now, case_sensitive=case_sensitive,
        )
        merged_pairs = _merge_with_undelivered_drift(
            store,
            owner_user_id,
            project,
            new_findings=result.findings,
            changed_norm=changed_norm,
            removed_norm=removed_norm,
            case_sensitive=case_sensitive,
        )
        text = _summarize_clone_drift_dicts(merged_pairs)
        store.publish_kind_summaries(
            owner_user_id,
            project,
            {
                KIND_CLONE_DRIFT: {
                    "text": text,
                    "status": "drift_detected",
                    "count": len(merged_pairs),
                    "pairs": merged_pairs,
                }
            },
            now=now,
        )
    else:
        result.invalidated_previous = _maybe_invalidate_previous_drift(
            store, owner_user_id, project, changed_norm=changed_norm,
            removed_norm=removed_norm, case_sensitive=case_sensitive, now=now,
        )

    return result


def _parse_line_span(raw: Any) -> tuple[int, int]:
    """Parse ``"start-end"`` strings produced by ``to_json()`` back into integer line spans."""
    if isinstance(raw, str) and "-" in raw:
        a, _, b = raw.partition("-")
        try:
            return int(a.strip()), int(b.strip())
        except ValueError:
            pass
    return 0, 0


def _finding_from_pair_dict(item: Mapping[str, Any]) -> CloneDriftFinding | None:
    ed = str(item.get("edited_path") or "")
    sib = str(item.get("sibling_path") or "")
    if not ed or not sib:
        return None
    ed_s = int(item.get("edited_start_line") or 0)
    ed_e = int(item.get("edited_end_line") or 0)
    if ed_s == 0 and ed_e == 0 and item.get("edited_lines"):
        ed_s, ed_e = _parse_line_span(item.get("edited_lines"))
    sib_s = int(item.get("sibling_start_line") or 0)
    sib_e = int(item.get("sibling_end_line") or 0)
    if sib_s == 0 and sib_e == 0 and item.get("sibling_lines"):
        sib_s, sib_e = _parse_line_span(item.get("sibling_lines"))
    return CloneDriftFinding(
        edited_path=ed,
        sibling_path=sib,
        edited_start_line=ed_s,
        edited_end_line=ed_e,
        sibling_start_line=sib_s,
        sibling_end_line=sib_e,
        prior_max_score=float(item.get("prior_max_score") or 0.0),
        current_score=float(item.get("current_score") or 0.0),
        text_ratio=float(item.get("text_ratio") or 0.0),
        drift_kind=str(item.get("drift_kind") or "targeted_diff"),
        diff_preview=str(item.get("diff_preview") or ""),
        sibling_hash=str(item.get("sibling_hash") or ""),
    )


def _summarize_clone_drift_dicts(pairs: Sequence[Mapping[str, Any]]) -> str | None:
    objs = [f for f in (_finding_from_pair_dict(p) for p in pairs) if f is not None]
    return summarize_clone_drift(objs)


def _merge_with_undelivered_drift(
    store: CodeAnalysisStore,
    owner_user_id: str,
    project: str,
    *,
    new_findings: Sequence[CloneDriftFinding],
    changed_norm: set[str],
    removed_norm: set[str],
    case_sensitive: bool,
) -> list[dict[str, Any]]:
    """Preserve still-unresolved pairs from an undelivered drift notice when new pairs
    arrive before delivery so cooldown-recorded alerts are never silently overwritten."""
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    state = store.get_state(owner_user_id, project, kind=KIND_CLONE_DRIFT)
    if state is not None and state.version > state.delivered_version and state.summary:
        prior = state.summary.get("pairs")
        if isinstance(prior, list):
            touched_or_removed = changed_norm | removed_norm
            for item in prior:
                if not isinstance(item, dict):
                    continue
                ed = _norm_key(str(item.get("edited_path") or ""), case_sensitive=case_sensitive)
                sib = _norm_key(str(item.get("sibling_path") or ""), case_sensitive=case_sensitive)
                if not ed or not sib:
                    continue
                if sib not in touched_or_removed and ed not in removed_norm:
                    merged[(ed, sib)] = dict(item)
    for f in new_findings:
        ed = _norm_key(f.edited_path, case_sensitive=case_sensitive)
        sib = _norm_key(f.sibling_path, case_sensitive=case_sensitive)
        if ed and sib:
            merged[(ed, sib)] = f.to_json()
    return list(merged.values())


def _maybe_invalidate_previous_drift(
    store: CodeAnalysisStore,
    owner_user_id: str,
    project: str,
    *,
    changed_norm: set[str],
    removed_norm: set[str],
    case_sensitive: bool,
    now: datetime,
) -> bool:
    """Retire resolved pairs from an undelivered drift notice.

    When all pending siblings were updated/removed, invalidate the notice completely.
    When only a subset caught up (sequential commits), prune the resolved pairs in-place
    (re-rendering ``text`` WITHOUT bumping ``version``) so the final sibling catch-up
    cleanly retires the whole notice.
    """
    state = store.get_state(owner_user_id, project, kind=KIND_CLONE_DRIFT)
    if state is None or state.version <= state.delivered_version or not state.summary:
        return False
    pairs = state.summary.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        return False
    touched_or_removed = changed_norm | removed_norm
    remaining = []
    for item in pairs:
        if not isinstance(item, dict):
            continue
        ed = _norm_key(str(item.get("edited_path") or ""), case_sensitive=case_sensitive)
        sib = _norm_key(str(item.get("sibling_path") or ""), case_sensitive=case_sensitive)
        if sib not in touched_or_removed and ed not in removed_norm:
            remaining.append(item)
    if not remaining:
        return store.invalidate_undelivered(
            owner_user_id, project, KIND_CLONE_DRIFT,
            reason="sibling_updated", expected_version=state.version,
        )
    if len(remaining) < len(pairs):
        updated = dict(state.summary)
        updated["pairs"] = remaining
        updated["count"] = len(remaining)
        updated["text"] = _summarize_clone_drift_dicts(remaining)
        store.update_undelivered_in_place(
            owner_user_id, project, KIND_CLONE_DRIFT, updated,
            expected_version=state.version,
        )
    return False
