"""Compact-quantization papers index on the separate compact Qdrant instance.

`trial` copies a sample of `papers` dense vectors (read-only on production) into
test-private collections on the compact instance, one per quantization variant, and
measures what a production switch would cost and lose:

* HNSW build throughput (a quantization change discards the old graph, so a switch
  means rebuilding every segment);
* Recall@10 / Recall@100 of the quantized search against exact float search, with the
  rescore settings the backend could use;
* hot search latency and the size of the quantized copy that has to stay in RAM.

Point ids are hash-derived, so scrolling in id order samples the corpus uniformly.
Held-out sample vectors serve as queries (document-to-document), which the report
states rather than hides.

`copy` builds the full compact `papers` collection on the compact instance: same
points, payload, dense and sparse vectors as production, but a pinned compact
quantization and payload indexes on disk, so the instance can run without a
low-memory mode. Production is only scrolled. The copy is resumable from a
checkpoint, can run as several disjoint id ranges, and indexes as it goes so
memory stays bounded.
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import random
import shutil
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import urlparse

import numpy as np

os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
os.environ["no_proxy"] = "localhost,127.0.0.1,::1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient, models  # noqa: E402

from core.storage.papers_payload import PAPER_PROFILE_KEYS  # noqa: E402
from core.storage.qdrant_operations import retry_qdrant_operation  # noqa: E402
from core.storage.qdrant_store import sparse_dict_to_qdrant  # noqa: E402
from pipeline.paper_crawler.runtime_files import write_text_atomic  # noqa: E402
from scripts.qdrant_trial_watchdog import read_cgroup_memory_stat  # noqa: E402

SOURCE_COLLECTION = "papers"
PRODUCTION_PORTS = (16333, 16334)
# Production's own indexing threshold, restored once the copy is complete.
PRODUCTION_INDEXING_THRESHOLD_KB = 20000
# Explicit 4 GB cap (KB) matching production `papers` (`max_segment_size=4000000`),
# preventing Qdrant's implicit ~500 MB segment limit from splitting float32 into 3 segments
# while smaller datatypes merge into 1 segment (Opus Q1).
DEFAULT_MAX_SEGMENT_SIZE_KB = 4_000_000
_INTEGER_FIELDS = {"year", "level"}
TRIAL_PREFIX = "quantization_trial_"
# Kilobytes of vectors, not points: 1000 KB (~250 1024-d vectors) makes every trial
# segment get an HNSW graph, including smoke-sized samples.
INDEXING_THRESHOLD_KB = 1000


def _variants() -> dict[str, models.QuantizationConfig]:
    return {
        "int8": models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(
            type=models.ScalarType.INT8, quantile=0.99, always_ram=True)),
        "turbo_bits2": models.TurboQuantization(turbo=models.TurboQuantQuantizationConfig(
            bits=models.TurboQuantBitSize.BITS2, always_ram=True)),
        "turbo_bits1_5": models.TurboQuantization(turbo=models.TurboQuantQuantizationConfig(
            bits=models.TurboQuantBitSize.BITS1_5, always_ram=True)),
        "binary_two_bits": models.BinaryQuantization(binary=models.BinaryQuantizationConfig(
            always_ram=True, encoding=models.BinaryQuantizationEncoding.TWO_BITS,
            query_encoding=models.BinaryQuantizationQueryEncoding.SCALAR8BITS)),
    }


@dataclass(frozen=True)
class TrialSpec:
    datatype: models.Datatype
    quantization: models.QuantizationConfig | None


def _turbo_pinned(bits: models.TurboQuantBitSize) -> models.TurboQuantization:
    return models.TurboQuantization(turbo=models.TurboQuantQuantizationConfig(
        bits=bits, always_ram=True))


TRIAL_VARIANT_NAMES: tuple[str, ...] = (
    "f32_bits2",
    "f32_bits1",
    "f16_bits1",
    "turbo8_bits1",
    "turbo8_bits1_5",
    "turbo4_bits1",
    "turbo4_bits1_5",
)


def trial_variants() -> dict[str, TrialSpec]:
    """Full Opus R3 Stage-1 matrix: decouples bits1 from primary datatype (float32/float16/turbo8/turbo4)."""
    return {
        "f32_bits2": TrialSpec(models.Datatype.FLOAT32, _turbo_pinned(models.TurboQuantBitSize.BITS2)),
        "f32_bits1": TrialSpec(models.Datatype.FLOAT32, _turbo_pinned(models.TurboQuantBitSize.BITS1)),
        "f16_bits1": TrialSpec(models.Datatype.FLOAT16, _turbo_pinned(models.TurboQuantBitSize.BITS1)),
        "turbo8_bits1": TrialSpec(models.Datatype.TURBO8, _turbo_pinned(models.TurboQuantBitSize.BITS1)),
        "turbo8_bits1_5": TrialSpec(models.Datatype.TURBO8, _turbo_pinned(models.TurboQuantBitSize.BITS1_5)),
        "turbo4_bits1": TrialSpec(models.Datatype.TURBO4, _turbo_pinned(models.TurboQuantBitSize.BITS1)),
        "turbo4_bits1_5": TrialSpec(models.Datatype.TURBO4, _turbo_pinned(models.TurboQuantBitSize.BITS1_5)),
    }


# Query-time settings worth comparing: production default (rescore follows the
# quantization's default), no rescore (no original-vector reads at all), and 2x
# oversampling for the low-bit variants.
SEARCH_SETTINGS = {
    "default": None,
    "no_rescore": models.QuantizationSearchParams(rescore=False),
    "rescore_oversample2": models.QuantizationSearchParams(rescore=True, oversampling=2.0),
}

TRIAL_SEARCH_SETTINGS = {
    "no_rescore": models.QuantizationSearchParams(rescore=False),
    "rescore_os2": models.QuantizationSearchParams(rescore=True, oversampling=2.0),
    "rescore_os3": models.QuantizationSearchParams(rescore=True, oversampling=3.0),
    "rescore_os4": models.QuantizationSearchParams(rescore=True, oversampling=4.0),
}


# This script's own budget is six attempts (the shared default is five); only the
# attempt count differs from the shared policy.
RETRY_ATTEMPTS = 6


def scroll_dense(source: QdrantClient, count: int, batch: int, *,
                 collection_name: str = SOURCE_COLLECTION):
    """Yield pages of (id, dense vector) from production, in id order, read-only."""
    seen = 0
    offset = None
    while seen < count:
        page, offset = retry_qdrant_operation(f"scroll {collection_name}", lambda: source.scroll(
            collection_name, limit=min(batch, count - seen), offset=offset,
            with_payload=False, with_vectors=["dense"]), max_attempts=RETRY_ATTEMPTS)
        points = [(p.id, p.vector["dense"]) for p in page if p.vector and "dense" in p.vector]
        seen += len(points)
        yield points
        if offset is None:
            return


def create_trial_collection(target: QdrantClient, name: str,
                            quantization: models.QuantizationConfig, indexing_threads: int):
    # Test-private name: drop-then-create unconditionally.
    target.delete_collection(name)
    target.create_collection(
        collection_name=name,
        vectors_config={"dense": models.VectorParams(
            size=1024, distance=models.Distance.COSINE, on_disk=True,
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100, on_disk=False,
                                              max_indexing_threads=indexing_threads))},
        quantization_config=quantization,
        # One segment of sample size is close to a production papers segment
        # (~360K points), so the measured build rate extrapolates per segment.
        optimizers_config=models.OptimizersConfigDiff(
            default_segment_number=1, indexing_threshold=0, max_optimization_threads=1),
    )


def upload(target: QdrantClient, name: str, points):
    structs = [models.PointStruct(id=pid, vector={"dense": vec}) for pid, vec in points]
    retry_qdrant_operation(f"upsert {name}",
                           lambda: target.upsert(name, points=structs, wait=True),
                           max_attempts=RETRY_ATTEMPTS)


def build_index(target: QdrantClient, name: str, expected: int, poll: float = 5.0) -> float:
    started = time.monotonic()
    target.update_collection(name, optimizers_config=models.OptimizersConfigDiff(
        indexing_threshold=INDEXING_THRESHOLD_KB))
    while True:
        time.sleep(poll)
        info = retry_qdrant_operation(f"status {name}", lambda: target.get_collection(name),
                                      max_attempts=RETRY_ATTEMPTS)
        indexed = info.indexed_vectors_count or 0
        if info.status == models.CollectionStatus.GREEN and indexed >= expected:
            return time.monotonic() - started


def exact_neighbours(target: QdrantClient, name: str, queries, limit: int) -> list[list[int]]:
    exact = models.SearchParams(exact=True, quantization=models.QuantizationSearchParams(ignore=True))
    return [[p.id for p in target.query_points(name, query=vec, using="dense", limit=limit,
                                               search_params=exact).points]
            for _, vec in queries]


def evaluate(target: QdrantClient, name: str, queries, truth, limit: int) -> dict:
    results = {}
    for label, quantization in SEARCH_SETTINGS.items():
        params = models.SearchParams(quantization=quantization) if quantization else None
        r10, r100, latency = [], [], []
        for (_, vec), expected in zip(queries, truth):
            started = time.perf_counter()
            got = [p.id for p in target.query_points(name, query=vec, using="dense", limit=limit,
                                                     search_params=params).points]
            latency.append(time.perf_counter() - started)
            r10.append(len(set(got[:10]) & set(expected[:10])) / 10)
            r100.append(len(set(got) & set(expected)) / len(expected))
        latency.sort()
        results[label] = {
            "recall@10": round(statistics.fmean(r10), 4),
            "recall@100": round(statistics.fmean(r100), 4),
            "latency_p50_ms": round(latency[len(latency) // 2] * 1000, 1),
            "latency_p95_ms": round(latency[int(len(latency) * 0.95)] * 1000, 1),
        }
    return results


def quantized_bytes(storage_path: Path, name: str) -> int:
    root = storage_path / "collections" / name
    return sum(f.stat().st_size for f in root.rglob("quantized*") if f.is_file())


def collection_disk_breakdown(storage_path: Path, name: str) -> dict[str, int]:
    """Full directory disk usage + per-component breakdown (Opus A9/R7, Neon P2 #1)."""
    root = storage_path / "collections" / name
    total = quantized = dense_vec = hnsw = sparse = payload = id_tracker = wal = 0
    if not root.exists():
        return {"total_bytes": 0, "quantized_bytes": 0, "vectors_bytes": 0,
                "hnsw_bytes": 0, "sparse_bytes": 0, "payload_bytes": 0,
                "id_tracker_bytes": 0, "wal_bytes": 0}
    for f in root.rglob("*"):
        if not f.is_file():
            continue
        sz = f.stat().st_size
        total += sz
        rel = f.relative_to(root).as_posix().lower()
        fname = f.name.lower()
        if "/wal/" in f"/{rel}":
            wal += sz
        elif "id_tracker" in rel or "id_tracker" in fname:
            id_tracker += sz
        elif "quantized" in fname or "quantized" in rel:
            quantized += sz
        elif "sparse" in rel:
            sparse += sz
        elif "hnsw" in fname or "graph" in fname or "links" in fname:
            hnsw += sz
        elif "payload" in rel:
            payload += sz
        elif "vector_storage" in rel or "chunk_" in fname:
            dense_vec += sz
    return {
        "total_bytes": total,
        "quantized_bytes": quantized,
        "vectors_bytes": dense_vec,
        "hnsw_bytes": hnsw,
        "sparse_bytes": sparse,
        "payload_bytes": payload,
        "id_tracker_bytes": id_tracker,
        "wal_bytes": wal,
    }


class ExactTopKTracker:
    """Streaming exact cosine top-K ground truth computed client-side during scroll (Opus C4 #2)."""

    def __init__(self, query_vectors: Sequence[Sequence[float]], limit: int = 100):
        arr = np.asarray(query_vectors, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("query_vectors must be a non-empty 2D sequence")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        self._queries = np.divide(arr, norms, out=np.zeros_like(arr), where=norms > 0.0)
        self.limit = int(limit)
        self._heaps: list[list[tuple[float, int]]] = [[] for _ in range(arr.shape[0])]

    def update(self, point_ids: Sequence[int], vectors: Sequence[Sequence[float]]) -> None:
        if not point_ids:
            return
        mat = np.asarray(vectors, dtype=np.float64)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        unit = np.divide(mat, norms, out=np.zeros_like(mat), where=norms > 0.0)
        scores = self._queries @ unit.T  # (Q, B)
        k = min(self.limit, scores.shape[1])
        for qi, heap in enumerate(self._heaps):
            row = scores[qi]
            if scores.shape[1] > k:
                idx = np.argpartition(row, -k)[-k:]
            else:
                idx = range(scores.shape[1])
            for j in idx:
                # Store -pid so min-heap evicts larger pid first on exact score ties,
                # matching top_k_ids() ordering (-score, pid).
                item = (float(row[j]), -int(point_ids[j]))
                if len(heap) < self.limit:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)

    def top_k_ids(self) -> list[list[int]]:
        return [
            [-neg_pid for _, neg_pid in sorted(heap, key=lambda x: (-x[0], -x[1]))]
            for heap in self._heaps
        ]


class ExactSparseTopKTracker:
    """Streaming exact sparse dot-product top-K computed client-side during scroll (Opus A').

    Production `papers`/`arxiv` sparse vectors have no IDF modifier, so Qdrant's sparse
    score is the raw dot product over shared non-zero tokens. Computing sparse top-K
    in-flight lets `base_f32` stay dense-only, eliminating the ~1.85 KB/pt heap-resident
    sparse inverted index during `segments=1` segment merges.
    """

    def __init__(self, query_sparse: Sequence[dict[str, float] | dict[int, float]], limit: int = 100):
        self.limit = int(limit)
        self._postings: dict[int, list[tuple[int, float]]] = {}
        for qi, qmap in enumerate(query_sparse):
            if not qmap:
                continue
            for tok, weight in qmap.items():
                w = float(weight)
                if w == 0.0:
                    continue
                self._postings.setdefault(int(tok), []).append((qi, w))
        self._heaps: list[list[tuple[float, int]]] = [[] for _ in range(len(query_sparse))]

    def update(self, point_ids: Sequence[int], sparse_vectors: Sequence[Any]) -> None:
        postings = self._postings
        if not point_ids or not postings:
            return
        heaps = self._heaps
        limit = self.limit
        for pid, svec in zip(point_ids, sparse_vectors):
            if svec is None:
                continue
            if isinstance(svec, dict):
                pairs = svec.items()
            else:
                pairs = zip(svec.indices, svec.values)
            acc: dict[int, float] = {}
            for tok, dval in pairs:
                dv = float(dval)
                if dv == 0.0:
                    continue
                plist = postings.get(int(tok))
                if not plist:
                    continue
                for qi, qv in plist:
                    acc[qi] = acc.get(qi, 0.0) + dv * qv
            if not acc:
                continue
            neg_pid = -int(pid)
            for qi, score in acc.items():
                if score == 0.0:
                    continue
                item = (float(score), neg_pid)
                heap = heaps[qi]
                if len(heap) < limit:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)

    def top_k_scored(self) -> list[list[tuple[int, float]]]:
        return [
            [(-neg_pid, score) for score, neg_pid in sorted(heap, key=lambda x: (-x[0], -x[1]))]
            for heap in self._heaps
        ]

    def top_k_ids(self) -> list[list[int]]:
        return [
            [-neg_pid for _, neg_pid in sorted(heap, key=lambda x: (-x[0], -x[1]))]
            for heap in self._heaps
        ]


def rrf_scores(ranked_lists: Sequence[Sequence[int]], *, k: int = 2) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank_1, pid in enumerate(ranked, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (rank_1 + k - 1)
    return scores


def rrf_fuse(ranked_lists: Sequence[Sequence[int]], *, k: int = 2, limit: int = 100) -> list[int]:
    """Client-side Reciprocal Rank Fusion matching Qdrant Fusion.RRF (k=2, 1-indexed rank)."""
    scores = rrf_scores(ranked_lists, k=k)
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [pid for pid, _ in ordered[:limit]]


def rrf_lists_score_equivalent(
    client_ids: Sequence[int],
    server_ids: Sequence[int],
    scores: dict[int, float],
    *,
    tol: float = 1e-6,
) -> bool:
    """True when client and server returned identical RRF score sequences (tie-order tolerant)."""
    if len(client_ids) != len(server_ids):
        return False
    for c_id, s_id in zip(client_ids, server_ids):
        if s_id not in scores or abs(scores[c_id] - scores[s_id]) > tol:
            return False
    return True


def paired_bootstrap_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    ci_floor: float = -0.005,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for mean(candidate - baseline) per Opus R5."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("baseline and candidate must be non-empty and equal length")
    diffs = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    point_diff = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(means, [2.5, 97.5])
    return {
        "point_diff": round(point_diff, 5),
        "ci95_low": round(float(ci_low), 5),
        "ci95_high": round(float(ci_high), 5),
        "passed": bool(point_diff >= 0.0 and float(ci_low) >= ci_floor),
        "ci_floor": ci_floor,
    }


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(va @ vb / denom) if denom > 0 else 0.0


def summarize_cosines(cosines: Sequence[float]) -> dict[str, Any]:
    if not cosines:
        return {"count": 0, "min": None, "p0_1": None, "p1": None, "mean": None,
                "pass_0999": 0, "pass_0990": 0}
    arr = np.asarray(cosines, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 6),
        "p0_1": round(float(np.percentile(arr, 0.1)), 6),
        "p1": round(float(np.percentile(arr, 1.0)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "pass_0999": int(np.sum(arr >= 0.999)),
        "pass_0990": int(np.sum(arr >= 0.990)),
    }


def drop_collection_vector_cache(storage_path: Path, name: str) -> int:
    """Call posix_fadvise(DONTNEED) ONLY on files of collection `name` (Opus R6, never drop_caches)."""
    root = storage_path / "collections" / name
    if not root.exists() or not hasattr(os, "posix_fadvise"):
        return 0
    advised = 0
    for f in root.rglob("*"):
        if not f.is_file():
            continue
        try:
            fd = os.open(str(f), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                advised += 1
            finally:
                os.close(fd)
        except OSError:
            continue
    return advised


def read_proc_io_read_bytes(pid: int) -> Optional[int]:
    try:
        for line in Path(f"/proc/{pid}/io").read_text(encoding="utf-8").splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def check_io_uring_fds(pid: int) -> int:
    """Count open io_uring file descriptors for Qdrant PID (Opus C8)."""
    fd_dir = Path(f"/proc/{pid}/fd")
    if not fd_dir.exists():
        return 0
    count = 0
    for entry in fd_dir.iterdir():
        try:
            if "io_uring" in os.readlink(entry):
                count += 1
        except OSError:
            continue
    return count


def _on_disk_quantized_bits(storage_path: Path, name: str) -> list[Optional[str]]:
    """Read `quantization_config.turbo.bits` from every segment's quantized.config.json."""
    root = storage_path / "collections" / name
    if not root.exists():
        return []
    found: list[Optional[str]] = []
    for cfg_path in root.rglob("quantized.config.json"):
        try:
            doc = json.loads(cfg_path.read_text(encoding="utf-8"))
            turbo = (doc.get("quantization_config") or {}).get("turbo") or {}
            found.append(turbo.get("bits"))
        except (OSError, ValueError):
            found.append(None)
    return found


def inspect_segment_layout(
    target_url: str,
    collection: str,
    *,
    storage_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Return per-segment `{points, indexed, type}` from Qdrant telemetry (details_level=4),
    falling back to on-disk segment metadata if telemetry does not expose local segments."""
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{target_url.rstrip('/')}/telemetry?details_level=4", timeout=15) as resp:
            doc = json.load(resp)
        cols = ((doc.get("result") or {}).get("collections") or {}).get("collections") or []
        for col in cols:
            if col.get("id") != collection:
                continue
            layout: list[dict[str, Any]] = []
            for shard in col.get("shards") or []:
                local = shard.get("local") or {}
                for seg in local.get("segments") or []:
                    info = seg.get("info") or {}
                    vdata = (info.get("vector_data") or {}).get("dense") or {}
                    indexed = vdata.get("num_indexed_vectors", info.get("num_indexed_vectors", 0))
                    layout.append({
                        "points": int(info.get("num_points") or 0),
                        "indexed": int(indexed or 0),
                        "type": str(info.get("segment_type") or "unknown"),
                    })
            if layout:
                return layout
    except Exception:
        pass

    if storage_path is not None:
        seg_root = storage_path / "collections" / collection / "0" / "segments"
        try:
            if seg_root.exists():
                fallback: list[dict[str, Any]] = []
                for seg_dir in sorted(p for p in seg_root.iterdir() if p.is_dir()):
                    total_sz = 0
                    has_hnsw = False
                    for f in seg_dir.rglob("*"):
                        if not f.is_file():
                            continue
                        total_sz += f.stat().st_size
                        fl = f.name.lower()
                        if "hnsw" in fl or "graph" in fl:
                            has_hnsw = True
                    fallback.append({
                        "points": -1 if total_sz > 200_000 else 0,
                        "indexed": -1 if has_hnsw else 0,
                        "type": "disk_fallback_indexed" if has_hnsw else "disk_fallback_empty",
                        "disk_bytes": total_sz,
                    })
                return fallback
        except OSError:
            # Qdrant may delete/rename segment directories mid-merge; let caller retry.
            return []
    return []


def verify_segment_layout(
    target_url: str,
    collection: str,
    expected_points: int,
    *,
    expected_non_empty: int = 1,
    storage_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Enforce apples-to-apples segment layout across variants (Opus Q1 #2-#3).

    Ignores empty appendable segments (points == 0) left behind by Qdrant optimizers.
    Raises RuntimeError on any mismatch so confounded multi-segment runs never silently pass.
    """
    layout = inspect_segment_layout(target_url, collection, storage_path=storage_path)
    if not layout:
        raise RuntimeError(f"could not inspect segment layout for {collection!r} from {target_url}")
    if any(s["points"] < 0 for s in layout):
        non_empty = [s for s in layout if s["points"] != 0]
        if len(non_empty) != expected_non_empty or not all(s["indexed"] != 0 for s in non_empty):
            raise RuntimeError(
                f"segment layout mismatch on {collection!r} (disk fallback): "
                f"expected {expected_non_empty} indexed non-empty segment(s), got {layout}"
            )
        return layout
    non_empty = [s for s in layout if s["points"] > 0]
    total_pts = sum(s["points"] for s in non_empty)
    total_idx = sum(s["indexed"] for s in non_empty)
    all_indexed = all(s["indexed"] == s["points"] for s in non_empty)
    if (
        len(non_empty) != expected_non_empty
        or total_pts != expected_points
        or total_idx != expected_points
        or not all_indexed
        or (expected_non_empty == 1 and (non_empty[0]["points"] != expected_points
                                         or non_empty[0]["indexed"] != expected_points))
    ):
        raise RuntimeError(
            f"segment layout mismatch on {collection!r}: expected {expected_non_empty} non-empty "
            f"segment(s) with total points=indexed={expected_points}, got {layout}"
        )
    return layout


def wait_collection_green(
    target: QdrantClient,
    name: str,
    expected: int,
    *,
    poll: float = 2.0,
    settle_s: float = 2.0,
    timeout_s: float = 1800.0,
    storage_path: Optional[Path] = None,
    expected_turbo_bits: Optional[str] = None,
    target_url: Optional[str] = None,
    expected_non_empty_segments: Optional[int] = None,
) -> float:
    started = time.monotonic()
    if settle_s > 0:
        time.sleep(settle_s)
    while True:
        info = retry_qdrant_operation(f"status {name}", lambda: target.get_collection(name),
                                      max_attempts=RETRY_ATTEMPTS)
        indexed = info.indexed_vectors_count or 0
        opt_ok = (info.optimizer_status == models.OptimizersStatusOneOf.OK
                  or str(info.optimizer_status).lower() == "ok")
        bits_ok = True
        if expected_turbo_bits and storage_path is not None:
            disk_bits = _on_disk_quantized_bits(storage_path, name)
            bits_ok = bool(disk_bits) and all(b == expected_turbo_bits for b in disk_bits)
        segs_ok = True
        if expected_non_empty_segments is not None and target_url:
            layout = inspect_segment_layout(target_url, name, storage_path=storage_path)
            non_empty = [s for s in layout if s["points"] != 0]
            segs_ok = (
                bool(layout)
                and len(non_empty) == expected_non_empty_segments
                and all((s["indexed"] != 0 if s["points"] < 0 else s["indexed"] == s["points"])
                        for s in non_empty)
            )
        if info.status == models.CollectionStatus.GREEN and opt_ok and indexed >= expected and bits_ok and segs_ok:
            return time.monotonic() - started
        if time.monotonic() - started > timeout_s:
            raise TimeoutError(
                f"collection {name!r} did not reach GREEN+indexed>={expected} "
                f"(status={info.status}, opt={info.optimizer_status}, indexed={indexed}, "
                f"bits_ok={bits_ok}, segs_ok={segs_ok}) within {timeout_s:.0f}s"
            )
        time.sleep(poll)


def embed_queries(embed_url: str, texts: list[str], batch: int = 16, *, include_sparse: bool = False):
    """Dense (and optional sparse) query vectors from the backend's shared BGE-M3 (POST /api/embed)."""
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    dense_vecs: list[list[float]] = []
    sparse_vecs: list[dict[str, float]] = []
    for start in range(0, len(texts), batch):
        payload: dict[str, Any] = {"texts": texts[start:start + batch]}
        if include_sparse:
            payload["include_sparse"] = True
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(embed_url, data=body, method="POST",
                                         headers={"Content-Type": "application/json"})
        with opener.open(request, timeout=300) as response:
            res = json.load(response)
            dense_vecs.extend(res["dense"])
            if include_sparse:
                raw_sparse = res.get("sparse")
                if raw_sparse is None or len(raw_sparse) != len(res["dense"]):
                    raise RuntimeError(
                        f"/api/embed did not return sparse vectors despite include_sparse=True "
                        f"(got {type(raw_sparse).__name__})"
                    )
                sparse_vecs.extend(raw_sparse)
    if include_sparse:
        return dense_vecs, sparse_vecs
    return dense_vecs


def trial(args) -> dict:
    source = _client(args.source_url, args.source_grpc_port)
    target = _client(args.target_url, args.target_grpc_port)
    variants ={v: q for v, q in _variants().items() if not args.variants or v in args.variants}
    for variant, quantization in variants.items():
        create_trial_collection(target, TRIAL_PREFIX + variant, quantization,
                                args.indexing_threads)

    # Real query text, when given, replaces held-out chunk vectors as the queries.
    queries: list[tuple[int, list[float]]] = []
    query_kind = "held-out papers chunk vectors (document-to-document)"
    if args.query_file:
        texts = json.loads(Path(args.query_file).read_text(encoding="utf-8"))
        queries = list(enumerate(embed_queries(args.embed_url, texts)))
        query_kind = f"real search_papers query text ({len(texts)}) embedded by the backend"
    held_out = 0 if args.query_file else args.queries

    # The first ids are held out as queries; every later page is streamed into all
    # variant collections at once, so the sample never sits in host memory.
    started = time.monotonic()
    corpus = 0
    for page in scroll_dense(source, held_out + args.sample, args.batch):
        if len(queries) < held_out:
            take = held_out - len(queries)
            queries.extend(page[:take])
            page = page[take:]
        if page:
            for variant in variants:
                upload(target, TRIAL_PREFIX + variant, page)
            corpus += len(page)
            if corpus % (args.batch * 100) < len(page):
                print(f"[sample] {corpus}/{args.sample}", flush=True)
    report = {"sample_points": corpus, "queries": len(queries), "query_kind": query_kind,
              "copy_seconds": round(time.monotonic() - started, 1), "variants": {}}
    print(f"[sample] {corpus} corpus + {len(queries)} queries in "
          f"{report['copy_seconds']}s", flush=True)

    truth = None
    # Built one at a time so each build time is measured without the others.
    for variant in variants:
        name = TRIAL_PREFIX + variant
        build_s = build_index(target, name, corpus)
        if truth is None:
            truth = exact_neighbours(target, name, queries, args.limit)
        entry = {
            "hnsw_build_seconds": round(build_s, 1),
            "build_points_per_second": round(corpus / build_s, 1),
            "quantized_bytes": quantized_bytes(Path(args.target_storage), name),
            "search": evaluate(target, name, queries, truth, args.limit),
        }
        entry["quantized_bytes_per_point"] = round(entry["quantized_bytes"] / corpus, 1)
        report["variants"][variant] = entry
        print(json.dumps({variant: entry}, ensure_ascii=False), flush=True)
    return report


def _payload_index_schema(field: str):
    # Persisted on disk: the compact instance runs without a low-memory mode, so an
    # in-RAM payload index (~7.5 GiB for papers) would be loaded onto the heap.
    if field in _INTEGER_FIELDS:
        return models.IntegerIndexParams(type=models.IntegerIndexType.INTEGER,
                                         lookup=True, range=True, on_disk=True)
    return models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, on_disk=True)


PAYLOAD_INDEX_FIELDS = sorted(PAPER_PROFILE_KEYS - {"content"})


def create_compact_papers(target: QdrantClient, name: str,
                          quantization: models.QuantizationConfig, indexing_threads: int):
    """Create the compact collection, failing if it already exists (resume instead)."""
    if target.collection_exists(name):
        raise SystemExit(f"collection {name!r} already exists on the target; "
                         f"resume with the same --state file instead of recreating")
    target.create_collection(
        collection_name=name,
        vectors_config={"dense": models.VectorParams(
            size=1024, distance=models.Distance.COSINE, on_disk=True,
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100, on_disk=False,
                                              max_indexing_threads=indexing_threads))},
        sparse_vectors_config={"sparse": models.SparseVectorParams(
            index=models.SparseIndexParams(on_disk=True))},
        on_disk_payload=True,
        quantization_config=quantization,
        # Indexing stays ON during the copy. Unoptimized (appendable) segments keep
        # their sparse inverted index and payload indexes on the heap: with indexing
        # off, 3.78M copied points already held 7 GiB of anon memory on .88 and
        # systemd-oomd killed the instance (2026-10-14). Optimized segments are on
        # disk + pinned quantization, so memory stays bounded while the copy runs.
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=PRODUCTION_INDEXING_THRESHOLD_KB, max_optimization_threads=1),
    )
    for field in PAYLOAD_INDEX_FIELDS:
        retry_qdrant_operation(f"payload index {field}", lambda: target.create_payload_index(
            name, field_name=field, field_schema=_payload_index_schema(field), wait=True),
            max_attempts=RETRY_ATTEMPTS)


def _load_state(path: Path, start_id: int | None = None) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"offset": start_id, "copied": 0, "done": False}


def _save_state(path: Path, state: dict):
    write_text_atomic(path, json.dumps(state))


def copy_points(source: QdrantClient, source_name: str, target: QdrantClient, target_name: str,
                *, state_path: Path, batch: int, limit: int | None = None,
                start_id: int | None = None, end_id: int | None = None,
                disk_path: Path | None = None, min_free_bytes: int = 0,
                before_batch: Optional[Any] = None,
                on_page: Optional[Any] = None) -> dict:
    """Copy every point (payload + all named vectors) with start_id <= id < end_id in
    id order, checkpointing the scroll offset after each confirmed write. Upserts
    are idempotent, so a crash between write and checkpoint only repeats one page.
    Disjoint id ranges let several copies run in parallel; the scroll is
    latency-bound (read, then a confirmed write), not CPU-bound."""
    state = _load_state(state_path, start_id)
    started = time.monotonic()
    copied_this_run = 0
    while not state["done"]:
        if limit is not None and copied_this_run >= limit:
            break
        if before_batch is not None:
            before_batch()
        # The copy grows to ~150 GB on a disk shared with other users' data; stop
        # (resumably) before it eats the last of the free space.
        if disk_path is not None and shutil.disk_usage(disk_path).free < min_free_bytes:
            state["stopped"] = "low disk"
            print(f"[copy] stopped: free space on {disk_path} below "
                  f"{min_free_bytes / 2**30:.0f} GiB; resume with the same --state", flush=True)
            break
        state.pop("stopped", None)
        page, next_offset = retry_qdrant_operation(f"scroll {source_name}", lambda: source.scroll(
            source_name, limit=batch, offset=state["offset"], with_payload=True,
            with_vectors=True), max_attempts=RETRY_ATTEMPTS)
        if end_id is not None and any(p.id >= end_id for p in page):
            page = [p for p in page if p.id < end_id]
            next_offset = None
        if page:
            structs = [models.PointStruct(id=p.id, vector=p.vector, payload=p.payload)
                       for p in page]
            retry_qdrant_operation(f"upsert {target_name}",
                                   lambda: target.upsert(target_name, points=structs, wait=True),
                                   max_attempts=RETRY_ATTEMPTS)
            # Invoke sidecar hook only AFTER upsert is confirmed (Neon P1 #7).
            if on_page is not None:
                on_page(page)
        state["copied"] += len(page)
        copied_this_run += len(page)
        state["offset"] = next_offset
        state["done"] = next_offset is None
        _save_state(state_path, state)
        if copied_this_run and copied_this_run % (batch * 200) < len(page):
            rate = copied_this_run / (time.monotonic() - started)
            print(f"[copy] {state['copied']} points, {rate:.0f} pts/s this run", flush=True)
    return state


def _client(url: str, grpc_port: int | None) -> QdrantClient:
    if grpc_port:
        return QdrantClient(url=url, grpc_port=grpc_port, prefer_grpc=True, timeout=300)
    return QdrantClient(url=url, timeout=300)


def copy(args) -> dict:
    source = _client(args.source_url, args.source_grpc_port)
    target = _client(args.target_url, args.target_grpc_port)
    state_path = Path(args.state)
    if not target.collection_exists(args.collection):
        create_compact_papers(target, args.collection, _variants()[args.quantization],
                              args.indexing_threads)
    state = copy_points(source, SOURCE_COLLECTION, target, args.collection,
                        state_path=state_path, batch=args.batch, limit=args.limit,
                        start_id=args.start_id, end_id=args.end_id,
                        disk_path=Path(args.target_storage),
                        min_free_bytes=int(args.min_free_gib * 2**30))
    if state["done"]:
        source_count = source.count(SOURCE_COLLECTION, exact=True).count
        target_count = target.count(args.collection, exact=True).count
        state.update(source_count=source_count, target_count=target_count)
        print(f"[copy] complete: source={source_count} target={target_count}", flush=True)
    return state


def _create_production_like_collection(
    target: QdrantClient,
    name: str,
    spec: TrialSpec,
    *,
    indexing_threads: int = 2,
    indexing_threshold_kb: int = PRODUCTION_INDEXING_THRESHOLD_KB,
    with_sparse: bool = False,
    default_segment_number: int = 1,
    max_segment_size_kb: Optional[int] = DEFAULT_MAX_SEGMENT_SIZE_KB,
    defer_indexing: bool = False,
) -> None:
    """Create an isolated trial collection matching .88 production parameters (Opus C4 #1, R8, Q1).

    `defer_indexing=True` sets `indexing_threshold=0` during dense-only upload so all points
    land in a single appendable segment before one clean HNSW+quantization build pass.
    Forbidden when `with_sparse=True` (10-14 OOM lesson: unoptimized sparse indexes sit on heap).
    """
    if defer_indexing and with_sparse:
        raise ValueError(
            "defer_indexing=True is forbidden when with_sparse=True: unoptimized sparse "
            "inverted indexes live on the heap (~1.85 KB/pt, 2026-10-14 OOM lesson)"
        )
    target.delete_collection(name)
    opt_kwargs: dict[str, Any] = dict(
        default_segment_number=default_segment_number,
        indexing_threshold=0 if defer_indexing else indexing_threshold_kb,
        max_optimization_threads=1,
    )
    if max_segment_size_kb is not None:
        opt_kwargs["max_segment_size"] = max_segment_size_kb
    kwargs: dict[str, Any] = dict(
        collection_name=name,
        vectors_config={"dense": models.VectorParams(
            size=1024, distance=models.Distance.COSINE, on_disk=True, datatype=spec.datatype,
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100, on_disk=True,
                                              max_indexing_threads=indexing_threads))},
        on_disk_payload=True,
        quantization_config=spec.quantization,
        optimizers_config=models.OptimizersConfigDiff(**opt_kwargs),
    )
    if with_sparse:
        kwargs["sparse_vectors_config"] = {"sparse": models.SparseVectorParams(
            index=models.SparseIndexParams(on_disk=True))}
    target.create_collection(**kwargs)


def run_api_probe(target: QdrantClient, source: Optional[QdrantClient] = None, *,
                  source_name: str = SOURCE_COLLECTION, sample: int = 2000,
                  qdrant_pid: Optional[int] = None) -> dict[str, Any]:
    """Opus R1 + C8 API probe on an isolated trial Qdrant instance (2k pts)."""
    rng = random.Random(1234)
    points: list[tuple[int, list[float]]] = []
    if source is not None:
        for page in scroll_dense(source, sample, min(256, sample), collection_name=source_name):
            points.extend(page)
    else:
        for i in range(sample):
            vec = [rng.gauss(0, 1) for _ in range(1024)]
            points.append((i + 1, vec))
    points = points[:sample]
    orig_map = {pid: vec for pid, vec in points}
    out: dict[str, Any] = {"sample_points": len(points), "variants": {}}
    if qdrant_pid:
        out["io_uring_fds_before"] = check_io_uring_fds(qdrant_pid)

    probe_specs = {k: trial_variants()[k] for k in ("f16_bits1", "turbo8_bits1", "turbo4_bits1")}
    for vname, spec in probe_specs.items():
        cname = f"{TRIAL_PREFIX}probe_{vname}"
        try:
            # Low indexing_threshold_kb (10 KB) so even 300-point turbo4 (~150 KB) triggers
            # HNSW + quantization indexing in CI and smoke probes without hanging.
            _create_production_like_collection(target, cname, spec, indexing_threads=2,
                                               indexing_threshold_kb=10)
            for s in range(0, len(points), 256):
                upload(target, cname, points[s:s + 256])
            build_s = wait_collection_green(target, cname, len(points), poll=0.5, settle_s=1.0, timeout_s=120.0)
            info = target.get_collection(cname)
            dense_cfg = info.config.params.vectors["dense"]
            q_cfg = info.config.quantization_config

            # Readback fidelity vs original FP32
            check_ids = [pid for pid, _ in points[:min(200, len(points))]]
            rec = target.retrieve(cname, ids=check_ids, with_vectors=["dense"], with_payload=False)
            cosines = [_cosine(r.vector["dense"], orig_map[r.id]) for r in rec]

            # Test bits1 -> bits1_5 PATCH
            patch_quant_ok = False
            patch_quant_err = None
            try:
                target.update_collection(cname, quantization_config=_turbo_pinned(models.TurboQuantBitSize.BITS1_5))
                wait_collection_green(target, cname, len(points), poll=0.5, settle_s=1.0, timeout_s=120.0)
                patch_quant_ok = (target.get_collection(cname).config.quantization_config.turbo.bits
                                  == models.TurboQuantBitSize.BITS1_5)
            except Exception as exc:
                patch_quant_err = str(exc)[:200]

            # Test id_tracker.memory = cold PATCH & whether it triggers optimization
            id_tracker_ok = False
            id_tracker_rebuilt = None
            try:
                before_segs = target.get_collection(cname).segments_count
                target.update_collection(
                    cname,
                    collection_params=models.CollectionParamsDiff(
                        id_tracker=models.IdTrackerParams(memory=models.Memory.COLD)))
                time.sleep(1.0)
                after = target.get_collection(cname)
                id_tracker_ok = True
                id_tracker_rebuilt = (after.status != models.CollectionStatus.GREEN
                                      or after.segments_count != before_segs)
                wait_collection_green(target, cname, len(points), poll=0.5, settle_s=0.5, timeout_s=120.0)
            except Exception as exc:
                id_tracker_rebuilt = str(exc)[:200]

            # Verify exact & rescore query run without error
            qvec = points[0][1]
            exact_pts = target.query_points(
                cname, query=qvec, using="dense", limit=10,
                search_params=models.SearchParams(exact=True, quantization=models.QuantizationSearchParams(ignore=True))
            ).points
            rescore_pts = target.query_points(
                cname, query=qvec, using="dense", limit=10,
                search_params=models.SearchParams(quantization=models.QuantizationSearchParams(rescore=True, oversampling=2.0))
            ).points
            out["variants"][vname] = {
                "created_ok": True,
                "datatype_readback": str(dense_cfg.datatype),
                "quantization_readback": str(q_cfg),
                "build_seconds": round(build_s, 2),
                "readback_cosine_vs_f32": summarize_cosines(cosines),
                "patch_bits1_to_bits1_5_ok": patch_quant_ok,
                "patch_bits1_to_bits1_5_err": patch_quant_err,
                "patch_id_tracker_cold_ok": id_tracker_ok,
                "patch_id_tracker_triggered_rebuild": id_tracker_rebuilt,
                "exact_top1_id": exact_pts[0].id if exact_pts else None,
                "rescore_top1_id": rescore_pts[0].id if rescore_pts else None,
            }
        finally:
            target.delete_collection(cname)
    if qdrant_pid:
        out["io_uring_fds_after"] = check_io_uring_fds(qdrant_pid)
    return out


# Conservative char cap (~3k-4k tokens, well below BGE-M3 8192-token limit) so the
# 384 MiB trial client scope never imports transformers/torch just to load a tokenizer.
_MAX_FIDELITY_CHARS = 12000


def _filter_oversized_texts(texts: list[str]) -> set[int]:
    """Return indices likely to exceed BGE-M3 max_seq_len without importing heavy ML libs."""
    return {i for i, t in enumerate(texts) if len(t or "") > _MAX_FIDELITY_CHARS}


def _sparse_top_tokens(indices: Sequence[int], values: Sequence[float], top_n: int = 20) -> set[int]:
    if not indices:
        return set()
    order = np.argsort(-np.asarray(values, dtype=np.float64), kind="stable")[:top_n]
    return {int(indices[i]) for i in order}


def prepare_base(args) -> dict[str, Any]:
    """Opus C4 #1-#2 + A': Single-stream scroll from production into dense-only `base_f32`
    (+200 fidelity content) while computing exact dense AND sparse top-K GT in-flight."""
    source = _client(args.source_url, args.source_grpc_port)
    target = _client(args.target_url, args.target_grpc_port)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    texts = json.loads(Path(args.query_file).read_text(encoding="utf-8"))
    if args.max_queries:
        texts = texts[:args.max_queries]
    q_dense, q_sparse = embed_queries(args.embed_url, texts, include_sparse=True)
    write_text_atomic(work_dir / "queries_embedded.json", json.dumps({
        "texts": texts, "dense": q_dense, "sparse": q_sparse,
    }))

    spec = trial_variants()["f32_bits2"]
    # Dense-only base_f32 (Opus A'): production sparse has no IDF modifier, so sparse top-K
    # is tracked client-side without paying the ~1.85 KB/pt RAM sparse inverted index during
    # segments=1 merges. Note: segments=1 build rates reflect repeated single-segment merges
    # and do NOT directly extrapolate to multi-segment Stage-2 production migration.
    max_seg_kb = getattr(args, "max_segment_size_kb", DEFAULT_MAX_SEGMENT_SIZE_KB)
    _create_production_like_collection(
        target, args.collection, spec,
        indexing_threads=args.indexing_threads,
        indexing_threshold_kb=args.indexing_threshold_kb,
        with_sparse=False, default_segment_number=args.segments,
        max_segment_size_kb=max_seg_kb,
    )
    tracker = ExactTopKTracker(q_dense, limit=args.limit)
    sparse_tracker = ExactSparseTopKTracker(q_sparse, limit=args.limit)
    fidelity_points: list[dict[str, Any]] = []
    oversized_excluded_lengths: list[int] = []
    seen = 0
    offset = None
    started = time.monotonic()
    while seen < args.sample:
        lim = min(args.batch, args.sample - seen)
        need_content = len(fidelity_points) < args.fidelity_sample
        page, offset = retry_qdrant_operation(f"scroll {args.source_collection}", lambda: source.scroll(
            args.source_collection, limit=lim, offset=offset,
            with_payload=["content"] if need_content else False, with_vectors=True), max_attempts=RETRY_ATTEMPTS)
        # Filter oversized candidate texts before storing fidelity_points; exact count &
        # lengths are surfaced in prepare_base_summary.json (Opus Q3).
        cand_texts = [
            ((p.payload or {}).get("content") or "") if need_content else ""
            for p in page
        ]
        oversized = _filter_oversized_texts(cand_texts) if need_content else set()
        structs: list[models.PointStruct] = []
        ids_batch: list[int] = []
        dense_batch: list[list[float]] = []
        sparse_batch: list[Any] = []
        for idx_p, p in enumerate(page):
            if not p.vector or "dense" not in p.vector:
                continue
            dvec = p.vector["dense"]
            svec = p.vector.get("sparse")
            if len(fidelity_points) < args.fidelity_sample and idx_p in oversized:
                oversized_excluded_lengths.append(len(cand_texts[idx_p]))
            keep_content = len(fidelity_points) < args.fidelity_sample and idx_p not in oversized
            payload_out: dict[str, Any] = {}
            content_text = (p.payload or {}).get("content") if keep_content else None
            if keep_content and isinstance(content_text, str) and content_text.strip():
                payload_out["content"] = content_text
                fidelity_points.append({
                    "id": int(p.id), "content": content_text,
                    "original_dense": dvec,
                    "sparse_indices": list(svec.indices) if svec is not None else [],
                    "sparse_values": list(svec.values) if svec is not None else [],
                })
            structs.append(models.PointStruct(id=p.id, vector={"dense": dvec}, payload=payload_out or None))
            ids_batch.append(int(p.id))
            dense_batch.append(dvec)
            sparse_batch.append(svec)
        if structs:
            tracker.update(ids_batch, dense_batch)
            sparse_tracker.update(ids_batch, sparse_batch)
            retry_qdrant_operation(f"upsert {args.collection}",
                                   lambda: target.upsert(args.collection, points=structs, wait=True),
                                   max_attempts=RETRY_ATTEMPTS)
            seen += len(structs)
            if seen % (args.batch * 50) < len(structs):
                print(f"[prepare-base] {seen}/{args.sample} ({seen / max(time.monotonic() - started, 1e-6):.0f} pts/s)",
                      flush=True)
        if offset is None:
            break

    copy_s = time.monotonic() - started
    # Dense-only base_f32: Qdrant indexed_vectors_count equals `seen`.
    build_s = wait_collection_green(
        target, args.collection, seen, poll=2.0, settle_s=2.0,
        storage_path=Path(args.target_storage), expected_turbo_bits="bits2",
        target_url=args.target_url, expected_non_empty_segments=args.segments,
    )
    segment_layout = verify_segment_layout(
        args.target_url, args.collection, seen,
        expected_non_empty=args.segments, storage_path=Path(args.target_storage),
    )

    exact_dense_top = tracker.top_k_ids()
    sparse_top = sparse_tracker.top_k_ids()
    exact_hybrid_top = [
        rrf_fuse([d_ids, s_ids], k=2, limit=args.limit)
        for d_ids, s_ids in zip(exact_dense_top, sparse_top)
    ]
    write_text_atomic(work_dir / "ground_truth.json", json.dumps({
        "source_collection": args.source_collection,
        "sample_points": seen,
        "limit": args.limit,
        "exact_dense_top": exact_dense_top,
        "sparse_top": sparse_top,
        "exact_hybrid_top": exact_hybrid_top,
    }))
    # Drop any cached fresh re-embeds from a prior work_dir run (Neon P2 #4).
    (work_dir / "fidelity_fresh_embed.json").unlink(missing_ok=True)
    write_text_atomic(work_dir / "fidelity_originals.json", json.dumps(fidelity_points))

    summary = {
        "collection": args.collection,
        "source_collection": args.source_collection,
        "sample_points": seen,
        "queries": len(texts),
        "fidelity_points": len(fidelity_points),
        "fidelity_oversized_excluded": {
            "count": len(oversized_excluded_lengths),
            "char_lengths": oversized_excluded_lengths,
        },
        "copy_seconds": round(copy_s, 1),
        "copy_pts_per_s": round(seen / max(copy_s, 1e-6), 1),
        "wait_green_seconds": round(build_s, 1),
        "segment_layout": segment_layout,
        "disk": collection_disk_breakdown(Path(args.target_storage), args.collection),
    }
    write_text_atomic(work_dir / "prepare_base_summary.json", json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def copy_dense_variant(args) -> dict[str, Any]:
    """Opus C4 #5: Locally copy dense (+ 200 content) from base_f32 into one target datatype+bits1.

    Note (Opus Q3): single-segment (`segments=1`) copy/build throughput reflects repeated
    single-segment merges and does not directly extrapolate to multi-segment Stage-2 migration.
    """
    if args.collection == args.base_collection:
        raise SystemExit(f"refusing to overwrite base collection {args.base_collection!r} in place")
    target = _client(args.target_url, args.target_grpc_port)
    spec = trial_variants()[args.variant]
    max_seg_kb = getattr(args, "max_segment_size_kb", DEFAULT_MAX_SEGMENT_SIZE_KB)
    # Dense-only + on_disk=True + no payload indexes: defer indexing during upload so Qdrant
    # never seals intermediate indexed segments that MergeOptimizer leaves unmerged (Opus review).
    _create_production_like_collection(
        target, args.collection, spec,
        indexing_threads=args.indexing_threads,
        indexing_threshold_kb=args.indexing_threshold_kb,
        with_sparse=False, default_segment_number=args.segments,
        max_segment_size_kb=max_seg_kb, defer_indexing=True,
    )
    copied = 0
    offset = None
    started = time.monotonic()
    while True:
        page, offset = retry_qdrant_operation(f"scroll {args.base_collection}", lambda: target.scroll(
            args.base_collection, limit=args.batch, offset=offset,
            with_payload=["content"], with_vectors=["dense"]), max_attempts=RETRY_ATTEMPTS)
        structs = [
            models.PointStruct(id=p.id, vector={"dense": p.vector["dense"]},
                               payload=p.payload if (p.payload and p.payload.get("content")) else None)
            for p in page if p.vector and "dense" in p.vector
        ]
        if structs:
            retry_qdrant_operation(f"upsert {args.collection}",
                                   lambda: target.upsert(args.collection, points=structs, wait=True),
                                   max_attempts=RETRY_ATTEMPTS)
            copied += len(structs)
        if offset is None:
            break
    copy_s = time.monotonic() - started
    pre_info = retry_qdrant_operation(f"pre-enable status {args.collection}",
                                      lambda: target.get_collection(args.collection),
                                      max_attempts=RETRY_ATTEMPTS)
    if (pre_info.indexed_vectors_count or 0) != 0:
        raise RuntimeError(
            f"expected indexed_vectors_count==0 before enabling indexing on {args.collection!r}, "
            f"got {pre_info.indexed_vectors_count}"
        )
    pre_enable_layout = inspect_segment_layout(
        args.target_url, args.collection, storage_path=Path(args.target_storage)
    )
    target_bits = spec.quantization.turbo.bits.value if isinstance(spec.quantization, models.TurboQuantization) else None
    build_started = time.monotonic()
    retry_qdrant_operation(
        f"enable indexing {args.collection}",
        lambda: target.update_collection(
            args.collection,
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=args.indexing_threshold_kb),
        ),
        max_attempts=RETRY_ATTEMPTS,
    )
    wait_collection_green(
        target, args.collection, copied, poll=2.0, settle_s=2.0,
        storage_path=Path(args.target_storage), expected_turbo_bits=target_bits,
        target_url=args.target_url, expected_non_empty_segments=args.segments,
    )
    build_s = time.monotonic() - build_started
    segment_layout = verify_segment_layout(
        args.target_url, args.collection, copied,
        expected_non_empty=args.segments, storage_path=Path(args.target_storage),
    )
    summary = {
        "variant": args.variant,
        "collection": args.collection,
        "indexing_mode": "deferred",
        "copied_points": copied,
        "copy_seconds": round(copy_s, 1),
        "copy_pts_per_s": round(copied / max(copy_s, 1e-6), 1),
        "build_seconds": round(build_s, 1),
        "wait_green_seconds": round(build_s, 1),
        "total_seconds": round(copy_s + build_s, 1),
        "pre_enable_layout": pre_enable_layout,
        "segment_layout": segment_layout,
        "disk": collection_disk_breakdown(Path(args.target_storage), args.collection),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def patch_quant_cmd(args) -> dict[str, Any]:
    """Opus C4 #4-#5 & Q1 #4b: PATCH quantization (and optional max_segment_size_kb) and wait green."""
    target = _client(args.target_url, args.target_grpc_port)
    spec = trial_variants()[args.variant]
    info = target.get_collection(args.collection)
    expected = target.count(args.collection, exact=True).count
    has_sparse = bool(info.config.params.sparse_vectors)
    target_bits = spec.quantization.turbo.bits.value if isinstance(spec.quantization, models.TurboQuantization) else None
    expected_segs = getattr(args, "expected_segments", 1)
    max_seg_kb = getattr(args, "max_segment_size_kb", None)
    upd_kwargs: dict[str, Any] = {"quantization_config": spec.quantization}
    if max_seg_kb is not None:
        upd_kwargs["optimizers_config"] = models.OptimizersConfigDiff(max_segment_size=max_seg_kb)
    started = time.monotonic()
    target.update_collection(args.collection, **upd_kwargs)
    wait_s = wait_collection_green(
        target, args.collection, expected * (2 if has_sparse else 1), poll=2.0, settle_s=3.0,
        storage_path=Path(args.target_storage), expected_turbo_bits=target_bits,
        target_url=args.target_url, expected_non_empty_segments=expected_segs,
    )
    segment_layout = verify_segment_layout(
        args.target_url, args.collection, expected,
        expected_non_empty=expected_segs, storage_path=Path(args.target_storage),
    )
    total_s = time.monotonic() - started
    summary = {
        "variant": args.variant,
        "collection": args.collection,
        "points": expected,
        "patch_rebuild_seconds": round(total_s, 1),
        "wait_green_seconds": round(wait_s, 1),
        "segment_layout": segment_layout,
        "disk": collection_disk_breakdown(Path(args.target_storage), args.collection),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def patch_id_tracker_cmd(args) -> dict[str, Any]:
    """Opus C4 #7: PATCH id_tracker.memory (cold/cached/pinned) and report status."""
    target = _client(args.target_url, args.target_grpc_port)
    mem = models.Memory(args.memory)
    expected = target.count(args.collection, exact=True).count
    started = time.monotonic()
    target.update_collection(
        args.collection,
        collection_params=models.CollectionParamsDiff(id_tracker=models.IdTrackerParams(memory=mem)))
    wait_s = wait_collection_green(target, args.collection, expected, poll=2.0, settle_s=2.0)
    summary = {
        "collection": args.collection,
        "id_tracker_memory": mem.value,
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "wait_green_seconds": round(wait_s, 1),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def eval_variant_cmd(args) -> dict[str, Any]:
    """Opus C4 + R4-R7 + C9: evaluate hot/cold/hybrid/reembed/disk/cgroup on one collection."""
    target = _client(args.target_url, args.target_grpc_port)
    work_dir = Path(args.work_dir)
    qdata = json.loads((work_dir / "queries_embedded.json").read_text(encoding="utf-8"))
    gt = json.loads((work_dir / "ground_truth.json").read_text(encoding="utf-8"))
    q_dense: list[list[float]] = qdata["dense"]
    q_sparse: list[dict[str, float]] = qdata["sparse"]
    exact_dense_top: list[list[int]] = gt["exact_dense_top"]
    sparse_top: list[list[int]] = gt["sparse_top"]
    exact_hybrid_top: list[list[int]] = gt["exact_hybrid_top"]
    limit = int(gt["limit"])

    info = target.get_collection(args.collection)
    count = target.count(args.collection, exact=True).count
    expected_sample = int(gt["sample_points"])
    if count != expected_sample:
        raise RuntimeError(
            f"collection {args.collection!r} exact point count {count} != ground_truth sample_points {expected_sample}"
        )
    dense_cfg = info.config.params.vectors["dense"]
    expected_segs = getattr(args, "expected_segments", 1)
    segment_layout = verify_segment_layout(
        args.target_url, args.collection, count,
        expected_non_empty=expected_segs, storage_path=Path(args.target_storage),
    )

    # Untimed warmup (5 queries) so the first setting isn't penalized by cold page cache (Neon P2 #3).
    warmup_params = models.SearchParams(quantization=TRIAL_SEARCH_SETTINGS["rescore_os2"])
    for vec in q_dense[:min(5, len(q_dense))]:
        target.query_points(args.collection, query=vec, using="dense", limit=limit,
                            search_params=warmup_params, with_payload=False)

    hot_results: dict[str, Any] = {}
    per_query_r10: dict[str, list[float]] = {}
    per_query_r100: dict[str, list[float]] = {}

    for label, qparams in TRIAL_SEARCH_SETTINGS.items():
        params = models.SearchParams(quantization=qparams)
        r10_list: list[float] = []
        r100_list: list[float] = []
        hyb50_list: list[float] = []
        hyb100_list: list[float] = []
        latencies: list[float] = []
        top100_all: list[list[int]] = []
        for qi, vec in enumerate(q_dense):
            t0 = time.perf_counter()
            got = [int(p.id) for p in target.query_points(
                args.collection, query=vec, using="dense", limit=limit,
                search_params=params, with_payload=False).points]
            latencies.append(time.perf_counter() - t0)
            top100_all.append(got)
            exp = exact_dense_top[qi]
            r10_list.append(len(set(got[:10]) & set(exp[:10])) / min(10, len(exp)))
            r100_list.append(len(set(got) & set(exp)) / max(1, len(exp)))
            fused = rrf_fuse([got, sparse_top[qi]], k=2, limit=limit)
            ehyb = exact_hybrid_top[qi]
            hyb50_list.append(len(set(fused[:50]) & set(ehyb[:50])) / min(50, len(ehyb)))
            hyb100_list.append(len(set(fused) & set(ehyb)) / max(1, len(ehyb)))
        latencies.sort()
        mean_r100 = float(statistics.fmean(r100_list))
        per_query_r10[label] = r10_list
        per_query_r100[label] = r100_list
        hot_results[label] = {
            "recall@10": round(float(statistics.fmean(r10_list)), 4),
            "recall@100": round(mean_r100, 4),
            "hybrid_overlap@50": round(float(statistics.fmean(hyb50_list)), 4),
            "hybrid_overlap@100": round(float(statistics.fmean(hyb100_list)), 4),
            "latency_p50_ms": round(latencies[len(latencies) // 2] * 1000, 2),
            "latency_p95_ms": round(latencies[int(len(latencies) * 0.95)] * 1000, 2),
            "top10_sample_q0": top100_all[0][:10] if top100_all else [],
        }

    # Optional smoke verifications (Opus C4 #2 & #6)
    smoke_checks: dict[str, Any] = {}
    if args.verify_server_exact:
        exact_params = models.SearchParams(exact=True, quantization=models.QuantizationSearchParams(ignore=True))
        ov = []
        for qi, vec in enumerate(q_dense):
            srv = [int(p.id) for p in target.query_points(
                args.collection, query=vec, using="dense", limit=limit,
                search_params=exact_params, with_payload=False).points]
            ov.append(len(set(srv) & set(exact_dense_top[qi])) / max(1, len(exact_dense_top[qi])))
        smoke_checks["client_gt_vs_server_exact_r100"] = round(float(statistics.fmean(ov)), 5)

    if args.verify_server_rrf:
        if not info.config.params.sparse_vectors:
            raise RuntimeError(f"--verify-server-rrf requires sparse vectors on collection {args.collection!r}")
        exact_match = 0
        score_equiv = 0
        ov50_list: list[float] = []
        ov100_list: list[float] = []
        qparams = TRIAL_SEARCH_SETTINGS["rescore_os2"]
        dparams = models.SearchParams(quantization=qparams)
        for qi, (vec, sp) in enumerate(zip(q_dense, q_sparse)):
            got_d = [int(p.id) for p in target.query_points(
                args.collection, query=vec, using="dense", limit=limit,
                search_params=dparams, with_payload=False).points]
            sc = rrf_scores([got_d, sparse_top[qi]], k=2)
            client_fused = rrf_fuse([got_d, sparse_top[qi]], k=2, limit=limit)
            prefetches = [models.Prefetch(query=vec, using="dense", limit=limit, params=dparams)]
            if sp:
                prefetches.append(models.Prefetch(query=sparse_dict_to_qdrant(sp), using="sparse", limit=limit))
            srv_fused = [int(p.id) for p in target.query_points(
                args.collection, prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit, with_payload=False).points]
            if client_fused == srv_fused:
                exact_match += 1
            if rrf_lists_score_equivalent(client_fused, srv_fused, sc):
                score_equiv += 1
            ov50_list.append(len(set(client_fused[:50]) & set(srv_fused[:50])) / min(50, max(1, len(srv_fused))))
            ov100_list.append(len(set(client_fused) & set(srv_fused)) / max(1, len(srv_fused)))
        smoke_checks["client_rrf_vs_server_rrf"] = {
            "score_equivalent": f"{score_equiv}/{len(q_dense)}",
            "exact_order_matches": f"{exact_match}/{len(q_dense)}",
            "mean_overlap@50": round(float(statistics.fmean(ov50_list)), 5),
            "mean_overlap@100": round(float(statistics.fmean(ov100_list)), 5),
        }

    # Cold-cache SATA SSD evaluation across ALL rescore oversampling settings (Opus R6, C9, Q3).
    cold_results: dict[str, Any] = {}
    cold_n = min(args.cold_queries, len(q_dense))
    if cold_n > 0 and args.target_storage:
        cold_labels = [k for k in TRIAL_SEARCH_SETTINGS if k.startswith("rescore_")]
        for label in cold_labels:
            params = models.SearchParams(quantization=TRIAL_SEARCH_SETTINGS[label])
            latencies = []
            read_deltas: list[int] = []
            last_advised = 0
            cold_t0 = time.monotonic()
            for qi in range(cold_n):
                advised = drop_collection_vector_cache(Path(args.target_storage), args.collection)
                if hasattr(os, "posix_fadvise") and advised == 0:
                    raise RuntimeError(
                        f"posix_fadvise advised 0 files under {Path(args.target_storage) / 'collections' / args.collection}"
                    )
                last_advised = advised
                rb0 = read_proc_io_read_bytes(args.qdrant_pid) if args.qdrant_pid else None
                t0 = time.perf_counter()
                target.query_points(args.collection, query=q_dense[qi], using="dense",
                                    limit=limit, search_params=params, with_payload=False)
                latencies.append(time.perf_counter() - t0)
                rb1 = read_proc_io_read_bytes(args.qdrant_pid) if args.qdrant_pid else None
                if rb0 is not None and rb1 is not None:
                    read_deltas.append(max(0, rb1 - rb0))
            latencies.sort()
            cold_results[label] = {
                "queries": cold_n,
                "elapsed_seconds": round(time.monotonic() - cold_t0, 2),
                "fadvise_files": last_advised,
                "zero_read_queries": sum(1 for d in read_deltas if d == 0) if read_deltas else None,
                "latency_p50_ms": round(latencies[len(latencies) // 2] * 1000, 2),
                "latency_p95_ms": round(latencies[int(len(latencies) * 0.95)] * 1000, 2),
                "mean_read_kb_per_query": round(statistics.fmean(read_deltas) / 1024.0, 1) if read_deltas else None,
                "p95_read_kb_per_query": (
                    round(sorted(read_deltas)[int(len(read_deltas) * 0.95)] / 1024.0, 1) if read_deltas else None
                ),
            }

    # Reembed 0.999 / 0.990 gate fidelity check on 200 content points (Opus R4)
    fidelity_report: dict[str, Any] = {}
    fid_path = work_dir / "fidelity_originals.json"
    if fid_path.exists():
        fid_items = json.loads(fid_path.read_text(encoding="utf-8"))
        if fid_items:
            fid_ids = [item["id"] for item in fid_items]
            stored_pts = target.retrieve(args.collection, ids=fid_ids, with_vectors=["dense"], with_payload=False)
            stored_map = {int(p.id): p.vector["dense"] for p in stored_pts if p.vector and "dense" in p.vector}
            cos_vs_orig = [
                _cosine(stored_map[item["id"]], item["original_dense"])
                for item in fid_items if item["id"] in stored_map
            ]
            fidelity_report["stored_vs_original_f32"] = summarize_cosines(cos_vs_orig)
            if args.embed_url:
                fresh_cache = work_dir / "fidelity_fresh_embed.json"
                if fresh_cache.exists():
                    fresh_doc = json.loads(fresh_cache.read_text(encoding="utf-8"))
                    fresh_map = {int(k): v for k, v in fresh_doc["dense"].items()}
                    fresh_sparse_map = {int(k): v for k, v in (fresh_doc.get("sparse") or {}).items()}
                    skipped_oversized = int(fresh_doc.get("skipped_oversized", 0))
                else:
                    oversized = _filter_oversized_texts([item["content"] for item in fid_items])
                    fresh_map = {}
                    fresh_sparse_map = {}
                    skipped_oversized = len(oversized)
                    usable = [item for idx_i, item in enumerate(fid_items) if idx_i not in oversized]
                    for start in range(0, len(usable), 16):
                        chunk = usable[start:start + 16]
                        try:
                            d_out, s_out = embed_queries(
                                args.embed_url, [it["content"] for it in chunk], batch=16, include_sparse=True
                            )
                            for it, dv, sv in zip(chunk, d_out, s_out):
                                fresh_map[it["id"]] = dv
                                fresh_sparse_map[it["id"]] = sv
                        except Exception:
                            # Fallback per-item so a single oversized chunk cannot abort the 200-pt check.
                            for it in chunk:
                                try:
                                    d1, s1 = embed_queries(args.embed_url, [it["content"]], batch=1, include_sparse=True)
                                    fresh_map[it["id"]] = d1[0]
                                    fresh_sparse_map[it["id"]] = s1[0]
                                except Exception:
                                    skipped_oversized += 1
                    write_text_atomic(fresh_cache, json.dumps({
                        "dense": {str(k): v for k, v in fresh_map.items()},
                        "sparse": {str(k): v for k, v in fresh_sparse_map.items()},
                        "skipped_oversized": skipped_oversized,
                    }))
                cos_vs_fresh = [
                    _cosine(stored_map[item["id"]], fresh_map[item["id"]])
                    for item in fid_items if item["id"] in stored_map and item["id"] in fresh_map
                ]
                fidelity_report["stored_vs_fresh_reembed"] = summarize_cosines(cos_vs_fresh)
                fidelity_report["skipped_oversized"] = skipped_oversized
                sparse_overlaps = []
                for item in fid_items:
                    if item["id"] in fresh_sparse_map and item.get("sparse_indices"):
                        a = _sparse_top_tokens(item["sparse_indices"], item["sparse_values"])
                        fs = fresh_sparse_map[item["id"]]
                        b = _sparse_top_tokens([int(k) for k in fs], list(fs.values())) if fs else set()
                        sparse_overlaps.append(len(a & b) / max(1, min(20, len(b) or len(a))))
                if sparse_overlaps:
                    fidelity_report["sparse_top20_overlap"] = {
                        "count": len(sparse_overlaps),
                        "min": round(min(sparse_overlaps), 4),
                        "mean": round(float(statistics.fmean(sparse_overlaps)), 4),
                    }

    # Paired bootstrap CI vs baseline (Opus R5) + explicit minimum passing oversampling (Opus Q3)
    ci_vs_baseline: dict[str, Any] = {}
    winning_os: Optional[str] = None
    if args.baseline_report:
        base_path = Path(args.baseline_report)
        if not base_path.exists():
            raise FileNotFoundError(f"--baseline-report not found: {base_path}")
        base_doc = json.loads(base_path.read_text(encoding="utf-8"))
        base_r10 = (base_doc.get("per_query_r10") or {}).get("rescore_os2")
        base_r100 = (base_doc.get("per_query_r100") or {}).get("rescore_os2")
        if base_r10 and base_r100:
            for label in TRIAL_SEARCH_SETTINGS:
                ci_vs_baseline[label] = {
                    "recall@10": paired_bootstrap_ci(base_r10, per_query_r10[label], ci_floor=args.ci_floor),
                    "recall@100": paired_bootstrap_ci(base_r100, per_query_r100[label], ci_floor=args.ci_floor),
                }
            rescore_ordered = sorted(
                (k for k in TRIAL_SEARCH_SETTINGS if k.startswith("rescore_")),
                key=lambda k: float(TRIAL_SEARCH_SETTINGS[k].oversampling or 0.0),
            )
            for label in rescore_ordered:
                if ci_vs_baseline[label]["recall@10"]["passed"] and ci_vs_baseline[label]["recall@100"]["passed"]:
                    winning_os = label
                    break

    disk = collection_disk_breakdown(Path(args.target_storage), args.collection)
    cgroup_mem = read_cgroup_memory_stat(Path(args.cgroup_dir)) if args.cgroup_dir else {}
    dense_disk = disk["vectors_bytes"] + disk["quantized_bytes"] + disk["hnsw_bytes"]
    report = {
        "label": args.label or args.collection,
        "collection": args.collection,
        "points": count,
        "segment_layout": segment_layout,
        "datatype_readback": str(dense_cfg.datatype),
        "quantization_readback": str(info.config.quantization_config),
        "id_tracker_readback": str(getattr(info.config.params, "id_tracker", None)),
        "disk": disk,
        "disk_bytes_per_point": round(disk["total_bytes"] / max(1, count), 1),
        "dense_disk_bytes_per_point": round(dense_disk / max(1, count), 1),
        "quantized_bytes_per_point": round(disk["quantized_bytes"] / max(1, count), 1),
        "cgroup_memory_stat": cgroup_mem,
        "cgroup_anon_bytes_per_point": round(cgroup_mem["anon"] / max(1, count), 1) if "anon" in cgroup_mem else None,
        "hot_search": hot_results,
        "cold_search": cold_results,
        "fidelity": fidelity_report,
        "ci_vs_baseline": ci_vs_baseline,
        "winning_os": winning_os,
        "smoke_checks": smoke_checks,
        "per_query_r10": per_query_r10,
        "per_query_r100": per_query_r100,
    }
    if args.report:
        write_text_atomic(Path(args.report), json.dumps(report, indent=2, ensure_ascii=False))
    # Print concise summary (without per-query arrays)
    brief = {k: v for k, v in report.items() if not k.startswith("per_query_")}
    print(json.dumps(brief, indent=2, ensure_ascii=False), flush=True)
    return report


def _refuse_production(parser: argparse.ArgumentParser, url: str, grpc_port: int | None,
                       target_storage: str | None = None):
    parsed = urlparse(url.strip() if "://" in url else f"http://{url.strip()}")
    if parsed.port in PRODUCTION_PORTS or grpc_port in PRODUCTION_PORTS:
        parser.error("this tool never writes to the production Qdrant instance")
    if target_storage:
        parts = {p.lower() for p in Path(target_storage).resolve().parts}
        if "qdrant_server" in parts:
            parser.error("this tool never targets the production qdrant_server storage directory")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("trial", help="measure quantization variants on a papers sample")
    t.add_argument("--source-url", default="http://127.0.0.1:16333")
    t.add_argument("--source-grpc-port", type=int, default=16334)
    t.add_argument("--target-url", default="http://127.0.0.1:16335")
    t.add_argument("--target-grpc-port", type=int, default=16336)
    t.add_argument("--target-storage",
                   default="/home/arc/retrival-4090-migration/retrival/data/indices/qdrant_compact")
    t.add_argument("--sample", type=int, default=300_000)
    t.add_argument("--queries", type=int, default=300)
    t.add_argument("--limit", type=int, default=100, help="matches the backend prefetch limit")
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--indexing-threads", type=int, default=4)
    t.add_argument("--variants", nargs="*", choices=sorted(_variants()))
    t.add_argument("--query-file", help="JSON list of real query strings to embed")
    t.add_argument("--embed-url", default="http://127.0.0.1:18080/api/embed")
    t.add_argument("--report", required=True, help="JSON report path")

    c = sub.add_parser("copy", help="copy production papers into the compact collection")
    c.add_argument("--source-url", default="http://127.0.0.1:16333")
    c.add_argument("--source-grpc-port", type=int, default=16334)
    c.add_argument("--target-url", default="http://127.0.0.1:16335")
    c.add_argument("--target-grpc-port", type=int, default=16336)
    c.add_argument("--collection", default=SOURCE_COLLECTION,
                   help="target collection name on the compact instance")
    c.add_argument("--quantization", required=True, choices=sorted(_variants()))
    c.add_argument("--indexing-threads", type=int, default=4)
    c.add_argument("--batch", type=int, default=256)
    c.add_argument("--limit", type=int, help="stop after this many points (resume later)")
    c.add_argument("--target-storage",
                   default="/home/arc/retrival-4090-migration/retrival/data/indices/qdrant_compact",
                   help="filesystem whose free space is guarded")
    c.add_argument("--min-free-gib", type=float, default=80.0,
                   help="stop (resumably) when free space falls below this")
    c.add_argument("--start-id", type=int, help="first point id of this copy's range")
    c.add_argument("--end-id", type=int, help="exclusive upper id bound of this copy's range")
    c.add_argument("--state", required=True, help="checkpoint JSON; reuse it to resume")

    p = sub.add_parser("probe", help="Opus R1/C8 2k-point API probe on isolated Qdrant")
    p.add_argument("--source-url", default="http://127.0.0.1:16333")
    p.add_argument("--source-grpc-port", type=int, default=16334)
    p.add_argument("--target-url", default="http://127.0.0.1:16335")
    p.add_argument("--target-grpc-port", type=int, default=16336)
    p.add_argument("--source-collection", default=SOURCE_COLLECTION)
    p.add_argument("--sample", type=int, default=2000)
    p.add_argument("--qdrant-pid", type=int, default=None)
    p.add_argument("--report", default=None)

    pb = sub.add_parser("prepare-base", help="Opus C4 #1-#2: single-stream scroll + in-flight GT")
    pb.add_argument("--source-url", default="http://127.0.0.1:16333")
    pb.add_argument("--source-grpc-port", type=int, default=16334)
    pb.add_argument("--source-collection", default=SOURCE_COLLECTION)
    pb.add_argument("--target-url", default="http://127.0.0.1:16335")
    pb.add_argument("--target-grpc-port", type=int, default=16336)
    pb.add_argument("--target-storage", required=True)
    pb.add_argument("--collection", default="base_f32")
    pb.add_argument("--work-dir", required=True)
    pb.add_argument("--query-file", required=True)
    pb.add_argument("--embed-url", default="http://127.0.0.1:18080/api/embed")
    pb.add_argument("--sample", type=int, default=300_000)
    pb.add_argument("--max-queries", type=int, default=0)
    pb.add_argument("--fidelity-sample", type=int, default=200)
    pb.add_argument("--limit", type=int, default=100)
    pb.add_argument("--batch", type=int, default=256)
    pb.add_argument("--indexing-threads", type=int, default=2)
    pb.add_argument("--indexing-threshold-kb", type=int, default=PRODUCTION_INDEXING_THRESHOLD_KB)
    pb.add_argument("--segments", type=int, default=1)
    pb.add_argument("--max-segment-size-kb", type=int, default=DEFAULT_MAX_SEGMENT_SIZE_KB)

    cdv = sub.add_parser("copy-dense-variant", help="Opus C4 #5: copy dense locally from base_f32")
    cdv.add_argument("--target-url", default="http://127.0.0.1:16335")
    cdv.add_argument("--target-grpc-port", type=int, default=16336)
    cdv.add_argument("--target-storage", required=True)
    cdv.add_argument("--base-collection", default="base_f32")
    cdv.add_argument("--collection", required=True)
    cdv.add_argument("--variant", required=True, choices=TRIAL_VARIANT_NAMES)
    cdv.add_argument("--batch", type=int, default=256)
    cdv.add_argument("--indexing-threads", type=int, default=2)
    cdv.add_argument("--indexing-threshold-kb", type=int, default=PRODUCTION_INDEXING_THRESHOLD_KB)
    cdv.add_argument("--segments", type=int, default=1)
    cdv.add_argument("--max-segment-size-kb", type=int, default=DEFAULT_MAX_SEGMENT_SIZE_KB)

    pq = sub.add_parser("patch-quant", help="Opus C4 #4-#5: PATCH quantization and wait green")
    pq.add_argument("--target-url", default="http://127.0.0.1:16335")
    pq.add_argument("--target-grpc-port", type=int, default=16336)
    pq.add_argument("--target-storage", required=True)
    pq.add_argument("--collection", required=True)
    pq.add_argument("--variant", required=True, choices=TRIAL_VARIANT_NAMES)
    pq.add_argument("--max-segment-size-kb", type=int, default=None)
    pq.add_argument("--expected-segments", type=int, default=1)

    pidt = sub.add_parser("patch-id-tracker", help="Opus C4 #7: PATCH id_tracker.memory")
    pidt.add_argument("--target-url", default="http://127.0.0.1:16335")
    pidt.add_argument("--target-grpc-port", type=int, default=16336)
    pidt.add_argument("--collection", required=True)
    pidt.add_argument("--memory", required=True, choices=["cold", "cached", "pinned"])

    ev = sub.add_parser("eval-variant", help="Opus C4/R4-R7/C9: evaluate one trial collection")
    ev.add_argument("--target-url", default="http://127.0.0.1:16335")
    ev.add_argument("--target-grpc-port", type=int, default=16336)
    ev.add_argument("--target-storage", required=True)
    ev.add_argument("--collection", required=True)
    ev.add_argument("--work-dir", required=True)
    ev.add_argument("--label", default="")
    ev.add_argument("--embed-url", default="http://127.0.0.1:18080/api/embed")
    ev.add_argument("--baseline-report", default=None)
    ev.add_argument("--ci-floor", type=float, default=-0.005)
    ev.add_argument("--cold-queries", type=int, default=100)
    ev.add_argument("--qdrant-pid", type=int, default=None)
    ev.add_argument("--cgroup-dir", default=None)
    ev.add_argument("--verify-server-exact", action="store_true")
    ev.add_argument("--verify-server-rrf", action="store_true")
    ev.add_argument("--expected-segments", type=int, default=1)
    ev.add_argument("--report", required=True)

    dr = sub.add_parser("drop-collection", help="delete a finished trial collection")
    dr.add_argument("--target-url", default="http://127.0.0.1:16335")
    dr.add_argument("--target-grpc-port", type=int, default=16336)
    dr.add_argument("--collection", required=True)

    args = parser.parse_args()
    _refuse_production(parser, args.target_url, getattr(args, "target_grpc_port", None),
                       getattr(args, "target_storage", None))
    if args.command == "trial":
        report = trial(args)
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                     encoding="utf-8")
        print(f"[done] report -> {args.report}")
    elif args.command == "copy":
        print(json.dumps(copy(args)), flush=True)
    elif args.command == "probe":
        src = _client(args.source_url, args.source_grpc_port) if args.source_url else None
        res = run_api_probe(_client(args.target_url, args.target_grpc_port), src,
                            source_name=args.source_collection, sample=args.sample,
                            qdrant_pid=args.qdrant_pid)
        if args.report:
            write_text_atomic(Path(args.report), json.dumps(res, indent=2))
        print(json.dumps(res, indent=2), flush=True)
    elif args.command == "prepare-base":
        prepare_base(args)
    elif args.command == "copy-dense-variant":
        copy_dense_variant(args)
    elif args.command == "patch-quant":
        patch_quant_cmd(args)
    elif args.command == "patch-id-tracker":
        patch_id_tracker_cmd(args)
    elif args.command == "eval-variant":
        eval_variant_cmd(args)
    elif args.command == "drop-collection":
        _client(args.target_url, args.target_grpc_port).delete_collection(args.collection)
        print(json.dumps({"dropped": args.collection}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
