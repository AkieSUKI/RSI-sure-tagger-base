#!/usr/bin/env python3
"""Stream five-expert RSI quality scoring and select the registered routes.

The selector supports the quality Top-K baseline, Q-MMR (``alpha=1``), and
Hybrid-MMR (``alpha=0.5`` or ``alpha=0``).  Hybrid-MMR combines normalized
ROVER quality with cosine similarity to a frozen embedding prototype for the
target cluster, then applies the same incremental maximum-cosine redundancy
penalty as Q-MMR. Candidate rows and assignment joins spill to temporary
disk; only numeric arrays are memory mapped. Train output contains ROVER
labels and provenance identifiers, never the input's human reference text.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import itertools
import json
import math
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Iterator, Mapping

from rsi_fusion import EXPERTS, fuse, normalized_tokens, render_training_text, soft_cluster_weights

# An allowlist prevents arbitrary nested input/provenance blobs from carrying
# human GT into a training manifest. The source manifest hash remains the
# authoritative provenance for omitted fields.
SAFE_FIELDS = (
    "source_audio", "audio_container", "audio_byte_offset", "audio_format",
    "start_sample_16k", "end_sample_16k", "channel_policy", "preprocessing_id",
    "pcm_float32_sha256", "source_manifest_sha256", "source_receipt_sha256",
    "sample_id", "audio", "audio_path", "ark_path", "raw_path", "dataset",
    "family", "split", "source_id", "parent_id", "group", "speaker",
    "speaker_id", "session", "session_id", "chapter", "chapter_id", "uttid",
    "duration_sec", "sample_rate", "sample_rate_hz", "channels", "start",
    "end", "start_seconds", "end_seconds", "pcm_sha256", "pcm16_sha256",
    "verified_pcm16_sha256", "audio_sha256", "materialized_sha256",
    "source_manifest", "source_revision", "merged_shard", "merged_line",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number} must be a JSON object")
                yield row


def reliability_table(value: Mapping[str, Any], k: int) -> dict[str, dict[str, float]]:
    if value.get("basis") != "official_dev_gt":
        raise ValueError("reliability basis must be official_dev_gt")
    table = value.get("weights")
    if not isinstance(table, Mapping):
        raise ValueError("official Dev reliability must contain weights")
    result = {}
    for cluster in range(k):
        row = table.get(str(cluster), table.get(cluster))
        if not isinstance(row, Mapping):
            raise ValueError(f"missing Dev reliability for cluster {cluster}")
        result[str(cluster)] = {}
        for expert in EXPERTS:
            number = float(row.get(expert, 0.0))
            if not math.isfinite(number) or not 0 < number <= 1:
                raise ValueError(f"invalid reliability for cluster={cluster}, expert={expert}")
            result[str(cluster)][expert] = number
    return result


def quality_row(original: Mapping[str, Any], assignment: Mapping[str, Any],
                reliability: Mapping[str, Mapping[str, float]], k: int,
                tau: float) -> dict[str, Any]:
    """Compute quality using the experts that actually cast ROVER votes."""
    sample_id = str(original.get("sample_id") or "")
    if not sample_id:
        raise ValueError("candidate is missing sample_id")
    cluster = int(assignment.get("cluster", -1))
    distances = assignment.get("distances")
    if not 0 <= cluster < k or not isinstance(distances, list) or len(distances) != k:
        raise ValueError(f"candidate {sample_id} lacks a K={k} assignment")
    routing = soft_cluster_weights(distances, tau)
    outputs = original.get("experts") or original.get("asr") or {}
    statuses = original.get("expert_status") or original.get("asr_status") or {}
    if not isinstance(outputs, Mapping) or not isinstance(statuses, Mapping):
        raise ValueError(f"invalid expert outputs/status for {sample_id}")
    # A successful empty hypothesis is a deletion vote, not a missing expert.
    valid = {e: outputs[e] for e in EXPERTS if isinstance(outputs.get(e), str)
             and statuses.get(e, "ok") in ("ok", "empty", None)}
    effective = {e: sum(routing[str(c)] * reliability[str(c)][e] for c in range(k)) for e in EXPERTS}
    denominator = sum(effective[e] for e in valid)
    weights = {e: effective[e] / denominator for e in valid} if denominator else {}
    rover = fuse(valid, weights) if valid else {"label": "", "confidence": 0.0, "margin": 0.0, "disagreement": 1.0}
    r_dev = sum(weights[e] * effective[e] for e in valid)
    cluster_confidence = max(routing.values())
    valid_fraction = len(valid) / len(EXPERTS)
    quality = valid_fraction * (0.5 * r_dev + 0.2 * cluster_confidence +
                                0.3 * (0.5 * rover["confidence"] + 0.5 * rover["margin"]))
    row = {key: original[key] for key in SAFE_FIELDS if key in original and not isinstance(original[key], (dict, list))}
    duration = original.get("duration_sec", 0)
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        duration = 0.0
    reason = None
    if not any(isinstance(original.get(key), str) and original[key] for key in ("audio", "audio_path", "ark_path")):
        reason = "missing_audio_locator"
    elif not math.isfinite(duration) or duration <= 0:
        reason = "invalid_duration"
    elif original.get("audio_status", "ok") not in ("ok", None) or original.get("audio_valid") is False:
        reason = "unusable_audio"
    elif not valid:
        reason = "no_valid_experts"
    elif not normalized_tokens(rover["label"]):
        reason = "empty_rover_label"
    row.update({
        "sample_id": sample_id, "cluster": cluster, "distances": distances,
        "support": assignment.get("support"), "margin": assignment.get("margin"),
        "duration_sec": duration if math.isfinite(duration) else None,
        "routing_probs": routing, "effective_expert_reliability": effective,
        "expert_vote_weights": weights, "weights": weights,
        "dev_reliability_score": r_dev, "cluster_confidence": cluster_confidence,
        "valid_expert_count": len(valid), "valid_expert_fraction": valid_fraction,
        "label": render_training_text(rover["label"], valid, weights) if valid and rover["label"] else rover["label"],
        "rover_proxy": rover["label"],
        "label_confidence": rover["confidence"], "label_margin": rover["margin"],
        "label_disagreement": rover["disagreement"], "rover_quality_score": quality,
        "embedding_relevance": None, "eligible": reason is None,
        "exclusion_reason": reason, "train_target_type": "weighted_rover_pseudo_label",
        "human_gt_used_for_target": False,
    })
    return row


# The scoring stage is CPU-heavy Python code.  Keep the immutable scoring
# inputs in worker globals so each batch only transfers candidate rows and
# assignments through the process pool.
_SCORE_TABLE = None
_SCORE_K = None
_SCORE_TAU = None
_SCORE_EMBEDDINGS = False


def _init_score_worker(table, k, tau, need_embeddings):
    global _SCORE_TABLE, _SCORE_K, _SCORE_TAU, _SCORE_EMBEDDINGS
    _SCORE_TABLE = table
    _SCORE_K = k
    _SCORE_TAU = tau
    _SCORE_EMBEDDINGS = need_embeddings


def _score_batch(batch):
    """Score one bounded batch while preserving candidate order."""
    result = []
    for original, assignment in batch:
        row = quality_row(original, assignment, _SCORE_TABLE, _SCORE_K, _SCORE_TAU)
        vector = unit_embedding(original) if _SCORE_EMBEDDINGS and row["eligible"] else None
        result.append((row, vector.tobytes() if vector is not None else None))
    return result


def unit_embedding(row: Mapping[str, Any], dimension: int | None = None):
    import numpy as np
    if "embedding_ref" in row:
        from rsi_embeddings import vector_for
        value = vector_for(row)
    else:
        value = row.get("embedding", row.get("audio_embedding"))
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid embedding for {row.get('sample_id')}") from exc
    if vector.ndim != 1 or not len(vector) or not np.isfinite(vector).all():
        raise ValueError(f"missing/nonfinite embedding for {row.get('sample_id')}")
    if dimension is not None and len(vector) != dimension:
        raise ValueError(f"embedding dimension mismatch for {row.get('sample_id')}: {len(vector)} != {dimension}")
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError(f"zero/nonfinite embedding norm for {row.get('sample_id')}")
    return (vector / norm).astype("<f4")


def load_target_prototypes(path: Path, k: int):
    """Load one frozen normalized embedding prototype per test cluster.

    The target manifest is JSONL with ``cluster`` and either ``embedding`` or
    ``prototype``.  Multiple rows in a cluster are averaged and renormalized,
    which permits storing the target audio embeddings without materializing a
    separate prototype-building job.  A JSON object mapping cluster IDs to
    vectors is accepted as a compact equivalent.
    """
    import numpy as np

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = None
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, Mapping):
            raise ValueError("target prototype JSON must be an object")
        rows = ({"cluster": key, "prototype": vector} for key, vector in value.items())
    else:
        rows = iter_jsonl(path)
    grouped = {cluster: [] for cluster in range(k)}
    dimension = None
    for row in rows:
        try:
            cluster = int(row.get("cluster", row.get("cluster_id", -1)))
        except (TypeError, ValueError) as exc:
            raise ValueError("target prototype has an invalid cluster") from exc
        if not 0 <= cluster < k:
            raise ValueError(f"target prototype cluster outside K={k}: {cluster}")
        value = row.get("prototype", row.get("target_embedding",
                            row.get("embedding", row.get("audio_embedding"))))
        vector = np.asarray(value, dtype=np.float64)
        if vector.ndim != 1 or not len(vector) or not np.isfinite(vector).all():
            raise ValueError(f"invalid target prototype for cluster {cluster}")
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            raise ValueError("target prototype dimension mismatch")
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(f"zero/nonfinite target prototype for cluster {cluster}")
        grouped[cluster].append(vector / norm)
    missing = [cluster for cluster, values in grouped.items() if not values]
    if missing:
        raise ValueError(f"target prototype manifest is missing clusters: {missing}")
    result = {}
    for cluster, values in grouped.items():
        vector = np.mean(np.asarray(values), axis=0)
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(f"target prototype collapsed to zero for cluster {cluster}")
        result[cluster] = (vector / norm).astype("<f4")
    return result, dimension


def normalize_quality(values, work: Path):
    """Exact 5/95% quantiles using a disk-backed sorted copy."""
    import numpy as np
    count = len(values)
    sorted_values = np.memmap(work / "sorted-quality.bin", dtype="<f8", mode="w+", shape=(count,))
    sorted_values[:] = values
    sorted_values.sort()
    def quantile(q):
        position = (count - 1) * q
        left = int(position)
        right = min(left + 1, count - 1)
        return float(sorted_values[left] * (1 - position + left) + sorted_values[right] * (position - left))
    low, high = quantile(0.05), quantile(0.95)
    del sorted_values
    (work / "sorted-quality.bin").unlink()
    return low, high, {"method": "linear_5_95_quantile_clip_v1", "lower_quantile": 0.05,
                       "upper_quantile": 0.95, "q_low": low, "q_high": high,
                       "constant_quality_utility": 0.0}


def greedy_mmr(vectors, utility, tie_rank, quota: int, lambda_: float,
               redundancy, selected_rank, selected_score, block_size: int = 8192):
    """Exact greedy MMR with O(N * quota * dim) cosine work and bounded blocks.

    ``vectors`` are normalized float32 vectors. Negative cosine values are
    retained, including the first update from the empty selected set.
    """
    import numpy as np
    count = len(utility)
    chosen = []
    for rank in range(1, min(quota, count) + 1):
        best_index, best_score, best_tie = None, -math.inf, math.inf
        for start in range(0, count, block_size):
            end = min(start + block_size, count)
            scores = lambda_ * utility[start:end] - (1 - lambda_) * redundancy[start:end]
            scores[selected_rank[start:end] > 0] = -np.inf
            value = float(scores.max())
            if not math.isfinite(value):
                continue
            possible = np.flatnonzero(scores == value)
            local = int(possible[np.argmin(tie_rank[start:end][possible])])
            index = start + local
            tie = int(tie_rank[index])
            if value > best_score or (value == best_score and tie < best_tie):
                best_index, best_score, best_tie = index, value, tie
        if best_index is None:
            break
        chosen.append(best_index)
        selected_rank[best_index] = rank
        selected_score[best_index] = best_score
        winner = np.array(vectors[best_index], copy=True)
        for start in range(0, count, block_size):
            end = min(start + block_size, count)
            similarities = np.clip(vectors[start:end] @ winner, -1.0, 1.0).astype(np.float64)
            if rank == 1:
                redundancy[start:end] = similarities
            else:
                np.maximum(redundancy[start:end], similarities, out=redundancy[start:end])
    return chosen


def select(candidates: Path, reliability: Path, output_dir: Path, *, assignments: Path | None = None,
           target_embeddings: Path | None = None,
           target_prototypes: Path | None = None,
           method: str = "q_mmr", lambda_: float = 0.7, alpha: float = 1.0, tau: float = 1.0,
           per_cluster: int = 300, k: int = 12, seed: int = 20261118,
           work_dir: Path | None = None, block_size: int = 8192,
           allow_missing_embeddings: bool = False, compress_audit: bool = False,
           workers: int = 1, batch_size: int = 256, **unused) -> dict[str, Any]:
    import numpy as np
    candidates, reliability, output_dir = map(Path, (candidates, reliability, output_dir))
    if method not in ("quality_top", "q_mmr", "hybrid_mmr"):
        raise ValueError("method must be quality_top, q_mmr, or hybrid_mmr")
    if (per_cluster <= 0 or k <= 0 or block_size <= 0 or workers <= 0 or batch_size <= 0
            or not math.isfinite(tau) or tau <= 0):
        raise ValueError("quota, K, block size, workers and batch size must be positive")
    if not math.isfinite(lambda_) or not 0 <= lambda_ <= 1:
        raise ValueError("lambda must be in [0,1]")
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0,1]")
    if method == "quality_top":
        lambda_ = 1.0
        alpha = 1.0
    elif method == "q_mmr" and alpha != 1.0:
        raise ValueError("q_mmr is the alpha=1 route; use hybrid_mmr for alpha=0.5 or alpha=0")
    elif method == "hybrid_mmr" and alpha not in (0.0, 0.5, 1.0):
        raise ValueError("registered Hybrid-MMR alpha values are 1.0, 0.5, and 0.0")
    diversity = lambda_ < 1.0
    if target_embeddings is None and target_prototypes is not None:
        target_embeddings = target_prototypes
    use_relevance = method == "hybrid_mmr" and alpha < 1.0
    if use_relevance and target_embeddings is None:
        raise ValueError("Hybrid-MMR alpha<1 requires frozen target cluster embeddings")
    if use_relevance and not Path(target_embeddings).is_file():
        raise FileNotFoundError(target_embeddings)
    if (diversity or use_relevance) and allow_missing_embeddings:
        raise ValueError("the diversity route never permits missing embeddings")
    table = reliability_table(json.loads(reliability.read_text(encoding="utf-8")), k)
    prototypes, prototype_dimension = ({}, None)
    if use_relevance:
        prototypes, prototype_dimension = load_target_prototypes(Path(target_embeddings), k)
    output_dir.mkdir(parents=True, exist_ok=True)
    if work_dir:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
    quality_name = 'candidate_quality.jsonl' + ('.gz' if compress_audit else '')
    selection_name = 'train_selection.jsonl' + ('.gz' if compress_audit else '')
    for name in (quality_name, selection_name, "candidate_quality.jsonl", "train_selection.jsonl", "train.jsonl", "selection_contract.json"):
        if (output_dir / name).exists():
            raise FileExistsError(f"selection output already exists; use a new iteration directory: {output_dir / name}")
    counts, exclusions, total_counts = collections.Counter(), collections.Counter(), collections.Counter()
    source_share, dimension, total = collections.Counter(), None, 0
    normalization, selected_counts, shortages, cutoff, selected_by_cluster = {}, {}, {}, {}, {}
    with tempfile.TemporaryDirectory(prefix="rsi-select-", dir=work_dir or output_dir) as directory:
        work = Path(directory)
        db = sqlite3.connect(work / "index.sqlite")
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA cache_size=-65536")
        db.execute("CREATE TABLE candidates (sid TEXT PRIMARY KEY, seq INTEGER, cluster INTEGER, local_index INTEGER, quality REAL, disagreement REAL, duration REAL, offset INTEGER, length INTEGER)")
        if assignments and workers == 1:
            db.execute("CREATE TABLE assignments (sid TEXT PRIMARY KEY, payload TEXT)")
            for count, row in enumerate(iter_jsonl(Path(assignments)), 1):
                sid = str(row.get("sample_id") or "")
                if not sid:
                    raise ValueError("assignment missing sample_id")
                try:
                    db.execute("INSERT INTO assignments VALUES (?,?)", (sid, json.dumps(row, ensure_ascii=False)))
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"duplicate assignment sample_id: {sid}") from exc
                if count % 10000 == 0:
                    db.commit()
            db.commit()
        q_files = [(work / f"quality-{c}.bin").open("wb") for c in range(k)]
        need_vectors = diversity
        need_embeddings = diversity or use_relevance
        v_files = [(work / f"vectors-{c}.bin").open("wb") for c in range(k)] if need_vectors else []
        r_files = [(work / f"relevance-{c}.bin").open("wb") for c in range(k)] if use_relevance else []
        try:
            with (work / "rows.jsonl").open("wb") as spool:
                def consume(row, vector_payload):
                    """Write one scored row and update the disk-backed indexes."""
                    nonlocal dimension, total
                    sid = str(row.get("sample_id") or "")
                    cluster = row["cluster"]
                    total_counts[cluster] += 1
                    local_index = None
                    if row["eligible"]:
                        vector = (np.frombuffer(vector_payload, dtype="<f4")
                                  if vector_payload is not None else None)
                        if vector is not None:
                            if dimension is not None and len(vector) != dimension:
                                raise ValueError(f"embedding dimension mismatch for {sid}: {len(vector)} != {dimension}")
                            dimension = len(vector)
                            if prototype_dimension is not None and dimension != prototype_dimension:
                                raise ValueError(f"candidate embedding dimension {dimension} differs from target prototype {prototype_dimension}")
                            if need_vectors:
                                v_files[cluster].write(vector_payload)
                            if use_relevance:
                                relevance = float(np.clip(np.dot(vector, prototypes[cluster]), -1.0, 1.0))
                                row["embedding_relevance"] = relevance
                                r_files[cluster].write(np.asarray([relevance], dtype="<f8").tobytes())
                        local_index = counts[cluster]
                        counts[cluster] += 1
                        q_files[cluster].write(np.asarray([row["rover_quality_score"]], dtype="<f8").tobytes())
                    else:
                        exclusions[row["exclusion_reason"]] += 1
                    payload = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                    offset = spool.tell()
                    spool.write(payload)
                    try:
                        db.execute("INSERT INTO candidates VALUES (?,?,?,?,?,?,?,?,?)", (sid, total, cluster, local_index, row["rover_quality_score"], row["label_disagreement"], row["duration_sec"] or 0.0, offset, len(payload)))
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(f"duplicate candidate sample_id: {sid}") from exc
                    total += 1
                    if total % 10000 == 0:
                        db.commit()
                        print(json.dumps({"scored_candidates": total}), flush=True)

                if workers == 1:
                    for original in iter_jsonl(candidates):
                        sid = str(original.get("sample_id") or "")
                        assignment = original
                        if assignments:
                            found = db.execute("SELECT payload FROM assignments WHERE sid=?", (sid,)).fetchone()
                            if found is None:
                                raise ValueError(f"missing frozen assignment for {sid}")
                            assignment = json.loads(found[0])
                        row = quality_row(original, assignment, table, k, tau)
                        vector = unit_embedding(original, dimension) if need_embeddings and row["eligible"] else None
                        consume(row, vector.tobytes() if vector is not None else None)
                else:
                    def batches():
                        candidate_stream = iter_jsonl(candidates)
                        assignment_stream = iter_jsonl(assignments) if assignments else None
                        batch = []
                        for entries in (itertools.zip_longest(candidate_stream, assignment_stream)
                                        if assignment_stream is not None else
                                        ((row, row) for row in candidate_stream)):
                            original, assignment = entries
                            if original is None or assignment is None:
                                raise ValueError("candidate/assignment row counts differ")
                            if original.get("sample_id") != assignment.get("sample_id"):
                                raise ValueError(f"candidate/assignment IDs differ for {original.get('sample_id')}")
                            batch.append((original, assignment))
                            if len(batch) >= batch_size:
                                yield batch
                                batch = []
                        if assignment_stream is not None:
                            extra = next(assignment_stream, None)
                            if extra is not None:
                                raise ValueError("assignment stream has extra rows")
                        if batch:
                            yield batch

                    with concurrent.futures.ProcessPoolExecutor(
                            max_workers=workers,
                            initializer=_init_score_worker,
                            initargs=(table, k, tau, need_embeddings)) as pool:
                        pending = collections.deque()
                        source = iter(batches())
                        for _ in range(workers * 2):
                            try:
                                pending.append(pool.submit(_score_batch, next(source)))
                            except StopIteration:
                                break
                        while pending:
                            future = pending.popleft()
                            for row, vector_payload in future.result():
                                consume(row, vector_payload)
                            try:
                                pending.append(pool.submit(_score_batch, next(source)))
                            except StopIteration:
                                pass
        finally:
            for stream in q_files + v_files + r_files:
                stream.close()
        if not total:
            raise ValueError("candidate pool is empty")
        db.commit()
        db.execute("CREATE INDEX cluster_ties ON candidates(cluster, disagreement, duration, sid)")
        db.execute("CREATE INDEX cluster_quality ON candidates(cluster, quality DESC, disagreement, duration, sid)")
        states = {}
        for cluster in range(k):
            n = counts[cluster]
            selected_counts[str(cluster)] = min(per_cluster, n)
            shortages[str(cluster)] = max(per_cluster - n, 0)
            if not n:
                normalization[str(cluster)] = {"method": "empty_cluster"}
                selected_by_cluster[cluster] = []
                cutoff[str(cluster)] = None
                continue
            quality = np.memmap(work / f"quality-{cluster}.bin", dtype="<f8", mode="r", shape=(n,))
            arrays = {name: np.memmap(work / f"{name}-{cluster}.bin", dtype=dtype, mode="w+", shape=(n,)) for name, dtype in (("utility", "<f8"), ("redundancy", "<f8"), ("rank", "<i4"), ("score", "<f8"), ("tie", "<i8"), ("chosen_redundancy", "<f8"))}
            for name in ("redundancy", "rank", "score", "chosen_redundancy"):
                arrays[name][:] = 0
            if not diversity and not use_relevance:
                arrays["utility"][:] = quality
                normalization[str(cluster)] = {"method": "identity_raw_quality", "reason": "lambda=1 must preserve strict quality ordering"}
                chosen = [int(row[0]) for row in db.execute("SELECT local_index FROM candidates WHERE cluster=? AND local_index IS NOT NULL ORDER BY quality DESC, disagreement, duration, sid LIMIT ?", (cluster, per_cluster))]
                for rank, index in enumerate(chosen, 1):
                    arrays["rank"][index] = rank
                    arrays["score"][index] = quality[index]
            else:
                low, high, normalization[str(cluster)] = normalize_quality(quality, work)
                if use_relevance:
                    relevance = np.memmap(work / f"relevance-{cluster}.bin", dtype="<f8", mode="r", shape=(n,))
                    r_low, r_high, r_norm = normalize_quality(relevance, work)
                    normalization[str(cluster)] = {"quality": normalization[str(cluster)],
                                                   "embedding_relevance": r_norm}
                for start in range(0, n, block_size):
                    end = min(n, start + block_size)
                    q_utility = np.clip((quality[start:end] - low) / (high - low), 0, 1) if high > low else 0
                    if use_relevance:
                        r_utility = np.clip((relevance[start:end] - r_low) / (r_high - r_low), 0, 1) if r_high > r_low else 0
                        arrays["utility"][start:end] = alpha * q_utility + (1.0 - alpha) * r_utility
                    else:
                        arrays["utility"][start:end] = q_utility
                if not diversity:
                    for tie, (index,) in enumerate(db.execute("SELECT local_index FROM candidates WHERE cluster=? AND local_index IS NOT NULL ORDER BY disagreement, duration, sid", (cluster,))):
                        arrays["tie"][index] = tie
                    order_sql = "SELECT local_index FROM candidates WHERE cluster=? AND local_index IS NOT NULL ORDER BY quality DESC, disagreement, duration, sid"
                    chosen = [int(row[0]) for row in db.execute(order_sql, (cluster,))]
                    if not use_relevance:
                        chosen = chosen[:per_cluster]
                    # Hybrid utility is stored in the memmap; use a deterministic
                    # in-memory ordering when lambda=1 (no redundancy term).
                    chosen.sort(key=lambda index: (-float(arrays["utility"][index]), int(arrays["tie"][index])))
                    for rank, index in enumerate(chosen, 1):
                        arrays["rank"][index] = rank
                        arrays["score"][index] = arrays["utility"][index]
                    selected_by_cluster[cluster] = chosen
                    cutoff[str(cluster)] = {"last_selected_quality": float(quality[chosen[-1]]), "last_selected_score": float(arrays["score"][chosen[-1]])} if chosen else None
                    states[cluster] = arrays
                    del quality
                    if use_relevance:
                        del relevance
                    continue
                for tie, (index,) in enumerate(db.execute("SELECT local_index FROM candidates WHERE cluster=? AND local_index IS NOT NULL ORDER BY disagreement, duration, sid", (cluster,))):
                    arrays["tie"][index] = tie
                vectors = np.memmap(work / f"vectors-{cluster}.bin", dtype="<f4", mode="r", shape=(n, dimension))
                chosen = greedy_mmr(vectors, arrays["utility"], arrays["tie"], per_cluster, lambda_, arrays["redundancy"], arrays["rank"], arrays["score"], block_size)
                # Recover redundancy at acceptance from the stored MMR score.
                for index in chosen:
                    arrays["chosen_redundancy"][index] = (lambda_ * arrays["utility"][index] - arrays["score"][index]) / (1 - lambda_)
                del vectors
                if use_relevance:
                    del relevance
            selected_by_cluster[cluster] = chosen
            cutoff[str(cluster)] = {"last_selected_quality": float(quality[chosen[-1]]), "last_selected_score": float(arrays["score"][chosen[-1]])} if chosen else None
            states[cluster] = arrays
            del quality
        pending = {name: output_dir / (name + ".tmp") for name in (quality_name, "train.jsonl")}
        selected_rows = {}
        audit_open = gzip.open if compress_audit else open
        audit_options = {'compresslevel': 1} if compress_audit else {}
        with (work / "rows.jsonl").open("rb") as spool, audit_open(pending[quality_name], "wt", encoding="utf-8", **audit_options) as output:
            # SQLite rows are small scalar metadata; JSON payloads are read sequentially.
            for cluster, index, offset, length in db.execute("SELECT cluster, local_index, offset, length FROM candidates ORDER BY rowid"):
                spool.seek(offset)
                row = json.loads(spool.read(length))
                state = states.get(cluster)
                rank = int(state["rank"][index]) if index is not None else 0
                utility = float(state["utility"][index]) if index is not None else None
                redundancy = float(state["chosen_redundancy"][index] if rank else state["redundancy"][index]) if index is not None else None
                mmr_score = float(state["score"][index]) if rank else (lambda_ * utility - (1 - lambda_) * redundancy if utility is not None else None)
                row.update({"quality_utility": utility, "mmr_redundancy": redundancy, "mmr_score": mmr_score,
                            "selected": bool(rank), "selection_rank": rank or None, "selection_method": method,
                            "selection_lambda": lambda_, "selection_alpha": alpha,
                            "normalization_cluster": str(cluster)})
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                if rank:
                    selected_rows[(cluster, rank)] = row
                    source_share[(str(row.get("family") or row.get("dataset") or "unknown"), str(row.get("source_id") or row.get("parent_id") or row.get("group") or "unknown"))] += 1
        with pending["train.jsonl"].open("w", encoding="utf-8") as output:
            for key in sorted(selected_rows):
                output.write(json.dumps(selected_rows[key], ensure_ascii=False, allow_nan=False) + "\n")
        db.close()
        for state in states.values():
            for array in state.values():
                array.flush()
        states.clear()
        for name, temporary in pending.items():
            temporary.replace(output_dir / name)
        # Both audit names intentionally contain EVERY candidate; use one inode
        # rather than duplicating tens of millions of enriched JSON records.
        try:
            os.link(output_dir / quality_name, output_dir / selection_name)
        except OSError:
            shutil.copyfile(output_dir / quality_name, output_dir / selection_name)
    contract = {
        "version": "openasr-rsi-streaming-mmr-v4", "method": method, "lambda": lambda_, "alpha": alpha,
        "tau": tau, "per_cluster": per_cluster, "k": k, "seed": seed,
        "quality_formula": "A_valid * (0.5 * R_dev + 0.2 * D_cluster + 0.3 * C_rover)",
        "r_dev_formula": "sum_e normalized_valid_vote_weight_e * effective_reliability_e",
        "c_rover_formula": "0.5 * label_confidence + 0.5 * label_margin",
        "routing_formula": "softmax(-(distance-min_distance)/tau)", "normalization": normalization,
        "embedding_source": "row.embedding or row.audio_embedding", "embedding_dimension": dimension,
        "target_prototype_source": str(target_embeddings) if use_relevance else None,
        "target_prototype_sha256": digest(Path(target_embeddings)) if use_relevance else None,
        "target_prototype_contract": "per-cluster normalized mean of target audio embeddings" if use_relevance else None,
        "embedding_storage": "normalized float32 memmap", "missing_embeddings_allowed": False if (diversity or use_relevance) else True,
        "utility_formula": "alpha*normalize(rover_quality_score)+(1-alpha)*normalize(embedding_relevance)" if use_relevance else "normalize(rover_quality_score)",
        "selection_algorithm": "exact incremental maximum cosine; O(N * quota * dimension)" if diversity else "strict utility Top-K via disk index",
        "block_size": block_size, "candidate_manifest": str(candidates), "candidate_manifest_sha256": digest(candidates),
        "reliability_manifest": str(reliability), "reliability_manifest_sha256": digest(reliability),
        "assignment_manifest_sha256": digest(Path(assignments)) if assignments else None,
        "candidate_rows": total, "eligible_rows": sum(counts.values()), "excluded_by_reason": dict(exclusions),
        "selected_rows": sum(selected_counts.values()), "candidate_by_cluster": {str(c): total_counts[c] for c in range(k)},
        "eligible_by_cluster": {str(c): counts[c] for c in range(k)}, "selected_by_cluster": selected_counts,
        "shortage_by_cluster": shortages, "cutoff_by_cluster": cutoff,
        "source_share": [{"family": family, "source_id": source, "rows": count} for (family, source), count in sorted(source_share.items())],
        "tie_break": ["raw quality descending" if not diversity else "MMR score descending", "label_disagreement ascending", "duration_sec ascending", "sample_id ascending"],
        "train_labels_are_pseudo_labels": True, "train_gt_fields_removed": True,
        "full_audit_files": [quality_name, selection_name],
        "train_manifest_sha256": digest(output_dir / "train.jsonl"),
    }
    (output_dir / "selection_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return contract


def add_selection_arguments(parser, *, disagreement=False):
    """Shared runner flags (including the legacy per-cluster budget)."""
    if disagreement:
        parser.add_argument('--gap-normalizer', choices=('openasr', 'basic'), default='openasr')
        parser.add_argument('--min-edit-support', type=float, default=0.)
        parser.add_argument('--preserve-itn-spans', action='store_true')
        parser.add_argument('--filter-style-conflicts', action='store_true')
        parser.add_argument('--filter-rover-repetitions', action='store_true')
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--assignments", type=Path)
    parser.add_argument("--lambda", "--lambda-mmr", dest="lambda_", type=float, default=0.7)
    parser.add_argument("--alpha", type=float, default=1.0, help="Hybrid-MMR quality weight; registered values are 1.0, 0.5, 0.0")
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--per-cluster", type=int, default=300)
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--compress-audit", action="store_true")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel CPU workers for candidate scoring")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="candidate rows per worker task")


def main() -> None:
    # Dispatch before parsing route-specific required arguments. In particular,
    # standalone disagreement runs can use a Dev cache instead of --reliability.
    route = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    route.add_argument("--selection-mode", choices=("q_mmr", "student_error_mmr"), default="q_mmr")
    mode, argv = route.parse_known_args()
    if mode.selection_mode == "student_error_mmr":
        from select_rsi_disagreement import main as disagreement_main
        return disagreement_main(argv)
    parser = argparse.ArgumentParser(description=__doc__, parents=[route])
    add_selection_arguments(parser)
    parser.add_argument("--reliability", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", choices=("quality_top", "q_mmr", "hybrid_mmr"), default="q_mmr")
    parser.add_argument("--target-embeddings", type=Path,
                        help="JSONL/JSON frozen target audio embeddings grouped by cluster; required for Hybrid alpha<1")
    parser.add_argument("--block-size", type=int, default=8192)
    parser.add_argument("--allow-missing-embeddings", action="store_true", help="deprecated; rejected for a diversity route")
    args = parser.parse_args()
    del args.selection_mode
    print(json.dumps(select(**vars(args)), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
