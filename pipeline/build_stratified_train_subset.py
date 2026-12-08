#!/usr/bin/env python3
"""Build a deterministic, cluster-stratified view of a frozen Train pool.

The source pool must already contain complete candidate assignments and all
five base-expert predictions.  The builder ranks sample IDs by
``SHA256(seed + NUL + sample_id)`` independently inside each frozen cluster,
keeps the exact proportional quota, and preserves source order in every
published artifact.  Candidate, assignment, prediction, merged-prediction,
and embedding artifacts are written together so later RSI selection never
needs to rescan or decode the multi-million-row parent pool.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import heapq
import json
from pathlib import Path
from typing import Iterable, Iterator

from rsi_data import digest, json_line
from rsi_fusion import EXPERTS


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "runs/openasr_rsi_upstream_train_v1/upstream_teachers"
DEFAULT_OUTPUT = ROOT / "runs/openasr_rsi_upstream_train_v1/train_pool_1m"
DEFAULT_SEED = "rsi-train-pool-1m-v1"
DEFAULT_TARGET = 1_000_000


def rows(path: Path) -> Iterator[tuple[dict, bytes]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as stream:
        for number, payload in enumerate(stream, 1):
            if not payload.strip():
                continue
            try:
                value = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"JSON row is not an object at {path}:{number}")
            yield value, payload


def json_gzip(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("wb")
    return stream, gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0)


def close_json_gzip(pair):
    if pair is None:
        return
    stream, compressed = pair
    compressed.close()
    stream.close()


def hash_rank(seed: str, sample_id: str) -> int:
    return int.from_bytes(hashlib.sha256((seed + "\0" + sample_id).encode("utf-8")).digest(), "big")


def quotas(counts: dict[int, int], target: int) -> dict[int, int]:
    total = sum(counts.values())
    if total < target:
        raise ValueError(f"source pool has only {total} rows, target is {target}")
    floors = {cluster: (count * target) // total for cluster, count in counts.items()}
    remainder = target - sum(floors.values())
    order = sorted(counts, key=lambda cluster: (-(counts[cluster] * target % total), cluster))
    for cluster in order[:remainder]:
        floors[cluster] += 1
    return floors


def stream_pair(candidates: Path, assignments: Path) -> Iterator[tuple[dict, bytes, dict, bytes]]:
    candidate_stream = rows(candidates)
    assignment_stream = rows(assignments)
    for index, (left, right) in enumerate(zip(candidate_stream, assignment_stream)):
        candidate, candidate_payload = left
        assignment, assignment_payload = right
        if candidate.get("sample_id") != assignment.get("sample_id"):
            raise ValueError(f"candidate/assignment ID mismatch at row {index}")
        yield candidate, candidate_payload, assignment, assignment_payload
    if next(candidate_stream, None) is not None or next(assignment_stream, None) is not None:
        raise ValueError("candidate and assignment row counts differ")


def count_clusters(candidates: Path, assignments: Path, k: int) -> tuple[dict[int, int], dict[str, int]]:
    counts = collections.Counter()
    families = collections.Counter()
    rows_seen = 0
    for candidate, _, assignment, _ in stream_pair(candidates, assignments):
        try:
            cluster = int(assignment["cluster"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid cluster at row {rows_seen}") from exc
        if not 0 <= cluster < k:
            raise ValueError(f"cluster {cluster} is outside K={k}")
        counts[cluster] += 1
        families[str(candidate.get("family") or candidate.get("dataset") or "unknown")] += 1
        rows_seen += 1
    if rows_seen == 0:
        raise ValueError("empty candidate pool")
    if set(counts) != set(range(k)):
        raise ValueError(f"candidate pool does not cover every cluster: {sorted(counts)}")
    return dict(counts), dict(families)


def select_ids(candidates: Path, assignments: Path, cluster_quota: dict[int, int], seed: str) -> set[str]:
    # Each heap stores the largest rank currently retained at its root.  The
    # bounded heaps keep memory proportional to the requested 1M subset.
    heaps: dict[int, list[tuple[int, str]]] = {cluster: [] for cluster in cluster_quota}
    for candidate, _, assignment, _ in stream_pair(candidates, assignments):
        sample_id = str(candidate["sample_id"])
        cluster = int(assignment["cluster"])
        rank = hash_rank(seed, sample_id)
        heap = heaps[cluster]
        item = (-rank, sample_id)
        if len(heap) < cluster_quota[cluster]:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    selected = {sample_id for heap in heaps.values() for _, sample_id in heap}
    expected = sum(cluster_quota.values())
    if len(selected) != expected:
        raise ValueError(f"selected {len(selected)} unique IDs, expected {expected}")
    return selected


def write_subset_rows(args: argparse.Namespace, selected: set[str], output: Path) -> tuple[list[str], dict[int, int], dict[str, int]]:
    candidate_out = json_gzip(output / "train_candidates.jsonl.gz")
    assignment_out = json_gzip(output / "train_assignments.jsonl.gz")
    prediction_out = {expert: json_gzip(output / f"{expert}.jsonl.gz") for expert in EXPERTS}
    merged_out = json_gzip(output / "train_predictions.jsonl.gz")
    order: list[str] = []
    selected_clusters = collections.Counter()
    selected_families = collections.Counter()
    streams = [rows(args.candidates), rows(args.assignments), *(rows(args.predictions[expert]) for expert in EXPERTS)]
    try:
        for index, entries in enumerate(zip(*streams)):
            candidate, candidate_payload = entries[0]
            assignment, assignment_payload = entries[1]
            sample_id = str(candidate.get("sample_id") or "")
            if any(entry[0].get("sample_id") != sample_id for entry in entries):
                raise ValueError(f"prediction/sidecar ID mismatch at row {index}")
            if sample_id not in selected:
                continue
            order.append(sample_id)
            cluster = int(assignment["cluster"])
            selected_clusters[cluster] += 1
            selected_families[str(candidate.get("family") or candidate.get("dataset") or "unknown")] += 1
            candidate_out[1].write(candidate_payload)
            assignment_out[1].write(assignment_payload)
            experts = {}
            statuses = {}
            for offset, expert in enumerate(EXPERTS, 2):
                prediction, prediction_payload = entries[offset]
                prediction_out[expert][1].write(prediction_payload)
                experts[expert] = prediction.get("prediction")
                statuses[expert] = prediction.get("status")
            merged = {key: value for key, value in candidate.items()
                      if key not in ("text", "reference", "transcript", "text_raw")}
            embedding_row = len(order) - 1
            merged.update({"cluster": assignment["cluster"], "distances": assignment.get("distances"),
                           "experts": experts, "expert_status": statuses,
                           "embedding_ref": {"catalog": str(output / "embeddings/train/catalog.json"),
                                              "part": embedding_row // 2048,
                                              "offset": embedding_row % 2048}})
            merged_out[1].write((json_line(merged)).encode("utf-8"))
        for stream in streams:
            if next(stream, None) is not None:
                raise ValueError("candidate, assignment and prediction row counts differ")
    finally:
        close_json_gzip(candidate_out)
        close_json_gzip(assignment_out)
        for pair in prediction_out.values():
            close_json_gzip(pair)
        close_json_gzip(merged_out)
    if len(order) != len(selected):
        raise ValueError(f"wrote {len(order)} selected rows, expected {len(selected)}")
    return order, dict(selected_clusters), dict(selected_families)


def write_embedding_subset(args: argparse.Namespace, selected_order: list[str], output: Path) -> dict:
    catalog_path = args.embeddings.resolve()
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if catalog.get("format") != "rsi_audio_embeddings_v1" or catalog.get("status") != "complete":
        raise ValueError("source embedding catalog is incomplete")
    selected = set(selected_order)
    output_dir = output / "embeddings" / "train"
    output_dir.mkdir(parents=True, exist_ok=True)
    dimension = int(catalog["dimension"])
    vector_bytes = dimension * 2
    part_rows = 2048
    vectors: list[bytes] = []
    ids: list[str] = []
    parts = []
    selected_cursor = 0
    for part in catalog["parts"]:
        vector_path = Path(part["vectors"])
        ids_path = Path(part["ids"])
        if not vector_path.is_absolute():
            vector_path = catalog_path.parent / vector_path
        if not ids_path.is_absolute():
            ids_path = catalog_path.parent / ids_path
        if digest(vector_path) != part["vectors_sha256"] or digest(ids_path) != part["ids_sha256"]:
            raise ValueError("source embedding part checksum differs")
        if vector_path.stat().st_size != int(part["rows"]) * vector_bytes:
            raise ValueError("source embedding vector size differs from catalog")
        with gzip.open(ids_path, "rt", encoding="utf-8") as ids_stream:
            source_ids = [json.loads(line) for line in ids_stream if line.strip()]
        if len(source_ids) != int(part["rows"]):
            raise ValueError("source embedding ID count differs from catalog")
        with vector_path.open("rb") as vectors_stream:
            values = vectors_stream.read()
        for offset, sample_id in enumerate(source_ids):
            if sample_id not in selected:
                continue
            if selected_cursor >= len(selected_order) or sample_id != selected_order[selected_cursor]:
                raise ValueError("embedding catalog order differs from selected candidate order")
            start = offset * vector_bytes
            vectors.append(values[start:start + vector_bytes])
            ids.append(sample_id)
            selected_cursor += 1
            if len(ids) == part_rows:
                parts.append(write_embedding_part(output_dir, len(parts), vectors, ids, dimension))
                vectors, ids = [], []
        del values
        del source_ids
    if selected_cursor != len(selected_order):
        missing = len(selected_order) - selected_cursor
        raise ValueError(f"embedding catalog is missing {missing} selected IDs")
    if ids:
        parts.append(write_embedding_part(output_dir, len(parts), vectors, ids, dimension))
    result = {"format": "rsi_audio_embeddings_v1", "status": "complete", "scope": "train_subset_1m",
              "rows": len(selected_order), "dtype": "<f2", "dimension": dimension, "parts": parts,
              "binding": {"manifest_sha256": digest(output / "train_candidates.jsonl.gz"),
                          "parent_catalog_sha256": digest(args.embeddings)}}
    (output_dir / "catalog.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def write_embedding_part(output_dir: Path, part_index: int, vectors: list[bytes], ids: list[str], dimension: int) -> dict:
    vector_path = output_dir / f"part-{part_index:06d}.f16"
    ids_path = output_dir / f"part-{part_index:06d}.ids.jsonl.gz"
    if any(len(value) != dimension * 2 for value in vectors):
        raise ValueError("embedding vector dimension differs from catalog")
    vector_path.write_bytes(b"".join(vectors))
    pair = json_gzip(ids_path)
    try:
        for sample_id in ids:
            pair[1].write((json.dumps(sample_id, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    finally:
        close_json_gzip(pair)
    return {"start": 0, "rows": len(ids), "vectors": vector_path.name, "ids": ids_path.name,
            "vectors_sha256": digest(vector_path), "ids_sha256": digest(ids_path)}


def fix_embedding_starts(catalog: dict) -> None:
    start = 0
    for part in catalog["parts"]:
        part["start"] = start
        start += int(part["rows"])
    if start != int(catalog["rows"]):
        raise ValueError("embedding subset part coverage mismatch")
    catalog_path = Path(catalog["parts"][0]["vectors"]).parent if catalog["parts"] else None


def build(args: argparse.Namespace) -> dict:
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    k = int(args.k)
    counts, parent_families = count_clusters(args.candidates, args.assignments, k)
    cluster_quota = quotas(counts, int(args.target_rows))
    selected = select_ids(args.candidates, args.assignments, cluster_quota, args.seed)
    selected_order, selected_clusters, selected_families = write_subset_rows(args, selected, output)
    embedding_catalog = write_embedding_subset(args, selected_order, output)
    # Correct the part starts after all files have been created.
    start = 0
    for part in embedding_catalog["parts"]:
        part["start"] = start
        start += int(part["rows"])
    (output / "embeddings/train/catalog.json").write_text(json.dumps(embedding_catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    receipt = {
        "protocol": "rsi_stratified_train_pool_v1", "pool_type": "stratified_subset",
        "status": "complete", "rows": len(selected_order), "target_rows": len(selected_order),
        "frozen_parent_full_pool": True,
        "seed": args.seed, "hash": "sha256(seed + NUL + sample_id)", "k": k,
        "source": {"candidates": str(args.candidates.resolve()), "assignments": str(args.assignments.resolve()),
                   "candidates_sha256": digest(args.candidates), "assignments_sha256": digest(args.assignments),
                   "candidate_rows": sum(counts.values())},
        "selection": {"method": "cluster_proportional_largest_remainder", "parent_cluster_counts": {str(k): v for k, v in counts.items()},
                      "cluster_quotas": {str(k): v for k, v in cluster_quota.items()},
                      "selected_cluster_counts": {str(k): v for k, v in selected_clusters.items()},
                      "parent_family_counts": parent_families, "selected_family_counts": selected_families},
        "artifacts": {}, "embedding_catalog": str(output / "embeddings/train/catalog.json"),
    }
    for path in [output / "train_candidates.jsonl.gz", output / "train_assignments.jsonl.gz",
                 *(output / f"{expert}.jsonl.gz" for expert in EXPERTS), output / "train_predictions.jsonl.gz",
                 output / "embeddings/train/catalog.json"]:
        receipt["artifacts"][path.name if path.parent == output else "embeddings/catalog"] = {"path": str(path), "sha256": digest(path)}
    receipt["artifacts"]["candidates"] = receipt["artifacts"]["train_candidates.jsonl.gz"]
    receipt["artifacts"]["assignments"] = receipt["artifacts"]["train_assignments.jsonl.gz"]
    (output / "subset_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_ROOT / "train_candidates.jsonl.gz")
    parser.add_argument("--assignments", type=Path, default=DEFAULT_ROOT / "train_assignments.jsonl.gz")
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_ROOT / "embeddings/train/catalog.json")
    parser.add_argument("--predictions-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target-rows", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    args = parser.parse_args()
    args.predictions = {expert: args.predictions_dir / f"{expert}.jsonl.gz" for expert in EXPERTS}
    for path in [args.candidates, args.assignments, args.embeddings, *args.predictions.values()]:
        if not path.is_file():
            raise FileNotFoundError(path)
    receipt = build(args)
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
