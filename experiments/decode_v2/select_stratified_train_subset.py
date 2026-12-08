#!/usr/bin/env python3
"""Create a deterministic cluster-stratified subset of the frozen Train pool.

The selector uses the frozen K=12 assignment as the stratum.  Within each
cluster it keeps the samples with the smallest SHA256(seed, cluster,
sample_id) values.  This gives an exact target size, preserves the original
manifest order in the outputs, and can be repeated without a random-state
file.  Candidate, assignment, and predecoded prediction rows are copied as
their original JSONL records so their provenance remains byte-stable.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import heapq
import json
import math
import os
from pathlib import Path


def open_text(path):
    path = Path(path)
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open("rt", encoding="utf-8")


def open_binary_gzip(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return gzip.open(path, "wb", compresslevel=1)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def json_row(line, path, line_number):
    try:
        row = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
    if not isinstance(row, dict):
        raise ValueError(f"row at {path}:{line_number} is not an object")
    return row


def iter_pairs(candidates, assignments):
    with open_text(candidates) as candidate_stream, open_text(assignments) as assignment_stream:
        for line_number, (candidate_line, assignment_line) in enumerate(
                zip(candidate_stream, assignment_stream), 1):
            candidate = json_row(candidate_line, candidates, line_number)
            assignment = json_row(assignment_line, assignments, line_number)
            candidate_id = candidate.get("sample_id")
            if not candidate_id or assignment.get("sample_id") != candidate_id:
                raise ValueError(f"candidate/assignment IDs differ at row {line_number}")
            cluster = assignment.get("cluster")
            if type(cluster) is not int or cluster < 0:
                raise ValueError(f"invalid cluster at row {line_number}: {cluster!r}")
            yield line_number, candidate_line, assignment_line, candidate, assignment
        extra_candidate = next(candidate_stream, None)
        extra_assignment = next(assignment_stream, None)
        if extra_candidate is not None or extra_assignment is not None:
            raise ValueError("candidate and assignment row counts differ")


def sample_key(seed, cluster, sample_id):
    payload = f"{seed}\0{cluster}\0{sample_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest(), "big")


def proportional_quotas(counts, target):
    total = sum(counts.values())
    if not total or target > total:
        raise ValueError(f"target size {target} exceeds candidate rows {total}")
    exact = {cluster: count * target / total for cluster, count in counts.items()}
    quotas = {cluster: int(math.floor(value)) for cluster, value in exact.items()}
    remainder = target - sum(quotas.values())
    order = sorted(counts, key=lambda cluster: (-(exact[cluster] - quotas[cluster]), cluster))
    for cluster in order[:remainder]:
        quotas[cluster] += 1
    return quotas


def select_ids(candidates, assignments, quotas, seed):
    # Each heap stores (-hash, sample_id).  Its root is the currently largest
    # hash, so replacing the root retains the quota smallest hashes.
    heaps = {cluster: [] for cluster in quotas}
    for number, _candidate_line, _assignment_line, candidate, assignment in iter_pairs(candidates, assignments):
        cluster = assignment["cluster"]
        if cluster not in heaps:
            raise ValueError(f"cluster {cluster} was absent from the quota calculation")
        quota = quotas[cluster]
        if quota == 0:
            continue
        sample_id = candidate["sample_id"]
        key = sample_key(seed, cluster, sample_id)
        item = (-key, sample_id)
        heap = heaps[cluster]
        if len(heap) < quota:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
        if number % 1_000_000 == 0:
            print(json.dumps({"event": "selection_scan", "rows": number}), flush=True)
    selected = {sample_id for heap in heaps.values() for _negative_key, sample_id in heap}
    expected = sum(quotas.values())
    if len(selected) != expected:
        raise ValueError(f"selected IDs are not unique: {len(selected)} != {expected}")
    return selected


def write_subset(candidates, assignments, predictions, output_dir, selected):
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_output = output_dir / "train_candidates_1m.jsonl.gz"
    assignment_output = output_dir / "train_assignments_1m.jsonl.gz"
    prediction_output = output_dir / "train_predictions_1m.jsonl.gz"
    metadata_output = output_dir / "train_metadata_1m.jsonl"
    selected_families = collections.Counter()
    written = 0
    selected_prediction_ids = set()
    with open_binary_gzip(candidate_output) as candidate_stream, open_binary_gzip(assignment_output) as assignment_stream:
        for _number, candidate_line, assignment_line, candidate, assignment in iter_pairs(candidates, assignments):
            if candidate["sample_id"] not in selected:
                continue
            candidate_stream.write(candidate_line.encode("utf-8"))
            assignment_stream.write(assignment_line.encode("utf-8"))
            selected_families[str(candidate.get("family", "<missing>"))] += 1
            written += 1
    with open_binary_gzip(prediction_output) as prediction_stream:
        with open_text(predictions) as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                row = json_row(line, predictions, line_number)
                sample_id = row.get("sample_id")
                if sample_id not in selected:
                    continue
                if sample_id in selected_prediction_ids:
                    raise ValueError(f"duplicate prediction ID: {sample_id}")
                prediction_stream.write(line.encode("utf-8"))
                selected_prediction_ids.add(sample_id)
                if len(selected_prediction_ids) % 100_000 == 0:
                    print(json.dumps({"event": "prediction_scan", "rows": len(selected_prediction_ids)}), flush=True)
    if written != len(selected):
        raise ValueError(f"candidate subset has {written} rows, expected {len(selected)}")
    if selected_prediction_ids != selected:
        missing = len(selected - selected_prediction_ids)
        extra = len(selected_prediction_ids - selected)
        raise ValueError(f"prediction subset mismatch: missing={missing}, extra={extra}")
    metadata_output.write_text("", encoding="utf-8")
    metadata_report = {
        "candidate_manifest_sha256": digest(candidate_output),
        "output_sha256": digest(metadata_output),
        "sidecar_rows": 0,
        "basis": "identity-preserving subset with no group metadata rows in the parent sidecar",
    }
    metadata_report_path = metadata_output.with_name(metadata_output.name + ".report.json")
    metadata_report_path.write_text(json.dumps(metadata_report, indent=2) + "\n", encoding="utf-8")
    return {
        "candidate": candidate_output,
        "assignment": assignment_output,
        "prediction": prediction_output,
        "metadata": metadata_output,
        "metadata_report": metadata_report_path,
        "rows": written,
        "families": dict(selected_families),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-rows", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=20261118)
    args = parser.parse_args()

    counts = collections.Counter()
    families = collections.Counter()
    total = 0
    for number, _candidate_line, _assignment_line, candidate, assignment in iter_pairs(args.candidates, args.assignments):
        counts[assignment["cluster"]] += 1
        families[str(candidate.get("family", "<missing>"))] += 1
        total += 1
        if number % 1_000_000 == 0:
            print(json.dumps({"event": "count_scan", "rows": number}), flush=True)
    quotas = proportional_quotas(counts, args.target_rows)
    print(json.dumps({"event": "quotas", "total": total, "quotas": quotas}), flush=True)
    selected = select_ids(args.candidates, args.assignments, quotas, args.seed)
    artifacts = write_subset(args.candidates, args.assignments, args.predictions,
                             args.output_dir, selected)
    receipt = {
        "protocol": "openasr_rsi_stratified_train_subset_v1",
        "status": "stratified_subset_prepared",
        "pool_type": "stratified_subset",
        "stratification": "frozen_train_assignment_cluster",
        "seed": args.seed,
        "target_rows": args.target_rows,
        "rows": artifacts["rows"],
        "original_order_preserved": True,
        "selection": "smallest SHA256(seed, cluster, sample_id) per cluster",
        "parent_candidates": str(args.candidates.resolve()),
        "parent_candidates_sha256": digest(args.candidates),
        "parent_assignments": str(args.assignments.resolve()),
        "parent_assignments_sha256": digest(args.assignments),
        "parent_predictions": str(args.predictions.resolve()),
        "parent_predictions_sha256": digest(args.predictions),
        "parent_rows": total,
        "parent_clusters": dict(sorted(counts.items())),
        "parent_families": dict(sorted(families.items())),
        "quotas": dict(sorted(quotas.items())),
        "subset_clusters": {},
        "subset_families": artifacts["families"],
        "artifacts": {
            "candidates": {"path": str(artifacts["candidate"].resolve()), "sha256": digest(artifacts["candidate"])},
            "assignments": {"path": str(artifacts["assignment"].resolve()), "sha256": digest(artifacts["assignment"])},
            "predictions": {"path": str(artifacts["prediction"].resolve()), "sha256": digest(artifacts["prediction"])},
            "metadata": {"path": str(artifacts["metadata"].resolve()), "sha256": digest(artifacts["metadata"])},
            "metadata_report": {"path": str(artifacts["metadata_report"].resolve()), "sha256": digest(artifacts["metadata_report"])},
        },
    }
    # Fill exact selected cluster counts from the assignment output.
    subset_clusters = collections.Counter()
    for _number, _candidate_line, _assignment_line, _candidate, assignment in iter_pairs(
            artifacts["candidate"], artifacts["assignment"]):
        subset_clusters[assignment["cluster"]] += 1
    receipt["subset_clusters"] = dict(sorted(subset_clusters.items()))
    if sum(subset_clusters.values()) != args.target_rows:
        raise ValueError("subset cluster counts do not sum to target")
    receipt_path = args.output_dir / "subset_receipt.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "complete", "receipt": str(receipt_path), "rows": artifacts["rows"]}), flush=True)


if __name__ == "__main__":
    main()
