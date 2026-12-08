#!/usr/bin/env python3
"""Reselect the OpenASR Train view from a frozen candidate pool.

The candidate pool is not reclustered here.  Each candidate must already have
an assignment from the current OpenASR sure-tagger contract.  Within each
cluster we rank the available rows by five-expert agreement and cluster
support, then keep a fixed quota.  Sparse clusters are kept whole and the
shortage is recorded instead of borrowing rows from another cluster.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any

from rsi_fusion import EXPERTS, edit_distance, normalized_tokens


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def agreement(row: dict[str, Any]) -> tuple[float, int]:
    texts = row.get("experts") or {}
    valid = [normalized_tokens(texts.get(expert)) for expert in EXPERTS if normalized_tokens(texts.get(expert))]
    if len(valid) < 2:
        return 0.0, len(valid)
    distances = []
    for left in range(len(valid)):
        for right in range(left + 1, len(valid)):
            denominator = max(len(valid[left]), len(valid[right]), 1)
            distances.append(edit_distance(valid[left], valid[right]) / denominator)
    disagreement = sum(distances) / len(distances)
    return 1.0 / (1.0 + disagreement), len(valid)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--per-cluster", type=int, default=300)
    parser.add_argument("--k", type=int, default=12)
    args = parser.parse_args()
    if args.per_cluster <= 0:
        raise ValueError("--per-cluster must be positive")

    candidates = read_rows(args.candidates)
    assignments = read_rows(args.assignments)
    if len(candidates) != len(assignments):
        raise ValueError(f"candidate/assignment length mismatch: {len(candidates)} vs {len(assignments)}")

    groups: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_ids: set[str] = set()
    for row, assignment in zip(candidates, assignments):
        sample_id = str(row.get("sample_id") or "")
        if not sample_id or sample_id in seen_ids:
            raise ValueError(f"missing or duplicate candidate sample_id: {sample_id}")
        if sample_id != str(assignment.get("sample_id") or ""):
            raise ValueError(f"assignment ID mismatch: {sample_id} vs {assignment.get('sample_id')}")
        cluster = int(assignment["cluster"])
        if not 0 <= cluster < args.k:
            raise ValueError(f"cluster outside K={args.k}: {cluster}")
        row = dict(row)
        row["cluster"] = cluster
        row["distances"] = assignment.get("distances")
        row["support"] = float(assignment.get("support") or 0.0)
        row["margin"] = assignment.get("margin")
        score, valid = agreement(row)
        row["expert_agreement"] = round(score, 8)
        row["valid_expert_count"] = valid
        row["selection_score"] = round(score * min(valid / len(EXPERTS), 1.0) * (0.5 + 0.5 * min(row["support"], 1.0)), 8)
        seen_ids.add(sample_id)
        groups[cluster].append(row)

    selected: list[dict[str, Any]] = []
    available: dict[str, int] = {}
    selected_counts: dict[str, int] = {}
    shortages: dict[str, int] = {}
    for cluster in range(args.k):
        rows = groups.get(cluster, [])
        rows.sort(key=lambda row: (-float(row["selection_score"]), -float(row["expert_agreement"]), float(row.get("duration_sec") or 0.0), str(row["sample_id"])))
        chosen = rows[:args.per_cluster]
        selected.extend(chosen)
        available[str(cluster)] = len(rows)
        selected_counts[str(cluster)] = len(chosen)
        shortages[str(cluster)] = max(args.per_cluster - len(rows), 0)
    selected.sort(key=lambda row: (int(row["cluster"]), str(row["sample_id"])))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "method": "current sure-tagger cluster assignment + per-cluster expert-agreement ranking",
        "candidate_manifest": str(args.candidates),
        "candidate_manifest_sha256": sha256(args.candidates),
        "assignment_manifest": str(args.assignments),
        "assignment_manifest_sha256": sha256(args.assignments),
        "output_manifest": str(args.output),
        "output_manifest_sha256": sha256(args.output),
        "k": args.k,
        "target_per_cluster": args.per_cluster,
        "candidate_rows": len(candidates),
        "selected_rows": len(selected),
        "available_by_cluster": available,
        "selected_by_cluster": selected_counts,
        "shortage_by_cluster": shortages,
        "ranking": "selection_score = expert_agreement * valid_expert_fraction * (0.5 + 0.5 * cluster_support)",
        "tie_break": "higher agreement, shorter duration, sample_id",
        "note": "This is a reselection from the existing bootstrap candidate pool; it is not yet an official OpenASR train-split rebuild.",
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
