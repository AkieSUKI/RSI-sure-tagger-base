#!/usr/bin/env python3
"""Create a deterministic, dataset-stratified OpenASR test subset.

The full test manifest remains the canonical leaderboard manifest.  This
subset is intended for fast local iteration and uses the same row schema.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if not rows:
        raise ValueError(f"empty manifest: {path}")
    ids = [row.get("sample_id") for row in rows]
    if any(not sample_id for sample_id in ids):
        raise ValueError("every row must contain a non-empty sample_id")
    if len(set(ids)) != len(ids):
        raise ValueError("input manifest contains duplicate sample_id values")
    if any(not row.get("dataset") for row in rows):
        raise ValueError("every row must contain dataset for stratified sampling")
    return rows


def quotas(rows: list[dict[str, Any]], size: int) -> dict[str, int]:
    counts = collections.Counter(row["dataset"] for row in rows)
    if size < len(counts):
        raise ValueError("size must be at least the number of datasets")
    exact = {dataset: count * size / len(rows) for dataset, count in counts.items()}
    result = {dataset: int(value) for dataset, value in exact.items()}
    remaining = size - sum(result.values())
    order = sorted(
        counts,
        key=lambda dataset: (exact[dataset] - result[dataset], dataset),
        reverse=True,
    )
    for dataset in order[:remaining]:
        result[dataset] += 1
    return result


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261118)
    args = parser.parse_args()
    if args.size <= 0:
        raise ValueError("--size must be positive")

    rows = read_rows(args.input)
    target_quotas = quotas(rows, args.size)
    by_dataset: dict[str, list[int]] = collections.defaultdict(list)
    for index, row in enumerate(rows):
        by_dataset[row["dataset"]].append(index)

    rng = random.Random(args.seed)
    selected_indices: list[int] = []
    for dataset in sorted(by_dataset):
        indices = by_dataset[dataset]
        if target_quotas[dataset] > len(indices):
            raise ValueError(f"quota exceeds dataset size: {dataset}")
        selected_indices.extend(rng.sample(indices, target_quotas[dataset]))
    selected_indices.sort()
    selected = [rows[index] for index in selected_indices]
    if len(selected) != args.size:
        raise AssertionError(f"selected {len(selected)} rows, expected {args.size}")

    write_rows(args.output, selected)
    counts = collections.Counter(row["dataset"] for row in selected)
    hours = collections.defaultdict(float)
    for row in selected:
        hours[row["dataset"]] += float(row.get("duration_sec", 0.0) or 0.0) / 3600.0
    receipt = {
        "protocol": "openasr_rsi_v1",
        "purpose": "fast_iteration_test_subset",
        "source_manifest": str(args.input),
        "source_manifest_sha256": sha256(args.input),
        "output_manifest": str(args.output),
        "output_manifest_sha256": sha256(args.output),
        "seed": args.seed,
        "sampling": "proportional dataset-stratified random sample; output preserves source order",
        "rows": len(selected),
        "hours": sum(hours.values()),
        "datasets": dict(sorted(counts.items())),
        "dataset_hours": {key: hours[key] for key in sorted(hours)},
        "quotas": dict(sorted(target_quotas.items())),
        "note": "Use for quick iteration only; full test_all remains the leaderboard manifest.",
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
