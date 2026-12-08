#!/usr/bin/env python3
"""Create deterministic small Dev and Audit views for RSI iteration.

The two views intentionally contain the same 2,000 verified rows. This makes a
small calibration/evaluation loop possible without inventing Audit rows that
were absent from the selected Dev slice. The receipt marks this experimental
``dev_equals_audit`` contract explicitly. Production manifests remain untouched.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    ids = [row.get("sample_id") for row in rows]
    if any(not isinstance(sample_id, str) or not sample_id for sample_id in ids):
        raise ValueError(f"missing sample_id in {path}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate sample_id in {path}")
    return rows


def _quota(counts: Counter[str], size: int) -> dict[str, int]:
    if size < len(counts):
        raise ValueError("size must cover every dataset")
    exact = {dataset: count * size / sum(counts.values()) for dataset, count in counts.items()}
    result = {dataset: int(value) for dataset, value in exact.items()}
    remainder = size - sum(result.values())
    order = sorted(counts, key=lambda dataset: (exact[dataset] - result[dataset], dataset), reverse=True)
    for dataset in order[:remainder]:
        result[dataset] += 1
    return result


def _select(rows: list[dict], size: int, seed: str) -> list[dict]:
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        dataset = str(row.get("dataset") or "")
        if not dataset:
            raise ValueError("every row must contain dataset")
        by_dataset[dataset].append(row)
    quotas = _quota(Counter({key: len(value) for key, value in by_dataset.items()}), size)
    selected = []
    # Duration strata plus a stable SHA tie-breaker avoids selecting only one
    # duration regime while remaining independent of Python's random module.
    for dataset in sorted(by_dataset):
        group = sorted(
            by_dataset[dataset],
            key=lambda row: (float(row.get("duration_sec", 0.0) or 0.0), row["sample_id"]),
        )
        take = quotas[dataset]
        for rank in range(take):
            lo = rank * len(group) // take
            hi = (rank + 1) * len(group) // take
            candidates = group[lo:hi] or [group[min(lo, len(group) - 1)]]
            selected.append(min(candidates, key=lambda row: hashlib.sha256(
                (seed + "\0" + row["sample_id"]).encode("utf-8")).hexdigest()))
    # Preserve the source Dev order. The same order is used for the Audit view.
    positions = {row["sample_id"]: index for index, row in enumerate(rows)}
    return sorted(selected, key=lambda row: positions[row["sample_id"]])


def _write(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return digest(path)


def create(dev: Path, audit: Path, output: Path, size: int, seed: str) -> dict:
    if size < 1:
        raise ValueError("size must be positive")
    if output.exists():
        raise FileExistsError(output)
    dev_rows = read_rows(dev)
    audit_rows = read_rows(audit)
    audit_by_id = {row["sample_id"]: row for row in audit_rows}
    if not set(row["sample_id"] for row in dev_rows) < set(audit_by_id):
        raise ValueError("source Dev must be a strict subset of source Audit")
    selected = _select(dev_rows, size, seed)
    selected_ids = {row["sample_id"] for row in selected}
    audit_selected = [audit_by_id[row["sample_id"]] for row in selected]
    if any(left != right for left, right in zip(selected, audit_selected)):
        raise ValueError("Dev and Audit source rows differ for selected IDs")
    dev_path = output / "data/dev_small.jsonl"
    audit_path = output / "evaluator/audit_small.jsonl"
    dev_sha = _write(dev_path, selected)
    audit_sha = _write(audit_path, audit_selected)
    counts = Counter(row["dataset"] for row in selected)
    duration = sum(float(row.get("duration_sec", 0.0) or 0.0) for row in selected)
    receipt = {
        "protocol": "rsi_small_iteration_v1",
        "purpose": "small_dev_and_audit_iteration",
        "dev_equals_audit": True,
        "rows": size,
        "duration_sec": duration,
        "datasets": dict(sorted(counts.items())),
        "seed": seed,
        "sampling": "dataset proportional quotas, duration strata, SHA256(seed + NUL + sample_id), source Dev order",
        "source_dev": {"path": str(dev.resolve()), "rows": len(dev_rows), "sha256": digest(dev)},
        "source_audit": {"path": str(audit.resolve()), "rows": len(audit_rows), "sha256": digest(audit)},
        "dev": {"path": str(dev_path.resolve()), "sha256": dev_sha},
        "audit": {"path": str(audit_path.resolve()), "sha256": audit_sha},
        "selected_ids_sha256": hashlib.sha256("\n".join(row["sample_id"] for row in selected).encode()).hexdigest(),
        "unique_sample_ids": len(selected_ids),
    }
    (output / "receipts").mkdir(parents=True, exist_ok=True)
    (output / "receipts/small_iteration.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=2000)
    parser.add_argument("--seed", default="rsi-small-v1")
    args = parser.parse_args()
    print(json.dumps(create(args.dev, args.audit, args.output, args.size, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
