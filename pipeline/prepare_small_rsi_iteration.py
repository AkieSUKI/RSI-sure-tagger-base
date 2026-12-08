#!/usr/bin/env python3
"""Materialize the contracts for the reproducible 2k RSI iteration view.

The selected rows are produced by ``experiments/decode_v2/select_small_rsi_manifests.py``.
This command filters the frozen cluster sidecars and writes a self-contained
small-run contract without changing any production artifact.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read_rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_rows(path: Path, rows) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)
    return digest(path)


def write_json(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return digest(path)


def prepare(root: Path, source_reference: Path) -> dict:
    dev = root / "data/dev_small.jsonl"
    audit = root / "evaluator/audit_small.jsonl"
    selected = [row["sample_id"] for row in read_rows(dev)]
    audit_ids = [row["sample_id"] for row in read_rows(audit)]
    if selected != audit_ids or len(selected) != 2000 or len(set(selected)) != 2000:
        raise ValueError("small Dev and Audit must contain the same 2,000 unique rows in order")
    selected_set = set(selected)

    source_root = source_reference.parents[1]
    source_metadata = {row["sample_id"]: row for row in read_rows(source_root / "data/test_metadata.jsonl")}
    if not selected_set <= set(source_metadata):
        raise ValueError("small manifest has rows without test metadata")
    metadata_path = root / "data/test_metadata_small.jsonl"
    metadata_sha = write_rows(metadata_path, (source_metadata[sid] for sid in selected))

    assignment_root = root / "reference"
    source_dev = {row["sample_id"]: row for row in read_rows(source_reference / "dev_assignments.jsonl")}
    source_audit = {row["sample_id"]: row for row in read_rows(source_reference / "audit_assignments.jsonl")}
    if not selected_set <= set(source_dev) or not selected_set <= set(source_audit):
        raise ValueError("small manifest has rows without cluster assignments")
    dev_assignment = assignment_root / "dev_assignments.jsonl"
    audit_assignment = assignment_root / "audit_assignments.jsonl"
    dev_sha = write_rows(dev_assignment, (source_dev[sid] for sid in selected))
    audit_sha = write_rows(audit_assignment, (source_audit[sid] for sid in selected))
    # Keep descriptive aliases for callers that distinguish the sidecar from
    # the source assignment filename.
    (assignment_root / "dev_assignments_small.jsonl").write_bytes(dev_assignment.read_bytes())
    (assignment_root / "audit_assignments_small.jsonl").write_bytes(audit_assignment.read_bytes())

    source_contract = json.loads((source_reference / "cluster_contract.json").read_text())
    cluster_contract = dict(source_contract)
    cluster_contract.update({
        "version": "openasr-rsi-sure-tagger-acoustic-k12-small-dev-v1",
        "fit_scope": "filtered_dev_small",
        "dev_manifest": str((root / "data/dev_small.jsonl").resolve()),
        "dev_manifest_sha256": digest(dev),
        "audit_manifest": str((root / "evaluator/audit_small.jsonl").resolve()),
        "audit_manifest_sha256": digest(audit),
        "test_manifest_sha256": digest(audit),
        "dev_rows": len(selected),
        "audit_rows": len(selected),
        "assignment_sha256": {
            "dev_assignments": dev_sha,
            "audit_assignments": audit_sha,
        },
        "derived_from": {
            "path": str((source_reference / "cluster_contract.json").resolve()),
            "sha256": digest(source_reference / "cluster_contract.json"),
        },
    })
    cluster_path = assignment_root / "cluster_contract.json"
    cluster_sha = write_json(cluster_path, cluster_contract)
    medoids_source = source_reference / "medoids.jsonl"
    medoids = assignment_root / "medoids.jsonl"
    if not medoids.exists():
        medoids.write_bytes(medoids_source.read_bytes())

    source_input_path = source_root / "receipts/input_contract.json"
    source_input = json.loads(source_input_path.read_text())
    input_contract = dict(source_input)
    input_contract.update({
        "protocol": "openasr_rsi_small_iteration_v1",
        "dev_equals_audit": True,
        "test_manifest_sha256": digest(audit),
        "dev_manifest_sha256": digest(dev),
        "audit_manifest_sha256": digest(audit),
        "cluster_contract_sha256": cluster_sha,
        "dev": {"rows": len(selected), "path": str(dev.resolve())},
        "audit": {"rows": len(selected), "path": str(audit.resolve())},
        "small_iteration": True,
        "ready_for_training": True,
        "ready_for_lambda1": True,
        "ready_for_lambda07": True,
        "derived_from": {
            "path": str(source_input_path.resolve()),
            "sha256": digest(source_input_path),
        },
    })
    datasets = Counter(row.get("dataset", "") for row in read_rows(audit))
    duration_hours = sum(float(row.get("duration_sec", 0) or 0) for row in read_rows(audit)) / 3600
    input_contract["test"] = {
        "rows": len(selected), "hours": duration_hours,
        "datasets": dict(sorted(datasets.items())),
        "missing_recording_group_rows": {key: 0 for key in sorted(datasets)},
    }
    input_contract["artifacts"].update({
        "data/dev.jsonl": {"path": str(dev.resolve()), "sha256": digest(dev), "rows": len(selected), "small_view": True},
        "evaluator/audit_manifest.jsonl": {"path": str(audit.resolve()), "sha256": digest(audit), "rows": len(selected), "small_view": True},
        "data/test_metadata.jsonl": {"path": str(metadata_path.resolve()), "sha256": metadata_sha, "rows": len(selected), "small_view": True},
        "reference/cluster_contract.json": {"path": str(cluster_path.resolve()), "sha256": cluster_sha, "small_view": True},
        "reference/test_assignments.jsonl": {"path": str(audit_assignment.resolve()), "sha256": audit_sha, "rows": len(selected), "small_view": True},
    })
    input_path = root / "receipts/input_contract.json"
    input_sha = write_json(input_path, input_contract)
    receipt = {
        "protocol": "openasr_rsi_small_iteration_v1",
        "rows": len(selected),
        "dev_equals_audit": True,
        "dev_manifest_sha256": digest(dev),
        "audit_manifest_sha256": digest(audit),
        "dev_assignments_sha256": dev_sha,
        "audit_assignments_sha256": audit_sha,
        "cluster_contract_sha256": cluster_sha,
        "input_contract_sha256": input_sha,
    }
    write_json(root / "receipts/contracts.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-reference", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.source_reference), indent=2))


if __name__ == "__main__":
    main()
