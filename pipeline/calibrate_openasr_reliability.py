#!/usr/bin/env python3
"""Calibrate expert-by-cluster reliability from the official Dev GT.

The resulting table is consumed by ``select_rsi_train.py``.  Unlike the old
proxy helper this command requires a GT-bearing Dev manifest and explicitly
marks the result as ``official_dev_gt``; it never falls back to
``rover_proxy``/``rover_transcript``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from rsi_fusion import EXPERTS
from rsi_metrics import calibrate


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--dev-predictions", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, help="frozen test_assignments.jsonl when manifest/predictions omit cluster")
    parser.add_argument("--metadata", type=Path, help="test_metadata.jsonl sidecar for parent/chunk identity")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--prior-samples", type=float, default=20.0)
    args = parser.parse_args()
    dev = read(args.dev_manifest)
    prediction_rows = read(args.dev_predictions)
    prediction_ids = [str(row.get("sample_id") or "") for row in prediction_rows]
    if any(not sample_id for sample_id in prediction_ids) or len(set(prediction_ids)) != len(prediction_ids):
        raise ValueError("Dev predictions contain missing or duplicate sample IDs")
    dev_ids = {str(row.get("sample_id") or "") for row in dev}
    if set(prediction_ids) != dev_ids:
        raise ValueError("Dev predictions must exactly cover the frozen Dev manifest")
    predictions = {str(row.get("sample_id")): row for row in prediction_rows}
    assignments = {str(row.get("sample_id")): row for row in read(args.assignments)} if args.assignments else {}
    metadata = {str(row.get("sample_id")): row for row in read(args.metadata)} if args.metadata else {}
    if not dev:
        raise ValueError("empty Dev manifest")
    rows = []
    prediction_maps = {expert: {} for expert in EXPERTS}
    for source in dev:
        sample_id = str(source.get("sample_id") or "")
        if not sample_id or "text" not in source and "reference" not in source:
            raise ValueError("Dev manifest must contain official GT in text/reference")
        pred = predictions.get(sample_id)
        if pred is None:
            raise ValueError(f"missing expert prediction for Dev sample {sample_id}")
        experts = pred.get("experts") or pred.get("asr") or {}
        statuses = pred.get("expert_status") or pred.get("asr_status") or {}
        if not all(expert in experts for expert in EXPERTS):
            raise ValueError(f"Dev sample {sample_id} lacks all five expert outputs")
        row = {
            "sample_id": sample_id,
            "cluster": int(source.get("cluster", pred.get("cluster", (assignments.get(sample_id) or {}).get("cluster", -1)))),
            "reference": source.get("reference", source.get("text")),
        }
        if sample_id in metadata:
            row.update({k: v for k, v in metadata[sample_id].items()
                        if k in ("parent_id", "chunk_index", "group", "source_id", "duration_sec", "pcm_float32_sha256")})
        # Keep the official Dev metadata needed by the parent-aware scorer.
        for key in ("dataset", "duration_sec", "parent_id", "chunk_index", "group", "source_id", "pcm_float32_sha256"):
            if key in source:
                row[key] = source[key]
        rows.append(row)
        for expert in EXPERTS:
            prediction_maps[expert][sample_id] = {
                "sample_id": sample_id,
                "prediction": str(experts[expert] or ""),
                "status": statuses.get(expert, "ok"),
            }
    if any(not 0 <= int(row["cluster"]) < args.k for row in rows):
        raise ValueError("Dev predictions must carry frozen K=12 cluster assignments")
    result = calibrate(rows, prediction_maps, EXPERTS, k=args.k,
                       temperature=args.temperature, prior_samples=args.prior_samples)
    result.update({
        "basis": "official_dev_gt",
        "reference_protocol": "filtered Dev calibration; full public Audit evaluation",
        "dev_manifest": str(args.dev_manifest),
        "dev_manifest_sha256": digest(args.dev_manifest),
        "dev_predictions": str(args.dev_predictions),
        "dev_predictions_sha256": digest(args.dev_predictions),
        "cluster_assignments_sha256": digest(args.assignments) if args.assignments else None,
        "gt_is_public": True,
        "audit_is_same_manifest": False,
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "rows": len(rows), "basis": result["basis"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
