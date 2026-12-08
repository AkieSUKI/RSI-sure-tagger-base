#!/usr/bin/env python3
"""Fuse five expert hypotheses and score them on the official Audit GT."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from rsi_fusion import EXPERTS, expert_vote_weights, fuse
from rsi_metrics import score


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
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--reliability", type=Path, required=True)
    parser.add_argument("--assignments", type=Path,
                        help="frozen test_assignments.jsonl when distances are absent")
    parser.add_argument("--metadata", type=Path,
                        help="test_metadata.jsonl sidecar for Earnings22 parent/chunk IDs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--k", type=int, default=12)
    args = parser.parse_args()

    reliability = json.loads(args.reliability.read_text(encoding="utf-8"))
    if reliability.get("basis") != "official_dev_gt":
        raise ValueError("reliability basis must be official_dev_gt")
    rows = read(args.manifest)
    if not rows:
        raise ValueError("empty Audit manifest")
    predictions = {str(r["sample_id"]): r for r in read(args.predictions)}
    assignments = {str(r["sample_id"]): r for r in read(args.assignments)} if args.assignments else {}
    metadata = {str(r["sample_id"]): r for r in read(args.metadata)} if args.metadata else {}
    if len(predictions) != len(rows):
        raise ValueError("Audit output does not exactly cover the frozen manifest")
    fused = {}
    for row in rows:
        sid = str(row["sample_id"])
        pred = predictions.get(sid)
        if pred is None:
            raise ValueError(f"missing prediction for {sid}")
        if sid in metadata:
            row.update({k: v for k, v in metadata[sid].items()
                        if k in ("parent_id", "chunk_index", "group", "source_id",
                                 "duration_sec", "pcm_float32_sha256")})
        assignment = assignments.get(sid, {})
        distances = row.get("distances") or pred.get("distances") or assignment.get("distances")
        if not isinstance(distances, list):
            raise ValueError(f"missing frozen cluster distances for Audit sample {sid}")
        experts = pred.get("experts") or pred.get("asr") or {}
        statuses = pred.get("expert_status") or pred.get("asr_status") or {}
        available = {expert: str(experts[expert] or "") for expert in EXPERTS
                     if expert in experts and statuses.get(expert, "ok") in ("ok", "empty", None)}
        weights = expert_vote_weights(distances, reliability, tau=args.tau, experts=EXPERTS)
        label = fuse(available, {e: weights[e] for e in available})["label"] if available else ""
        fused[sid] = {"sample_id": sid, "prediction": label, "status": "ok" if label else "empty"}

    report = score(rows, fused, require_nine=True)
    report.update({
        "evaluator": "five_expert_weighted_rover_audit",
        "manifest_sha256": digest(args.manifest),
        "prediction_sha256": digest(args.predictions),
        "reliability_sha256": digest(args.reliability),
        "contains_predictions": False,
        "contains_references": False,
        "public_target_domain_overfit_allowed": True,
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
