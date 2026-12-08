#!/usr/bin/env python3
"""Create a Train ROVER pseudo-label manifest from frozen expert outputs.

Reliability must be calibrated from the official OpenASR Dev GT.  The former
``rover_proxy``/``rover_transcript`` calibration route is intentionally
removed; those fields may be retained as provenance but are never treated as
GT by this command.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from rsi_fusion import EXPERTS, calibrate_proxy, expert_vote_weights, fuse


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--calibration", choices=("official_dev_gt",), default="official_dev_gt")
    ap.add_argument("--reliability", type=Path,
                    help="frozen reliability JSON from the first label build")
    ap.add_argument("--reliability-output", type=Path,
                    help="save the first calibration table for later rounds")
    ap.add_argument("--current-weight-cap", type=float, default=None,
                    help="legacy optional cap; omitted in the fixed formal protocol")
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.input.open() if line.strip()]
    if len(rows) < 3000:
        raise ValueError(f"expected at least 3000 rows, got {len(rows)}")
    if any(len(row.get("experts", {})) != 5 for row in rows):
        raise ValueError("every row must contain all five expert outputs")
    if not args.reliability:
        raise ValueError("--reliability is required and must be calibrated from official Dev GT")
    reliability = json.loads(args.reliability.read_text(encoding="utf-8"))
    if reliability.get("basis") != "official_dev_gt":
        raise ValueError("reliability basis must be official_dev_gt; proxy references are forbidden")
    output_rows = []
    dropped = 0
    for row in rows:
        weights = expert_vote_weights(row["distances"], reliability, tau=1.0, experts=EXPERTS)
        if args.current_weight_cap is not None:
            current = "qwen3_asr_1_7b_hf"
            if not 0 < args.current_weight_cap <= 1:
                raise ValueError("--current-weight-cap must be in (0, 1]")
            if weights[current] > args.current_weight_cap:
                weights[current] = args.current_weight_cap
            total = sum(weights.values())
            weights = {key: value / total for key, value in weights.items()}
        result = fuse(row["experts"], weights)
        label = result["label"].strip()
        if not label:
            dropped += 1
            continue
        output_rows.append({
            "audio": row["audio"],
            "text": "language English<asr_text>" + label,
            "sample_id": row["sample_id"],
            "cluster": row["cluster"],
            "label": label,
            "label_confidence": result["confidence"],
            "label_margin": result["margin"],
            "label_disagreement": result["disagreement"],
            "rover_proxy": row.get("rover_proxy", ""),
            "weights": weights,
            # These fields are copied from the frozen selector when this
            # compatibility command is used after selection.  Keeping them
            # in the label manifest makes the pseudo-label audit complete.
            "routing_probs": row.get("routing_probs", {}),
            "effective_expert_reliability": row.get("effective_expert_reliability", weights),
            "dev_reliability_score": row.get("dev_reliability_score"),
            "cluster_confidence": row.get("cluster_confidence"),
            "valid_expert_fraction": row.get("valid_expert_fraction"),
            "rover_quality_score": row.get("rover_quality_score"),
            "quality_utility": row.get("quality_utility"),
            "embedding_relevance": row.get("embedding_relevance"),
            "mmr_redundancy": row.get("mmr_redundancy"),
            "mmr_score": row.get("mmr_score"),
            "selection_method": row.get("selection_method"),
            "selection_rank": row.get("selection_rank"),
            "selected": row.get("selected", True),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in output_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "input": str(args.input),
        "input_sha256": sha(args.input),
        "output": str(args.output),
        "rows": len(output_rows),
        "dropped_empty_labels": dropped,
        "experts": list(EXPERTS),
        "fusion": "word-aligned weighted confusion-network ROVER",
        "calibration": "official OpenASR Dev GT; GT is used only for cluster reliability, never as Train target",
        "reliability_source": str(args.reliability) if args.reliability else "new_calibration",
        "current_expert_weight_cap": args.current_weight_cap,
        "reliability": reliability,
    }
    report_path = args.output.with_suffix(args.output.suffix + ".report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(output_rows), "report": str(report_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
