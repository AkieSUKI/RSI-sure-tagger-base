#!/usr/bin/env python3
"""Write the frozen Train ROVER pseudo-label manifest for one RSI round.

``select_rsi_train.py`` already computed the weighted ROVER fields.  This
step copies only selected rows, adds the model-training text surface, and
refuses a reliability table calibrated from a proxy transcript.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


REQUIRED = (
    "label_confidence", "label_disagreement", "label_margin", "routing_probs",
    "effective_expert_reliability", "dev_reliability_score", "cluster_confidence",
    "valid_expert_fraction", "rover_quality_score", "quality_utility",
    "embedding_relevance", "mmr_redundancy", "mmr_score", "selection_method",
    "selection_rank", "selected",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--reliability", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reliability = json.loads(args.reliability.read_text(encoding="utf-8"))
    if reliability.get("basis") != "official_dev_gt":
        raise ValueError("Train labels require reliability calibrated from official Dev GT (basis=official_dev_gt)")
    rows = [json.loads(line) for line in args.selection.open(encoding="utf-8") if line.strip()]
    selected = []
    for row in rows:
        if not row.get("selected", True):
            continue
        missing = [key for key in REQUIRED if key not in row]
        if missing:
            raise ValueError(f"{row.get('sample_id')} missing selection fields: {missing}")
        label = str(row.get("label") or "").strip()
        if not label:
            raise ValueError(f"empty ROVER label for {row.get('sample_id')}")
        item = dict(row)
        item["text"] = "language English<asr_text>" + label
        item["train_target_type"] = "weighted_rover_pseudo_label"
        item["human_gt_used_for_target"] = False
        selected.append(item)
    if not selected:
        raise ValueError("selection contains no rows")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8")
    report = {
        "selection": str(args.selection), "selection_sha256": digest(args.selection),
        "reliability": str(args.reliability), "reliability_sha256": digest(args.reliability),
        "rows": len(selected), "clusters": sorted({int(row["cluster"]) for row in selected}),
        "output": str(args.output), "output_sha256": digest(args.output),
        "target": "ROVER pseudo-label; official Dev GT only calibrates expert reliability",
    }
    args.output.with_suffix(args.output.suffix + ".report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
