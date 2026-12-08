#!/usr/bin/env python3
"""Freeze the external RSI source globs and their resolved file inventory.

The inventory is provenance only.  Evidence archives are not treated as an
Audit manifest, and merged ``rover_transcript`` values are not treated as
human references.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_EVIDENCE_GLOB = (
    "/aistor/hpc_stor01/home/tao.liu01/codes/asr/sure-tagger/"
    "workspace/local_results/english_rover_selection4_20261030/"
    "labels_*/evidence.tar"
)
DEFAULT_MERGED_GLOB = (
    "/aistor/hpc_stor01/home/tao.liu01/codes/asr/sure-tagger/"
    "workspace/runs/english_acoustic_full_20261017/merged/*.jsonl.gz"
)


def file_stats(paths: list[str]) -> dict[str, object]:
    return {"files": len(paths), "bytes": sum(Path(p).stat().st_size for p in paths)}


def small_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence-glob", default=DEFAULT_EVIDENCE_GLOB)
    parser.add_argument("--merged-glob", default=DEFAULT_MERGED_GLOB)
    parser.add_argument("--model", type=Path,
                        default=Path("/hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models/Qwen3-ASR-1.7B"))
    args = parser.parse_args()

    evidence = sorted(glob.glob(args.evidence_glob))
    merged = sorted(glob.glob(args.merged_glob))
    if not evidence:
        raise SystemExit(f"no evidence archives matched: {args.evidence_glob}")
    if not merged:
        raise SystemExit(f"no merged files matched: {args.merged_glob}")
    model_files = {}
    for name in ("config.json", "model.safetensors.index.json"):
        path = args.model / name
        if path.exists():
            model_files[name] = {
                "bytes": path.stat().st_size,
                "sha256": small_sha(path),
            }
    data = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Frozen source provenance for large RSI five-round preparation",
        "sources": {
            "evidence_archives": {
                "glob": args.evidence_glob,
                **file_stats(evidence),
                "paths": evidence,
                "note": "Evidence is source material only; it does not provide isolated Audit GT.",
            },
            "merged_jsonl_gz": {
                "glob": args.merged_glob,
                **file_stats(merged),
                "paths": merged,
                "note": "Merged rows provide expert hypotheses and weak rover_proxy labels.",
            },
        },
        "model": {
            "path": str(args.model),
            "exists": args.model.is_dir(),
            "files": model_files,
            "official_repo": "Qwen/Qwen3-ASR-1.7B",
        },
        "gates": {
            "audit_manifest": {"path": "evaluator/audit_manifest.jsonl", "required": True},
            "dev_reliability": {"path": "data/dev_reliability.json", "required": True},
            "blind_manifest": {"path": "evaluator/blind_manifest.jsonl", "required_before_final_blind": True},
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({name: {key: value for key, value in item.items() if key != "paths"}
                      for name, item in data["sources"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
