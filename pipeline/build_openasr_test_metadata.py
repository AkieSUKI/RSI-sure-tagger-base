#!/usr/bin/env python3
"""Create the provenance sidecar for the frozen OpenASR test manifest.

The v1 test JSONL is byte frozen and contains the official references.  This
sidecar only adds recording/chunk identity used for group checks and the
Earnings22 parent-aware scorer; it never copies reference/text fields.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from rsi_data import groups as derive_groups


ROOT = Path(__file__).resolve().parents[1]
EARNINGS_SOURCE = Path(
    "/hpc_stor01/home/jiaqi.guo/src/hf_openasr/fr2/data/hf-current/source/"
    "ArtificialAnalysis--Earnings22-Cleaned-AA-chunked/"
    "earnings22_cleaned_aa_chunked_v1.jsonl"
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-manifest", type=Path,
                        default=ROOT / "runs/openasr_rsi_v1/data/test_all.jsonl")
    parser.add_argument("--earnings-source", type=Path, default=EARNINGS_SOURCE)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs/openasr_rsi_v2/input/test_metadata.jsonl")
    args = parser.parse_args()
    tests = list(read_jsonl(args.test_manifest))
    if len({r.get("sample_id") for r in tests}) != len(tests):
        raise ValueError("test manifest contains duplicate sample IDs")
    earnings = {str(r["id"]): r for r in read_jsonl(args.earnings_source)}
    rows = []
    missing_parent = []
    for source in tests:
        sid = str(source["sample_id"])
        item = {"sample_id": sid}
        # Preserve only non-GT identity fields.  These values are copied from
        # the test manifest or its official source metadata, never from text.
        for key in ("dataset", "duration_sec", "pcm_float32_sha256", "pcm_sha256"):
            if key in source:
                item[key] = source[key]
        for key in ("group", "source_id", "recording_id", "session_id", "speaker_id"):
            if source.get(key) not in (None, ""):
                item[key] = source[key]
        # Keep all conservatively derived recording identities in a sidecar.
        # ``group`` is retained for legacy consumers, while ``groups`` is the
        # canonical set used by IdentityIndex overlap checks.
        derived = sorted(derive_groups(source))
        if derived:
            item["groups"] = derived
            item.setdefault("group", derived[0])
        if source.get("dataset") == "earnings22_cleaned_aa_chunked":
            raw_id = sid.rsplit("/", 1)[-1]
            meta = earnings.get(raw_id)
            if meta is None:
                missing_parent.append(sid)
            else:
                item["parent_id"] = str(meta["parent_id"])
                item["chunk_index"] = int(meta["chunk_index"])
                item["chunk_start_seconds"] = float(meta.get("chunk_start_seconds", 0.0))
                item["chunk_end_seconds"] = float(meta.get("chunk_end_seconds", source.get("duration_sec", 0.0)))
                item["source_id"] = str(meta["parent_id"])
        # Re-derive after adding parent/source identity so Earnings22 is also
        # represented in the canonical group set.
        derived = sorted(derive_groups(item))
        if derived:
            item["groups"] = derived
            item.setdefault("group", derived[0])
        rows.append(item)
    if missing_parent:
        raise ValueError(f"missing Earnings22 parent metadata for {len(missing_parent)} rows: {missing_parent[:3]}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    if args.output.exists() and digest(args.output) != digest(tmp):
        raise ValueError(f"refusing to modify existing metadata sidecar: {args.output}")
    tmp.replace(args.output)
    report = {
        "rows": len(rows),
        "test_manifest": str(args.test_manifest),
        "test_manifest_sha256": digest(args.test_manifest),
        "earnings_source": str(args.earnings_source),
        "earnings_source_sha256": digest(args.earnings_source),
        "earnings_parent_rows": sum("parent_id" in r for r in rows),
        "missing_group_rows": sum(not r.get("groups") for r in rows),
        "group_derivation": "rsi_data.groups over source/sample/path metadata; no GT fields copied",
        "gt_fields_copied": False,
    }
    report_path = args.output.with_suffix(args.output.suffix + ".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
