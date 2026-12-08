#!/usr/bin/env python3
"""Prepare the proxy-GT inputs requested for the large five-round runner.

This intentionally uses ``rover_proxy``/``rover_transcript`` as the reference
because that is the declared experiment protocol for this run.  The resulting
Audit manifest is kept under ``evaluator/`` and its provenance is recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from rsi_fusion import calibrate_proxy


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--audit-train", type=Path, required=True)
    parser.add_argument("--audit-extra", type=Path, required=True)
    parser.add_argument("--audit-train-items", type=int, default=380)
    parser.add_argument("--audit-items", type=int, default=500)
    args = parser.parse_args()

    calibration = read_rows(args.calibration)
    if len(calibration) < 100:
        raise ValueError("proxy calibration pool is too small")
    reliability = calibrate_proxy(calibration, k=12)
    reliability["reference_protocol"] = "rover_transcript_as_GT"
    reliability["calibration_manifest"] = str(args.calibration)
    reliability["calibration_manifest_sha256"] = digest(args.calibration)
    reliability_path = args.run_root / "data" / "dev_reliability.json"
    reliability_path.parent.mkdir(parents=True, exist_ok=True)
    reliability_path.write_text(json.dumps(reliability, indent=2, ensure_ascii=False) + "\n")
    calibration_copy = args.run_root / "data" / "proxy_calibration.jsonl"
    shutil.copyfile(args.calibration, calibration_copy)

    audit_train = read_rows(args.audit_train)
    audit_extra = read_rows(args.audit_extra)
    if len(audit_train) < args.audit_train_items:
        raise ValueError("audit train source is too small")
    if len(audit_extra) + args.audit_train_items < args.audit_items:
        raise ValueError("audit sources do not contain enough rows")
    # Stable hash ordering avoids depending on the historical shard order.
    audit_train.sort(key=lambda row: hashlib.sha256(row["sample_id"].encode()).hexdigest())
    selected = audit_train[:args.audit_train_items] + audit_extra
    selected = selected[:args.audit_items]
    ids = [row["sample_id"] for row in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate Audit sample IDs")
    manifest = []
    for row in selected:
        reference = str(row.get("rover_proxy") or row.get("rover_transcript") or "").strip()
        if not reference:
            raise ValueError(f"missing rover reference: {row['sample_id']}")
        audio = str(row["audio"])
        if audio.startswith("/aistor/") and not Path(audio).exists() and Path(audio[6:]).exists():
            audio = audio[6:]
        if not Path(audio).exists():
            raise FileNotFoundError(audio)
        manifest.append({
            "sample_id": row["sample_id"],
            "audio": audio,
            "text": reference,
            "reference": reference,
            "duration_sec": row.get("duration_sec"),
            "cluster": row.get("cluster"),
            "source_manifest": str(args.audit_train if row in audit_train else args.audit_extra),
            "reference_type": "rover_transcript",
        })
    evaluator = args.run_root / "evaluator"
    evaluator.mkdir(parents=True, exist_ok=True)
    manifest_path = evaluator / "audit_manifest.jsonl"
    repo_root = args.run_root.parent.parent.resolve()
    # The host launcher mounts the repository at /workspace/rsi.  Store audio
    # paths relative to the evaluator directory so that the same manifest
    # resolves inside that mount and when inspected on the host.
    for row in manifest:
        audio_path = Path(row["audio"]).resolve()
        try:
            row["audio"] = os.path.relpath(audio_path, evaluator.resolve())
        except ValueError:
            raise ValueError(f"Audit audio is outside repository mount: {audio_path}")
    manifest_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest))
    provenance = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_protocol": "rover_transcript_as_GT",
        "items": len(manifest),
        "sources": {
            "calibration": {"path": str(args.calibration), "sha256": digest(args.calibration), "items": len(calibration)},
            "audit_train": {"path": str(args.audit_train), "sha256": digest(args.audit_train), "items": len(audit_train)},
            "audit_extra": {"path": str(args.audit_extra), "sha256": digest(args.audit_extra), "items": len(audit_extra)},
        },
        "manifest": {"path": str(manifest_path), "sha256": digest(manifest_path)},
        "reliability": {"path": str(reliability_path), "sha256": digest(reliability_path)},
        "selection": {"audit_train_items": args.audit_train_items, "audit_extra_items": len(manifest) - args.audit_train_items},
    }
    (evaluator / "audit_manifest.provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"audit_items": len(manifest), "reliability_rows": reliability["rows"],
                      "manifest": str(manifest_path), "reliability": str(reliability_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
