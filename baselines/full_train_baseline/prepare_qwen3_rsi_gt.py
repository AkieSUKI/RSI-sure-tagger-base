#!/usr/bin/env python3
"""Join the frozen RSI candidate pool with its official supervised text.

The candidate pool deliberately contains no target text.  Each row carries the
source shard and one-based source row, so this script can reconstruct the
supervised target without reordering the frozen four-domain pool.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import TextIO


def resolve(path: str) -> Path:
    p = Path(path)
    if p.exists():
        return p
    if str(p).startswith("/hpc_stor"):
        alias = Path("/aistor") / str(p).lstrip("/")
        if alias.exists():
            return alias
    raise FileNotFoundError(path)


def open_text(path: Path) -> TextIO:
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open("rt", encoding="utf-8")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_row(candidate: dict, source: dict, out: TextIO) -> None:
    if candidate.get("sample_id") != source.get("id"):
        raise ValueError(f"sample_id mismatch: {candidate.get('sample_id')} != {source.get('id')}")
    if candidate.get("pcm_float32_sha256") != source.get("pcm_float32_sha256"):
        raise ValueError(f"PCM hash mismatch for {candidate.get('sample_id')}")
    if not isinstance(source.get("text"), str) or not source["text"].strip():
        raise ValueError(f"empty supervised target for {candidate.get('sample_id')}")
    expected_text_hash = source.get("text_sha256")
    if expected_text_hash:
        actual_text_hash = hashlib.sha256(source["text"].encode("utf-8")).hexdigest()
        if actual_text_hash != expected_text_hash:
            raise ValueError(f"text hash mismatch for {candidate.get('sample_id')}")
    row = {
        "id": candidate["sample_id"],
        "audio": candidate.get("audio") or candidate.get("source_audio"),
        "source_audio": candidate.get("source_audio"),
        "audio_container": candidate.get("audio_container"),
        "audio_byte_offset": candidate.get("audio_byte_offset"),
        "audio_format": candidate.get("audio_format"),
        "start_sample_16k": candidate.get("start_sample_16k", 0),
        "end_sample_16k": candidate.get("end_sample_16k"),
        "sample_rate": candidate.get("sample_rate"),
        "channel_policy": candidate.get("channel_policy", "mono"),
        "preprocessing_id": candidate.get("preprocessing_id"),
        "pcm_float32_sha256": candidate.get("pcm_float32_sha256"),
        "duration_sec": candidate.get("duration_sec"),
        "text": "language English<asr_text>" + source["text"],
        "prompt": "",
    }
    out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--marker", required=True)
    args = ap.parse_args()
    candidates = resolve(args.candidates)
    output = Path(args.output)
    marker = Path(args.marker)
    if marker.exists():
        print(f"[prepare] already complete: {marker}", flush=True)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".partial")
    if tmp.exists():
        tmp.unlink()
    count = 0
    current_path = None
    current_stream = None
    current_index = 0
    source_hash = None
    try:
        with gzip.open(candidates, "rt", encoding="utf-8") as source_candidates, tmp.open("w", encoding="utf-8") as out:
            for line in source_candidates:
                candidate = json.loads(line)
                source_path = resolve(candidate["source_manifest"])
                if source_path != current_path:
                    if current_stream is not None:
                        current_stream.close()
                    current_path = source_path
                    source_hash = digest(source_path)
                    expected = candidate.get("source_manifest_sha256")
                    if expected and source_hash != expected:
                        raise ValueError(f"source shard hash mismatch: {source_path}")
                    current_stream = open_text(source_path)
                    current_index = 0
                wanted = int(candidate["source_record_index"])
                if wanted < current_index:
                    raise ValueError(f"candidate order regressed at {candidate['sample_id']}")
                source = None
                while current_index < wanted:
                    item = current_stream.readline()
                    if not item:
                        raise ValueError(f"source row missing at {source_path}:{wanted}")
                    current_index += 1
                    source = json.loads(item)
                if source is None:
                    raise ValueError(f"source row unavailable at {source_path}:{wanted}")
                write_row(candidate, source, out)
                count += 1
                if count % 100000 == 0:
                    print(json.dumps({"rows": count, "source": str(source_path)}), flush=True)
        if current_stream is not None:
            current_stream.close()
        os.replace(tmp, output)
        receipt = {
            "status": "complete",
            "rows": count,
            "candidate_path": str(candidates),
            "candidate_sha256": digest(candidates),
            "output": str(output),
            "output_sha256": digest(output),
        }
        marker.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt), flush=True)
    except Exception:
        if current_stream is not None:
            current_stream.close()
        if tmp.exists():
            tmp.unlink()
        raise


if __name__ == "__main__":
    main()
