#!/usr/bin/env python3
"""Select a large group-disjoint Train pool after a frozen K=12 assignment.

Dev GT is supplied separately. This script never treats rover_proxy as Dev GT
and never creates an Audit/Blind manifest, because those sets are black-box.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import glob
import hashlib
import io
import json
import re
import struct
import wave
from pathlib import Path


EXPERTS = ("canary_qwen_2_5b", "qwen3_asr_1_7b_hf", "hojo_asr_v1", "ark_asr_3b", "parakeet_tdt_0_6b_v2")


def canonical(value: str) -> str:
    return value[6:] if value.startswith("/aistor/") else value


def group(row: dict) -> str:
    src = row.get("source") or {}
    audio = row.get("audio_source") or {}
    path = canonical(src.get("audio_path") or audio.get("source_path") or src.get("path") or row.get("audio") or "")
    dataset = str(src.get("dataset_name") or row.get("dataset") or "")
    stem = Path(path).stem
    if "voxpopuli" in (dataset + " " + path).lower():
        return "voxpopuli|" + re.sub(r"_[a-z]{2}_\d+$", "", stem)
    match = re.search(r"(\d+)[-_](\d+)[-_](\d+)$", stem)
    if match and "libri" in (dataset + " " + path).lower():
        return "librispeech|" + match[1] + "-" + match[2]
    return "recording|" + path


def iter_rows(paths):
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if line.strip():
                    yield path, line_no, json.loads(line)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def extract_segment(row: dict, audio_dir: Path) -> dict:
    locator = row["ark_path"]
    path, offset = locator.rsplit(":", 1)
    with open(canonical(path), "rb") as stream:
        stream.seek(int(offset))
        header = stream.read(12)
        if header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError("ARK offset is not RIFF/WAVE")
        size = struct.unpack("<I", header[4:8])[0] + 8
        data = header + stream.read(size - 12)
    with wave.open(io.BytesIO(data), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 16000, 2):
            raise ValueError("unexpected PCM geometry")
        duration = wav.getnframes() / wav.getframerate()
        pcm = wav.readframes(wav.getnframes())
    if abs(duration - float(row["duration_sec"])) > 0.025:
        raise ValueError("duration mismatch")
    pcm_hash = hashlib.sha256(pcm).hexdigest()
    if row.get("pcm16_sha256") and pcm_hash != row["pcm16_sha256"]:
        raise ValueError("published PCM hash mismatch")
    destination = audio_dir / (hashlib.sha256(row["sample_id"].encode()).hexdigest() + ".wav")
    if not destination.exists():
        destination.write_bytes(data)
    return dict(row, audio=str(destination.resolve()), verified_pcm16_sha256=pcm_hash,
                materialized_sha256=hashlib.sha256(data).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", default="/aistor/hpc_stor01/home/tao.liu01/codes/asr/sure-tagger/workspace/runs/english_acoustic_full_20261017/merged/*.jsonl.gz")
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--dev-gt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-per-cluster", type=int, default=300)
    parser.add_argument("--max-duration", type=float, default=30.0)
    parser.add_argument("--max-rows", type=int, default=0)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    audio_dir = output / "audio"
    audio_dir.mkdir(exist_ok=True)
    dev = [json.loads(line) for line in args.dev_gt.open() if line.strip()]
    if len(dev) < 1200:
        raise ValueError("Dev GT must contain at least 1200 rows")
    dev_ids = {r["sample_id"] for r in dev}
    dev_audio = {canonical(r["audio"]) for r in dev}
    dev_groups = {"librispeech|" + str(r["source_id"]) for r in dev}
    dev_groups.update("librispeech|chapter|" + str(r["source_id"]) for r in dev)
    dev_speakers = {str(r.get("speaker_id")) for r in dev}
    paths = sorted(glob.glob(args.input_glob))
    assignments = (args.reference_dir / "cluster_assignments.jsonl").open()
    reservoirs = {cluster: [] for cluster in range(12)}
    counts = collections.Counter()
    seen = 0
    for shard, line_no, row in iter_rows(paths):
        if args.max_rows and seen >= args.max_rows:
            break
        assignment_line = assignments.readline()
        if not assignment_line:
            raise ValueError("assignment file ended before source rows")
        assignment = json.loads(assignment_line)
        seen += 1
        sample_id = row.get("sample_id") or row.get("key")
        if sample_id != assignment.get("sample_id"):
            raise ValueError(f"assignment ID mismatch at row {seen}: {sample_id}")
        source = row.get("source") or {}
        audio = canonical(source.get("audio_path") or (row.get("audio_source") or {}).get("source_path") or "")
        current_group = group(row)
        status = row.get("asr_status") or {}
        asr = row.get("asr") or {}
        language = str(((row.get("tags") or {}).get("language_content") or {}).get("language") or "").lower()
        if sample_id in dev_ids or audio in dev_audio or current_group in dev_groups:
            continue
        if "libri" in (str(row.get("dataset")) + " " + audio).lower() and any(
                f"/{speaker}/" in audio or f"/{speaker}-" in audio for speaker in dev_speakers):
            continue
        if language not in ("en", "eng", "english"):
            continue
        if not row.get("ark_path") or any(status.get(expert) != "ok" or not str(asr.get(expert) or "").strip() for expert in EXPERTS):
            continue
        duration = float(row.get("duration_sec") or 0)
        if not 2 <= duration <= args.max_duration:
            continue
        cluster = int(assignment["cluster"])
        item = {"sample_id": sample_id, "cluster": cluster, "distances": assignment.get("distances"),
                "support": assignment.get("support"), "margin": assignment.get("margin"),
                "dataset": row.get("dataset"), "group": current_group, "duration_sec": duration,
                "ark_path": row["ark_path"], "source": source, "audio_source": row.get("audio_source"),
                "parent_id": row.get("parent_id"), "pcm16_sha256": row.get("pcm16_sha256"),
                "audio_sha256": row.get("audio_sha256"), "experts": {e: asr[e] for e in EXPERTS},
                "expert_status": {e: status[e] for e in EXPERTS}, "rover_proxy": row.get("rover_transcript"),
                "merged_shard": shard, "merged_line": line_no}
        counts[cluster] += 1
        bucket = reservoirs[cluster]
        if len(bucket) < args.train_per_cluster:
            bucket.append(item)
        else:
            # Prefer shorter recordings while retaining deterministic diversity.
            worst = max(range(len(bucket)), key=lambda i: (bucket[i]["duration_sec"], bucket[i]["sample_id"]))
            if (duration, sample_id) < (bucket[worst]["duration_sec"], bucket[worst]["sample_id"]):
                bucket[worst] = item
    assignments.close()
    selected = [item for cluster in range(12) for item in reservoirs[cluster]]
    if len(selected) < 3000 or len({r["cluster"] for r in selected}) != 12:
        raise ValueError(f"insufficient selected Train rows: {len(selected)}")
    selected.sort(key=lambda r: (r["cluster"], r["sample_id"]))
    selected_path = output / "train_selected.jsonl"
    selected_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected))
    errors = []
    materialized = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for value, error in pool.map(lambda item: _materialize(item, audio_dir), selected):
            if error:
                errors.append(error)
            else:
                materialized.append(value)
    if errors:
        raise RuntimeError(f"audio materialization errors: {errors[:3]}")
    (output / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in materialized))
    report = {"selected_items": len(materialized), "train_hours": sum(r["duration_sec"] for r in materialized) / 3600,
              "dev_items": len(dev), "dev_hours": sum(float(r["duration_sec"]) for r in dev) / 3600,
              "train_exceeds_dev_hours": sum(r["duration_sec"] for r in materialized) > sum(float(r["duration_sec"]) for r in dev),
              "cluster_counts": dict(collections.Counter(r["cluster"] for r in materialized)),
              "source_rows_scanned": seen, "eligible_counts_by_cluster": dict(counts),
              "reference_contract_sha256": digest(args.reference_dir / "cluster_contract.json"),
              "dev_gt_sha256": digest(args.dev_gt), "errors": errors,
              "note": "Audit and Blind are black-box; no local audio or manifest is created for them."}
    if not report["train_exceeds_dev_hours"] or report["train_hours"] < 4:
        raise ValueError("Train duration contract failed")
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False))


def _materialize(item, audio_dir):
    try:
        return extract_segment(item, audio_dir), None
    except Exception as exc:
        return None, {"sample_id": item["sample_id"], "error": str(exc)}


if __name__ == "__main__":
    main()
