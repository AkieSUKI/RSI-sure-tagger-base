#!/usr/bin/env python3
"""Select OpenASR Train rows from the complete sure-tagger corpus.

The frozen OpenASR contract is fitted elsewhere.  This script maps every row
in the complete merged corpus to those frozen medoids, applies the existing
English/quality/split eligibility rules, and keeps the best rows per cluster.
It never uses the old v1 candidate manifest as an input pool.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import glob
import gzip
import hashlib
import heapq
import io
import json
import re
import struct
import wave
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from features import extract_raw, row_id, vectorize
from rsi_fusion import EXPERTS, edit_distance, normalized_tokens


def canonical(value: str) -> str:
    return value[6:] if value.startswith("/aistor/") else value


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def group(row: dict[str, Any]) -> str:
    source = row.get("source") or {}
    audio = row.get("audio_source") or {}
    path = canonical(str(source.get("audio_path") or audio.get("source_path") or source.get("path") or row.get("audio") or ""))
    dataset = str(source.get("dataset_name") or source.get("dataset") or row.get("dataset") or "")
    stem = Path(path).stem
    if "voxpopuli" in (dataset + " " + path).lower():
        return "voxpopuli|" + re.sub(r"_[a-z]{2}_\d+$", "", stem)
    match = re.search(r"(\d+)[-_](\d+)[-_](\d+)$", stem)
    if match and "libri" in (dataset + " " + path).lower():
        return "librispeech|" + match[1] + "-" + match[2]
    return "recording|" + path


def iter_rows(paths: Iterable[str]) -> Iterator[tuple[str, int, dict[str, Any]]]:
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if line.strip():
                    yield path, line_no, json.loads(line)


def agreement(experts: dict[str, Any]) -> tuple[float, int]:
    valid = [normalized_tokens(experts.get(name)) for name in EXPERTS if normalized_tokens(experts.get(name))]
    if len(valid) < 2:
        return 0.0, len(valid)
    distances: list[float] = []
    for left in range(len(valid)):
        for right in range(left + 1, len(valid)):
            denominator = max(len(valid[left]), len(valid[right]), 1)
            distances.append(edit_distance(valid[left], valid[right]) / denominator)
    return 1.0 / (1.0 + sum(distances) / len(distances)), len(valid)


def load_dev(path: Path) -> tuple[set[str], set[str], set[str], set[str]]:
    ids: set[str] = set()
    audio: set[str] = set()
    groups: set[str] = set()
    speakers: set[str] = set()
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        ids.add(str(row.get("sample_id") or ""))
        audio.add(canonical(str(row.get("audio") or "")))
        source_id = str(row.get("source_id") or "")
        groups.add("librispeech|" + source_id)
        groups.add("librispeech|chapter|" + source_id)
        if row.get("speaker_id") is not None:
            speakers.add(str(row["speaker_id"]))
    return ids, audio, groups, speakers


def materialize(item: dict[str, Any], audio_dir: Path) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    try:
        locator = str(item["ark_path"])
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
        if abs(duration - float(item["duration_sec"])) > 0.025:
            raise ValueError("duration mismatch")
        pcm_hash = hashlib.sha256(pcm).hexdigest()
        if item.get("pcm16_sha256") and pcm_hash != item["pcm16_sha256"]:
            raise ValueError("published PCM hash mismatch")
        destination = audio_dir / (hashlib.sha256(str(item["sample_id"]).encode()).hexdigest() + ".wav")
        if not destination.exists():
            destination.write_bytes(data)
        output = dict(item)
        output["audio"] = str(destination.resolve())
        output["verified_pcm16_sha256"] = pcm_hash
        output["materialized_sha256"] = hashlib.sha256(data).hexdigest()
        return output, None
    except Exception as exc:  # Keep all failures auditable instead of dropping rows.
        return None, {"sample_id": str(item.get("sample_id")), "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-glob", action="append", default=[])
    parser.add_argument("--shard-list", type=Path, action="append", default=[])
    parser.add_argument("--cluster-contract", type=Path, required=True)
    parser.add_argument("--medoids", type=Path, required=True)
    parser.add_argument("--dev-gt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-cluster", type=int, default=300)
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--allow-sparse", action="store_true", help="Allow partial shard batches to omit clusters.")
    parser.add_argument("--no-materialize", action="store_true", help="Write selected manifests without extracting audio.")
    args = parser.parse_args()
    if args.per_cluster <= 0:
        raise ValueError("--per-cluster must be positive")

    paths = {path for pattern in args.input_glob for path in glob.glob(pattern)}
    for shard_list in args.shard_list:
        paths.update(line.strip() for line in shard_list.open(encoding="utf-8") if line.strip())
    paths = sorted(paths)
    if not paths:
        raise ValueError("no input shards matched --input-glob")
    contract = json.loads(args.cluster_contract.read_text(encoding="utf-8"))
    centers = contract["centers"]
    spreads = contract["spreads"]
    medoid_rows = [json.loads(line) for line in args.medoids.open(encoding="utf-8") if line.strip()]
    medoid_rows.sort(key=lambda row: int(row["cluster"]))
    if len(medoid_rows) != args.k:
        raise ValueError(f"expected {args.k} medoids, found {len(medoid_rows)}")
    medoids = np.asarray([row["vector"] for row in medoid_rows], dtype=np.float32)

    dev_ids, dev_audio, dev_groups, dev_speakers = load_dev(args.dev_gt)
    # Each heap stores the current worst row at its root.  The first three
    # fields define the deterministic quality order; the sequence breaks ties.
    heaps: dict[int, list[tuple[float, float, float, int, dict[str, Any]]]] = {cluster: [] for cluster in range(args.k)}
    available = collections.Counter()
    seen = 0
    eligible = 0
    assignment_rows = 0
    sequence = 0
    for shard, line_no, row in iter_rows(paths):
        if args.max_rows and seen >= args.max_rows:
            break
        seen += 1
        sample_id = str(row.get("sample_id") or row.get("key") or "")
        if not sample_id:
            raise ValueError(f"row {seen} has no sample_id")
        if sample_id in dev_ids:
            continue
        source = row.get("source") or {}
        audio_path = canonical(str(source.get("audio_path") or (row.get("audio_source") or {}).get("source_path") or ""))
        if audio_path in dev_audio or group(row) in dev_groups:
            continue
        if "libri" in (str(row.get("dataset")) + " " + audio_path).lower() and any(
            f"/{speaker}/" in audio_path or f"/{speaker}-" in audio_path for speaker in dev_speakers
        ):
            continue
        tags = row.get("tags") or {}
        language = str(((tags.get("language_content") or {}).get("language") if isinstance(tags, dict) else "") or "").lower()
        if language not in ("en", "eng", "english"):
            continue
        status = row.get("asr_status") or {}
        asr = row.get("asr") or {}
        if not row.get("ark_path") or any(status.get(expert) != "ok" or not str(asr.get(expert) or "").strip() for expert in EXPERTS):
            continue
        duration = float(row.get("duration_sec") or 0.0)
        if not 2.0 <= duration <= 30.0:
            continue

        vector = np.asarray(vectorize(extract_raw(row), centers, spreads, {}), dtype=np.float32)
        distances = np.linalg.norm(medoids - vector, axis=1)
        order = np.argsort(distances)
        cluster = int(order[0])
        support = float(1.0 / (1.0 + distances[cluster]))
        margin = float(distances[order[1]] - distances[order[0]])
        expert_texts = {expert: asr[expert] for expert in EXPERTS}
        score, valid = agreement(expert_texts)
        selection_score = score * min(valid / len(EXPERTS), 1.0) * (0.5 + 0.5 * min(support, 1.0))
        item = {
            "sample_id": sample_id,
            "cluster": cluster,
            "distances": [round(float(value), 6) for value in distances],
            "margin": round(margin, 6),
            "support": round(support, 6),
            "dataset": row.get("dataset"),
            "group": group(row),
            "duration_sec": duration,
            "ark_path": row["ark_path"],
            "source": source,
            "audio_source": row.get("audio_source"),
            "parent_id": row.get("parent_id"),
            "pcm16_sha256": row.get("pcm16_sha256"),
            "audio_sha256": row.get("audio_sha256"),
            "experts": expert_texts,
            "expert_status": {expert: status[expert] for expert in EXPERTS},
            "rover_proxy": row.get("rover_transcript"),
            "merged_shard": shard,
            "merged_line": line_no,
            "expert_agreement": round(score, 8),
            "valid_expert_count": valid,
            "selection_score": round(selection_score, 8),
        }
        eligible += 1
        available[cluster] += 1
        sequence += 1
        heap = heaps[cluster]
        candidate = (selection_score, score, -duration, sequence, item)
        if len(heap) < args.per_cluster:
            heapq.heappush(heap, candidate)
        elif candidate[:3] > heap[0][:3]:
            heapq.heapreplace(heap, candidate)
        assignment_rows += 1

    selected = [entry[4] for cluster in range(args.k) for entry in heaps[cluster]]
    selected.sort(key=lambda row: (int(row["cluster"]), -float(row["selection_score"]), -float(row["expert_agreement"]), float(row["duration_sec"]), str(row["sample_id"])))
    selected_counts = collections.Counter(int(row["cluster"]) for row in selected)
    shortages = {str(cluster): max(args.per_cluster - int(available[cluster]), 0) for cluster in range(args.k)}
    if not args.allow_sparse and (len(selected) < args.k * args.per_cluster or any(selected_counts[cluster] < args.per_cluster for cluster in range(args.k))):
        raise ValueError(f"full-corpus selection did not fill all clusters: {dict(selected_counts)}")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    selected_path = output / "train_selected.jsonl"
    selected_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8")
    errors: list[dict[str, str]] = []
    if args.no_materialize:
        materialized = selected
    else:
        audio_dir = output / "audio"
        audio_dir.mkdir(exist_ok=True)
        materialized = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for value, error in pool.map(lambda item: materialize(item, audio_dir), selected):
                if error:
                    errors.append(error)
                elif value is not None:
                    materialized.append(value)
        if errors:
            raise RuntimeError(f"audio materialization errors: {errors[:3]}")
    train_path = output / "train.jsonl"
    train_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized), encoding="utf-8")
    report = {
        "method": "full merged corpus mapped to frozen OpenASR sure-tagger contract; per-cluster expert agreement ranking",
        "input_shards": len(paths),
        "source_rows_scanned": seen,
        "assignment_rows_computed": assignment_rows,
        "eligible_rows": eligible,
        "available_by_cluster": {str(cluster): int(available[cluster]) for cluster in range(args.k)},
        "selected_by_cluster": {str(cluster): int(selected_counts[cluster]) for cluster in range(args.k)},
        "shortage_by_cluster": shortages,
        "selected_rows": len(materialized),
        "train_hours": sum(float(row["duration_sec"]) for row in materialized) / 3600.0,
        "per_cluster": args.per_cluster,
        "k": args.k,
        "cluster_contract": str(args.cluster_contract),
        "cluster_contract_sha256": digest(args.cluster_contract),
        "dev_gt": str(args.dev_gt),
        "dev_gt_sha256": digest(args.dev_gt),
        "selected_manifest_sha256": digest(selected_path),
        "train_manifest_sha256": digest(train_path),
        "errors": errors,
        "note": "Selection was performed from the complete merged corpus; the former v1 4,800-row manifest was not used as an input pool.",
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
