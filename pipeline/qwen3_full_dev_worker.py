#!/usr/bin/env python3
"""Decode one round-robin Dev shard with the official Qwen3-ASR-1.7B base."""
from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rsi_audio import read_wave


BASE_CONFIG_SHA = "2e74a751548b8ad7d7526d29365ad8144c345d8b412b1152d25dc6698452712f"
BASE_INDEX_SHA = "f994739fe38e5210b9e3e8ce6c6307315e2ceac3cb630e7b7414d69dce520f60"
AUDIO_KEYS = ("sample_id", "duration_sec", "audio", "source_audio", "audio_path",
              "start_sample_16k", "end_sample_16k", "start", "end", "channel_policy",
              "preprocessing_id", "pcm_float32_sha256", "verified_pcm16_sha256", "pcm16_sha256")


def atomic_text(path, content):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)


def log(event, **data):
    print(json.dumps({"event": event, "at": time.time(), **data}, ensure_ascii=False), flush=True)


def read_shard(path, rank, world_size):
    rows, seen = [], set()
    digest = hashlib.sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        position = 0
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            if position % world_size == rank:
                source = json.loads(line)
                row = {k: source[k] for k in AUDIO_KEYS if k in source}
                sid = row["sample_id"]
                duration = float(row["duration_sec"])
                if not isinstance(sid, str) or not sid or sid in seen:
                    raise ValueError(f"invalid or duplicate ID in shard at row {position}")
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f"invalid duration for {sid}")
                row["duration_sec"] = duration
                seen.add(sid)
                rows.append(row)
            position += 1
    return rows, digest.hexdigest()


def batches(rows, max_count, max_seconds):
    batch = []
    for row in sorted(rows, key=lambda r: r["duration_sec"]):
        if batch and (len(batch) == max_count or row["duration_sec"] * (len(batch) + 1) > max_seconds):
            yield batch
            batch = []
        batch.append(row)
    if batch:
        yield batch


def read_one(row):
    try:
        return read_wave(row), 16000
    except Exception as exc:
        raise RuntimeError(f"cannot read {row['sample_id']}: {row.get('audio')}") from exc


def prefetch(batched, workers, depth):
    iterator = iter(batched)
    ready = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def enqueue():
            batch = next(iterator, None)
            if batch:
                ready.append((batch, [pool.submit(read_one, row) for row in batch]))
        for _ in range(depth):
            enqueue()
        while ready:
            batch, futures = ready.popleft()
            waves = [future.result() for future in futures]
            enqueue()
            yield batch, waves


def predictions(path, expected, journal=False):
    records = {}
    if not path.exists():
        return records
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "r+b" if journal else "rb") as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line:
                break
            if journal and not line.endswith(b"\n"):
                stream.truncate(position)  # Last record interrupted before commit.
                break
            row = json.loads(line)
            sid = row["sample_id"]
            pred = row["prediction"]
            if (sid not in expected or sid in records or not isinstance(pred, str)
                    or row["status"] != ("ok" if pred.strip() else "empty")):
                raise ValueError(f"invalid prediction in {path}: {sid}")
            records[sid] = row
    return records


def transcribe(model, waves, torch):
    try:
        with torch.inference_mode():
            results = model.transcribe(waves, language="English")
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower() or len(waves) == 1:
            raise
    else:
        if len(results) != len(waves) or any(not isinstance(r.text, str) for r in results):
            raise ValueError("unexpected number or type of Qwen transcriptions")
        return [r.text.strip() for r in results]
    # Leave exception scope to release the traceback and failed GPU allocations.
    torch.cuda.empty_cache()
    middle = len(waves) // 2
    log("oom_split", batch_size=len(waves))
    return transcribe(model, waves[:middle], torch) + transcribe(model, waves[middle:], torch)


def run(args):
    output = args.output
    journal = Path(str(output) + ".partial.jsonl")
    contract = Path(str(output) + ".contract.json")
    atomic_text(args.phase_file, "loading\n")
    rows, manifest_hash = read_shard(args.manifest, args.rank, args.world_size)
    expected = {r["sample_id"] for r in rows}
    model_path = args.model
    index = model_path / "model.safetensors.index.json"
    if (hashlib.sha256((model_path / "config.json").read_bytes()).hexdigest() != BASE_CONFIG_SHA
            or hashlib.sha256(index.read_bytes()).hexdigest() != BASE_INDEX_SHA
            or (model_path / "adapter_config.json").exists()):
        raise ValueError(f"expected original Qwen3-ASR-1.7B base model layout: {model_path}")
    shard_names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    weights = {name: [(model_path / name).stat().st_size, (model_path / name).stat().st_mtime_ns]
               for name in shard_names}
    binding = dict(manifest_sha256=manifest_hash, rank=args.rank, world_size=args.world_size,
                   model=str(model_path.resolve()), weights=weights, config_sha256=BASE_CONFIG_SHA,
                   worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   language="English", max_new_tokens=256, dtype="bfloat16",
                   batch_size=args.batch_size, max_batch_seconds=args.max_batch_seconds)
    if contract.exists():
        if json.loads(contract.read_text()) != binding:
            raise ValueError(f"resume contract changed: {contract}")
    else:
        if journal.exists() or output.exists():
            raise ValueError(f"existing predictions have no worker contract: {output}")
        atomic_text(contract, json.dumps(binding, indent=2) + "\n")
    records = predictions(output if output.exists() else journal, expected, journal=not output.exists())
    if output.exists() and records.keys() != expected:
        raise ValueError(f"published shard incomplete: {output}")
    pending = [r for r in rows if r["sample_id"] not in records]
    log("shard", rank=args.rank, rows=len(rows), resumed=len(records), pending=len(pending))
    if pending:
        import torch
        from qwen_asr import Qwen3ASRModel

        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("Qwen Dev worker requires a visible HIP GPU")
        model = Qwen3ASRModel.from_pretrained(str(model_path), dtype=torch.bfloat16,
                                              device_map="cuda:0", max_inference_batch_size=args.batch_size,
                                              max_new_tokens=256, local_files_only=True)
        model.model.eval()
        log("model_loaded", rank=args.rank, device=torch.cuda.get_device_name(0), hip=torch.version.hip)
        batch_iter = batches(pending, args.batch_size, args.max_batch_seconds)
        audio_batches = prefetch(batch_iter, args.io_workers, args.prefetch)
        with journal.open("ab") as stream:
            atomic_text(args.phase_file, "decode\n")
            started = previous = time.monotonic()
            added = 0
            for batch, waves in audio_batches:
                before = time.monotonic()
                try:
                    texts = transcribe(model, waves, torch)
                except Exception as exc:
                    raise RuntimeError(f"decode failed for {[r['sample_id'] for r in batch]}") from exc
                after = time.monotonic()
                for row, pred in zip(batch, texts):
                    sid = row["sample_id"]
                    record = dict(sample_id=sid, prediction=pred, status="ok" if pred else "empty")
                    records[sid] = record
                    stream.write((json.dumps(record, ensure_ascii=False) + "\n").encode())
                stream.flush()
                os.fsync(stream.fileno())
                added += len(batch)
                log("batch", rank=args.rank, done=len(records), total=len(rows), batch_size=len(batch),
                    audio_seconds=round(sum(r["duration_sec"] for r in batch), 2),
                    io_wait_seconds=round(before - previous, 3), inference_seconds=round(after - before, 3),
                    rows_per_second=round(added / (after - started), 3),
                    peak_allocated_mib=round(torch.cuda.max_memory_allocated(0) / 2**20))
                previous = time.monotonic()
    if not output.exists():
        if records.keys() != expected:
            raise ValueError("prediction coverage mismatch")
        tmp = output.with_name(output.name + ".tmp")
        opener = gzip.open if output.suffix == ".gz" else open
        with opener(tmp, "wt", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(records[row["sample_id"]], ensure_ascii=False) + "\n")
        os.replace(tmp, output)
    journal.unlink(missing_ok=True)
    atomic_text(args.phase_file, "done\n")
    log("completed", rank=args.rank, rows=len(rows), output=str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "model", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-batch-seconds", type=float, default=256)
    parser.add_argument("--io-workers", type=int, default=4)
    parser.add_argument("--prefetch", type=int, default=2)
    parser.add_argument("--phase-file", type=Path)
    args = parser.parse_args()
    if (not 0 <= args.rank < args.world_size or not math.isfinite(args.max_batch_seconds)
            or min(args.batch_size, args.max_batch_seconds, args.io_workers, args.prefetch) <= 0):
        parser.error("invalid rank or batching limits")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(args.output) + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except Exception:
            atomic_text(args.phase_file, "failed\n")
            raise


if __name__ == "__main__":
    main()
