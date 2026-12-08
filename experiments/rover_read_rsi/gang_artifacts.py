"""Commit and verify merged predictions using the frozen audio manifest and adapter."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from rsi_rounds import dump, sha, write_rows


def _records(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _by_id(records):
    result = {}
    for row in records:
        sid = row["sample_id"]
        if not isinstance(sid, str) or not sid or sid in result:
            raise ValueError(f"invalid or duplicate sample ID {sid!r}")
        result[sid] = row
    return result


def _checked_predictions(predictions, expected):
    actual = _by_id(predictions)
    if set(actual) != set(expected):
        raise ValueError("prediction coverage differs from source manifest")
    if any(not isinstance(row.get("prediction"), str) for row in actual.values()):
        raise ValueError("each prediction must contain a transcript string")
    return actual


def _binding(manifest, expert, adapter_hash, source):
    if source != _records(manifest):
        raise ValueError("source records differ from the supplied manifest")
    return dict(schema=1, manifest_sha256=sha(manifest), expert=expert, adapter_sha256=adapter_hash,
                decoder="five_native_batched_v1", rows=len(source))


def publish_predictions(worker, mode, manifest, expert, adapter_hash, source, combined_rows):
    worker = Path(worker)
    source = list(source)
    predictions = _checked_predictions(combined_rows, _by_id(source))
    binding = _binding(manifest, expert, adapter_hash, source)
    path = worker/f"{mode}_predictions.jsonl"
    write_rows(path, (predictions[r["sample_id"]] for r in source))
    dump(worker/f"{mode}_predictions.receipt.json", dict(**binding, output_sha256=sha(path)))


def _legacy_shard(lane, mode, expert, adapter_hash, merged):
    source_path = lane/"audio.jsonl"
    audio = _by_id(_records(source_path))
    predictions = _checked_predictions(_records(lane/f"{mode}_predictions.jsonl"), audio)
    for sid, row in predictions.items():
        if merged.get(sid) != row:
            raise ValueError(f"legacy rank rows differ from merged predictions: {sid}")
    db_path = lane/f"{mode}_resume.sqlite"
    if not audio and not db_path.exists():
        return audio
    db_path.stat()  # Expose remote lookup lag as FileNotFoundError/ESTALE to the caller.
    binding = {"manifest_sha256":sha(source_path), "model":expert, "adapter_sha256":adapter_hash,
               "decoder":"five_native_batched_v1"}
    with sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro",uri=True) as db:
        bindings = [json.loads(text) for text, in db.execute("select binding from identity")]
        if bindings != [binding]:
            raise ValueError(f"legacy prediction database identity mismatch: {db_path}")
        cached = dict(db.execute("select sample_id, prediction from predictions"))
    if cached != {sid: row["prediction"] for sid, row in predictions.items()}:
        raise ValueError(f"legacy predictions differ from committed database rows: {db_path}")
    return audio


def reusable_predictions(worker, mode, manifest, expert, adapter_hash, source, world):
    worker = Path(worker)
    path = worker/f"{mode}_predictions.jsonl"
    if not path.exists():
        return False
    source = list(source)
    expected = _by_id(source)
    records = _records(path)
    merged = _checked_predictions(records, expected)
    if list(merged) != list(expected):
        raise ValueError("merged prediction order differs from the frozen manifest")
    receipt = worker/f"{mode}_predictions.receipt.json"
    binding = dict(**_binding(manifest, expert, adapter_hash, source), output_sha256=sha(path))
    if receipt.is_file():
        if json.loads(receipt.read_text()) != binding:
            raise ValueError(f"prediction receipt mismatch: {receipt}")
        return True
    # Bind older outputs only after cross-checking the exact input span, adapter and transcript at every rank.
    audio = {}
    for rank in range(world):
        lane = worker/"gang"/f"rank{rank}"/mode
        shard = _legacy_shard(lane, mode, expert, adapter_hash, merged)
        if audio.keys() & shard.keys():
            raise ValueError("legacy shards contain overlapping source recordings")
        audio.update(shard)
    if audio != expected:
        raise ValueError("legacy rank manifests differ from frozen source recordings")
    dump(receipt, binding)
    return True
