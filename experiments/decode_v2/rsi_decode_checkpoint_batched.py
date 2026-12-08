"""Restartable checkpoint writer for batched native ASR decoding.

Use canonical prediction records and append-only batch commits. The experimental
worker supplies a separate binding and optionally prefetches the next CPU window.
"""
from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import os
from itertools import islice
from pathlib import Path
from typing import Callable, Iterable, Sequence


def digest(path: str | Path) -> str:
    path = Path(path)
    value = hashlib.sha256()
    if path.is_dir():
        files = sorted(p for p in path.rglob("*")
                       if p.is_file() and "__pycache__" not in p.parts)
        if not files:
            raise ValueError(f"empty model directory: {path}")
        for item in files:
            value.update(str(item.relative_to(path)).encode())
            value.update(digest(item).encode())
    else:
        with path.open("rb") as stream:
            for data in iter(lambda: stream.read(8 << 20), b""):
                value.update(data)
    return value.hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _recover(data, journal):
    rows = bytes_seen = journal_seen = 0
    checksum = hashlib.sha256()
    if not journal.exists():
        return rows, bytes_seen, journal_seen, checksum
    with journal.open("rb") as history:
        while True:
            line = history.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                break
            commit = json.loads(line)
            if (commit["start_row"] != rows or commit["start_byte"] != bytes_seen
                    or commit["rows"] <= 0 or commit["bytes"] <= 0):
                raise ValueError("decode checkpoint journal has a gap")
            payload = data.read(commit["bytes"])
            if (len(payload) != commit["bytes"]
                    or hashlib.sha256(payload).hexdigest() != commit["sha256"]):
                raise ValueError("committed decode predictions changed")
            checksum.update(payload)
            rows += commit["rows"]
            bytes_seen += commit["bytes"]
            journal_seen += len(line)
    return rows, bytes_seen, journal_seen, checksum


def decode_resumable_batched(
    rows: Iterable[dict],
    predict_batch: Callable[[Sequence[dict]], Sequence[str]] | None,
    output: str | Path,
    binding: dict,
    batch_size: int,
    checkpoint_rows: int = 128,
    progress: Callable[[dict], None] | None = None,
    prepare_batch: Callable[[Sequence[dict]], object] | None = None,
    generate_prepared: Callable[[object], Sequence[str]] | None = None,
    on_start: Callable[[], None] | None = None,
) -> dict:
    """Decode batches while preserving the canonical append-only contract.

    ``prepare_batch`` and ``generate_prepared`` are optional.  When supplied,
    one CPU preparation job is kept ahead of the current accelerator call.
    Already committed rows are skipped without invoking the model again.
    """
    if batch_size < 1 or checkpoint_rows < 1:
        raise ValueError("batch_size and checkpoint_rows must be positive")
    if (prepare_batch is None) != (generate_prepared is None):
        raise ValueError("prepare_batch and generate_prepared must be supplied together")
    if prepare_batch is None and predict_batch is None:
        raise ValueError("a prediction function is required")

    output = Path(output)
    directory = output.with_name(output.name + ".checkpoint")
    directory.mkdir(parents=True, exist_ok=True)
    binding = json.loads(json.dumps(binding, allow_nan=False))

    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = directory / "binding.json"
        partial = directory / "predictions.partial"
        journal = directory / "commits.jsonl"
        completed = directory / "complete.json"
        if contract.exists():
            if json.loads(contract.read_text()) != binding:
                raise ValueError("decode checkpoint input/model/code contract changed")
        else:
            if any(path.exists() for path in (output, partial, journal, completed)):
                raise ValueError("unbound existing decode output")
            _atomic_json(contract, binding)

        if completed.exists():
            receipt = json.loads(completed.read_text())
            if (partial.exists() or not output.is_file() or receipt["bytes"] != output.stat().st_size
                    or not isinstance(receipt["rows"], int) or receipt["rows"] < 0
                    or digest(output) != receipt["sha256"]):
                raise ValueError("completed decode output changed")
            return receipt

        source = iter(rows)
        # A crash can occur after the rename and before complete.json. A published
        # file must already be complete. Never truncate or append to it in place.
        if output.exists():
            if partial.exists() or not journal.is_file():
                raise ValueError("published output has inconsistent checkpoint files")
            with output.open("rb") as data:
                count, size, log_size, checksum = _recover(data, journal)
                if count == 0 and output.suffix == ".gz":
                    marker = data.read(21)
                    if len(marker) != 20 or gzip.decompress(marker) != b"":
                        raise ValueError("invalid empty gzip shard")
                    size = len(marker)
                    checksum.update(marker)
            if (size != output.stat().st_size or log_size != journal.stat().st_size
                    or sum(1 for _ in source) != count):
                raise ValueError("published output differs from committed checkpoint")
            receipt = {"rows": count, "bytes": size, "sha256": checksum.hexdigest()}
            _atomic_json(completed, receipt)
            return receipt

        if partial.is_file() and partial.stat().st_size and not journal.exists():
            raise ValueError("decode checkpoint is missing its journal")
        with partial.open("a+b") as data:
            data.seek(0)
            committed, committed_bytes, journal_bytes, checksum = _recover(data, journal)
            data.seek(committed_bytes)
            data.truncate()
            with journal.open("a+b") as history:
                history.truncate(journal_bytes)
                history.seek(journal_bytes)
                pending: list[dict] = []

                def commit_pending() -> None:
                    nonlocal committed, committed_bytes
                    if not pending:
                        return
                    raw = "".join(
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                        + "\n" for row in pending
                    ).encode()
                    payload = (gzip.compress(raw, compresslevel=1, mtime=0)
                               if output.suffix == ".gz" else raw)
                    data.write(payload)
                    data.flush()
                    os.fsync(data.fileno())
                    receipt = {
                        "start_row": committed,
                        "rows": len(pending),
                        "start_byte": committed_bytes,
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                    history.write((json.dumps(receipt, separators=(",", ":")) + "\n").encode())
                    history.flush()
                    os.fsync(history.fileno())
                    checksum.update(payload)
                    committed += len(pending)
                    committed_bytes += len(payload)
                    pending.clear()

                if progress:
                    progress({"event": "decode_resume", "committed_rows": committed})

                for _ in range(committed):
                    try:
                        next(source)
                    except StopIteration as error:
                        raise ValueError(
                            "decode manifest ends before the committed prediction prefix"
                        ) from error

                def take_batch() -> list[dict]:
                    return list(islice(source, batch_size))

                done = committed

                def consume(batch: Sequence[dict], texts: Sequence[str]) -> None:
                    nonlocal done
                    if len(texts) != len(batch):
                        raise ValueError("batched native decoder returned wrong row count")
                    for row, text in zip(batch, texts):
                        if not isinstance(text, str):
                            raise ValueError("native decoder must return transcription strings")
                        pending.append({
                            "sample_id": row["sample_id"],
                            "prediction": text,
                            "status": "ok" if text else "empty",
                        })
                    done += len(batch)
                    if len(pending) >= checkpoint_rows:
                        commit_pending()
                    if progress:
                        progress({
                            "event": "decode_progress",
                            "done": done,
                            "committed_rows": committed,
                            "batch_size": len(batch),
                        })

                batch = take_batch()
                if batch and on_start:
                    on_start()
                if prepare_batch is None:
                    while batch:
                        consume(batch, predict_batch(batch))
                        batch = take_batch()
                elif batch:
                    from concurrent.futures import ThreadPoolExecutor

                    with ThreadPoolExecutor(max_workers=1) as prefetch:
                        future = prefetch.submit(prepare_batch, batch)
                        while batch:
                            prepared = future.result()
                            next_batch = take_batch()
                            future = prefetch.submit(prepare_batch, next_batch) if next_batch else None
                            consume(batch, generate_prepared(prepared))
                            del prepared
                            batch = next_batch
                commit_pending()
                if committed == 0 and output.suffix == ".gz":
                    marker = gzip.compress(b"", compresslevel=1, mtime=0)
                    data.write(marker)
                    data.flush()
                    os.fsync(data.fileno())
                    checksum.update(marker)
                    committed_bytes = len(marker)

        partial.replace(output)
        receipt = {"rows": committed, "bytes": committed_bytes, "sha256": checksum.hexdigest()}
        _atomic_json(completed, receipt)
        return receipt
