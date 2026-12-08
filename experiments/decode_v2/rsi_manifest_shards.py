"""One immutable set of round-robin shards per manifest digest and shard count."""
from __future__ import annotations

from contextlib import ExitStack
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


FORMAT = "round-robin-jsonl-gz-v1"


def _sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def _lines(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield line


def read_rows(path: Path):
    for line in _lines(Path(path)):
        yield json.loads(line)


def _name(rank: int) -> str:
    return f"shard-{rank:05d}.jsonl.gz"


def _publish(source: Path, directory: Path, identity: dict, count: int) -> None:
    # Stage below a private, uniquely named workspace on this filesystem.
    # Renaming the complete directory lets other processes see all files at once.
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".building-") as staging:
        pending = Path(staging) / "shards"
        pending.mkdir()
        with ExitStack() as stack:
            writers = []
            for rank in range(count):
                target = stack.enter_context((pending / _name(rank)).open("xb"))
                writers.append(stack.enter_context(gzip.GzipFile(
                    filename="", fileobj=target, mode="wb", mtime=0, compresslevel=1,
                )))
            # Route the original JSONL records, skipping blank lines exactly as
            # the native worker does. Each selected shard is parsed at decode time.
            for index, line in enumerate(_lines(source)):
                writers[index % count].write(line.encode("utf-8"))

        hashes = [_sha256(pending / _name(rank)) for rank in range(count)]
        receipt = dict(identity=identity, shard_sha256=hashes)
        (pending / "receipt.json").write_text(json.dumps(receipt) + "\n", encoding="utf-8")
        pending.rename(directory)


def select_shard(source: Path, source_sha256: str, rank: int, count: int,
                 cache_root: Path) -> Path:
    """Return the verified shard selected by the canonical logical row index.

    The caller verifies source_sha256 against the frozen input before calling.
    Share cache_root among all ranks and experts. A single rank reads the
    original manifest. A damaged cache raises without replacing evidence.
    """
    if not 0 <= rank < count:
        raise ValueError(f"invalid manifest shard rank/count: {rank}/{count}")
    if not re.fullmatch(r"[a-f0-9]{64}", source_sha256):
        raise ValueError("expected lowercase manifest SHA256")
    source = Path(source)
    if count == 1:
        return source

    root = Path(cache_root) / FORMAT
    root.mkdir(parents=True, exist_ok=True)
    key = f"{source_sha256}-{count}"
    directory = root / key
    identity = {"format": FORMAT, "manifest_sha256": source_sha256, "count": count}
    if not directory.exists():
        with (root / (key + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not os.path.lexists(directory):
                _publish(source, directory, identity, count)

    receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
    hashes = receipt.get("shard_sha256")
    if receipt.get("identity") != identity or not isinstance(hashes, list) or len(hashes) != count:
        raise ValueError(f"invalid manifest shard receipt: {directory}")
    shard = directory / _name(rank)
    if _sha256(shard) != hashes[rank]:
        raise ValueError(f"manifest shard checksum mismatch: {shard}")
    return shard
