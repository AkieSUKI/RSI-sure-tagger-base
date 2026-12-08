#!/usr/bin/env python3
"""Evaluate a full Audit manifest across several visible DCU cards.

Each worker loads one copy of the model on a masked device and writes only an
aggregate report.  The parent combines edit and reference-word counts after
all workers finish, so a partial run never looks like a completed Audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-items", type=int, default=0)
    args = ap.parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    rows = [json.loads(line) for line in args.manifest.open(encoding="utf-8") if line.strip()]
    if args.max_items:
        rows = rows[: args.max_items]
    if not rows:
        raise ValueError("empty Audit manifest")

    shard_dir = args.output.parent / (args.output.stem + ".shards")
    shard_dir.mkdir(parents=True, exist_ok=True)
    processes = []
    shard_paths = []
    report_paths = []
    n = min(args.workers, len(rows))
    for worker in range(n):
        shard_rows = rows[worker::n]
        shard = shard_dir / f"shard_{worker:02d}.jsonl"
        report = shard_dir / f"shard_{worker:02d}.json"
        log = shard_dir / f"shard_{worker:02d}.log"
        if not report.exists():
            with shard.open("w", encoding="utf-8") as stream:
                for row in shard_rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        shard_paths.append(shard)
        report_paths.append(report)
        if report.exists():
            continue
        command = [
            sys.executable,
            str(Path(__file__).with_name("evaluate_audit_isolated.py")),
            "--model", args.model,
            "--manifest", str(shard),
            "--output", str(report),
            "--batch-size", str(args.batch_size),
            "--max-new-tokens", str(args.max_new_tokens),
        ]
        if args.adapter:
            command.extend(["--adapter", str(args.adapter)])
        env = os.environ.copy()
        env["HIP_VISIBLE_DEVICES"] = str(worker)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        handle = log.open("w", encoding="utf-8")
        processes.append((worker, subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT), handle))

    failures = []
    for worker, process, handle in processes:
        code = process.wait()
        handle.close()
        if code:
            failures.append({"worker": worker, "returncode": code, "log": str(shard_dir / f"shard_{worker:02d}.log")})
    if failures:
        raise RuntimeError(json.dumps({"worker_failures": failures}, ensure_ascii=False))

    reports = [json.loads(path.read_text(encoding="utf-8")) for path in report_paths]
    if any(report.get("items", 0) != len(rows[i::n]) for i, report in enumerate(reports)):
        raise RuntimeError("Audit shard item count mismatch")
    edits = sum(int(report["edits"]) for report in reports)
    reference_words = sum(int(report["reference_words"]) for report in reports)
    result = {
        "evaluator": "parallel_isolated_audit",
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "manifest_sha256": sha(args.manifest),
        "items": len(rows),
        "edits": edits,
        "reference_words": reference_words,
        "corpus_wer": edits / max(reference_words, 1),
        "workers": n,
        "shard_reports": [str(path) for path in report_paths],
        "contains_predictions": False,
        "contains_references": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
