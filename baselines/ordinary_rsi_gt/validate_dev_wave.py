"""Resume an optional host-side read_wave integrity check without occupying accelerator jobs."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy
import soundfile
import soxr

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "pipeline"))
import rsi_audio

FIELDS = ("dataset", "sample_id", "audio", "source_audio", "audio_path", "start_sample_16k",
          "start", "end_sample_16k", "end", "channel_policy", "preprocessing_id",
          "duration_sec", "pcm_float32_sha256", "verified_pcm16_sha256", "pcm16_sha256")


def check(row):
    try:
        rsi_audio.read_wave(row)
    except Exception as exc:
        return dict(sample_id=row["sample_id"], dataset=row["dataset"], audio=row.get("audio"),
                    preprocessing_id=row.get("preprocessing_id"), error_type=type(exc).__name__, error=str(exc))
    return None


def now():
    return datetime.now(timezone.utc).isoformat()


def run(args):
    path, out = args.dev, args.output
    rows = defaultdict(list)
    h = hashlib.sha256()
    with path.open("rb") as inp:
        for line in inp:
            h.update(line)
            row = json.loads(line)
            if not row.get("pcm_float32_sha256"):
                raise ValueError(f"missing PCM fingerprint for {row['sample_id']}")
            rows[row["dataset"]].append({k: row[k] for k in FIELDS if k in row})
    expected = json.loads((path.parent / "receipt.json").read_text())
    if h.hexdigest() != expected["outputs"]["dev.jsonl"] or sum(map(len, rows.values())) != expected["totals"]["kept"]:
        raise ValueError("Dev manifest no longer matches its published version")
    module_sha = hashlib.sha256(Path(rsi_audio.__file__).read_bytes()).hexdigest()
    env = dict(python=platform.python_version(), numpy=numpy.__version__, soundfile=soundfile.__version__,
               libsndfile=soundfile.__libsndfile_version__, soxr=soxr.__version__, libsoxr=soxr.__libsoxr_version__,
               packages=str(Path(soxr.__file__).resolve().parents[1]))
    if out.exists():
        rec = json.loads(out.read_text())
        if rec["dev_sha256"] != h.hexdigest() or rec["worker_module_sha256"] != module_sha or rec["environment"] != env:
            raise ValueError("resume inputs or audio runtime differ from previous check")
        if set(rec['by_dataset']) != set(rows):
            raise ValueError("resume dataset list differs from frozen source")
        for name, items in rows.items():
            stat = rec["by_dataset"][name]
            if not (stat["passed"]+stat["failed"] == stat["checked"] <= stat["rows"] == len(items)):
                raise ValueError(f"invalid resume counts for {name}")
    else:
        rec = dict(status="running", dev_path=str(path), dev_sha256=h.hexdigest(), expected=expected["totals"]["kept"],
                   checked=0, passed=0, failed=0, blocking=False, by_dataset={
                       name: dict(rows=len(items), checked=0, passed=0, failed=0) for name, items in rows.items()},
                   failures=[], started_utc=now(), elapsed_seconds=0, method="pipeline.rsi_audio.read_wave; crop, channel selection, HQ resampling, duration and canonical float32 PCM SHA-256",
                   worker_module_sha256=module_sha, environment=env)
    start = time.monotonic()
    previous_duration = rec["elapsed_seconds"]
    rec.update(threads=args.threads, host_pid=os.getpid(), resumed_utc=now())

    def publish():
        stats = rec["by_dataset"].values()
        rec["checked"] = sum(r["checked"] for r in stats)
        rec["passed"] = sum(r["passed"] for r in stats)
        rec["failed"] = len(rec["failures"])
        rec["blocking"] = bool(rec["failures"])
        rec["status"] = "complete" if rec["checked"] == rec["expected"] else "running"
        rec.update(updated_utc=now(), elapsed_seconds=round(time.monotonic() - start + previous_duration, 2))
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, out)

    publish()
    with ThreadPoolExecutor(args.threads) as pool:
        for name in ["monsoon_en_in"] + [n for n in rows if n != "monsoon_en_in"]:
            stat = rec["by_dataset"][name]
            for pos in range(stat["checked"], len(rows[name]), 400):
                for err in pool.map(check, rows[name][pos:pos+400]):
                    stat["checked"] += 1
                    if err:
                        rec["failures"].append(err)
                        stat["failed"] += 1
                    else:
                        stat["passed"] += 1
                publish()
            print(name, stat, flush=True)
    if rec["checked"] != rec["expected"] or rec["passed"] + rec["failed"] != rec["expected"]:
        raise RuntimeError("unexpected final validation coverage")
    print(f"{rec['checked']}/{rec['expected']} checked; {rec['failed']} errors; {out}", flush=True)
    return bool(rec["failed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("/hpc_stor01/home/huifei.wang_sx/dataset/dev/dev_without_multispeaker/dev.jsonl"))
    parser.add_argument("--output", type=Path, default=ROOT / "runs/ordinary_rsi_gt_20261210/data/dev_wave_validation.json")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(run(args))
