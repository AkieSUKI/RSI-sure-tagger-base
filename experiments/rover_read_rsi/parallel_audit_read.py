"""Resume an audit precompute checkpoint on disjoint CPU workers, reusing completed scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace

from precompute_audit_read import merge_completed, score_manifest
from read_acceleration import cpu_misses
from read_publish import atomic_json, sha
from read_score import audio_key, canonical, run_batch


def pairs(row):
    texts = [text for name in ("texts", "candidate_texts") for text in row[name].values() if isinstance(text,str)]
    return {(audio_key(row),canonical(text)) for text in texts}


def write_rows(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
    os.replace(temp, path)


def run_shard(run, stage, chunk, number, seed):
    folder = stage/f"shard{number}"
    folder.mkdir(exist_ok=True)
    manifest = folder/"candidates.jsonl"
    write_rows(manifest, chunk)
    local = folder/"cpu.sqlite"
    if not local.exists():
        temp = local.with_suffix(".partial")
        with sqlite3.connect(seed.as_uri()+"?mode=ro", uri=True) as src, sqlite3.connect(temp) as dst:
            src.backup(dst)
        os.replace(temp, local)
    expected = set().union(*(pairs(row) for row in chunk))
    ids = {row["sample_id"] for row in chunk}
    score_manifest(run,folder,manifest,ids,expected,shard=number)


def checkpoint_keys(seed, identity):
    with sqlite3.connect(seed.as_uri()+"?mode=ro", uri=True) as db:
        if db.execute("select v from metadata").fetchall() != [(identity,)]:
            raise ValueError("checkpoint has another READ model identity")
        return set(db.execute("select a,t from scores")), {a for a, in db.execute("select a from tokens")}


def resume(run, stage):
    full = stage/"baseline_candidates.jsonl"
    initial = json.loads((stage/"start.json").read_text())
    if sha(full) != initial["manifest_sha256"]:
        raise ValueError("frozen audit inputs changed")
    rows = list(map(json.loads,full.read_text().splitlines()))
    audios = [audio_key(row) for row in rows]
    if len(set(audios)) != len(rows) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("sharding requires one distinct audio per row")
    expected = set().union(*(pairs(row) for row in rows))
    identity = initial["initial_misses"]["cache_id"]
    shared = run/"read_cache"/f"{identity}.part0.sqlite"
    seed = stage/"cpu.sqlite"
    cache, tokens = checkpoint_keys(seed, identity)
    already = expected & cache
    seed_audio = tokens & set(audios)
    # Preserve the last single-worker commit, even if it preceded live replication.
    while True:
        try:
            merge_completed(seed, shared, identity, expected, set(seed_audio), set(already))
            break
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc):
                raise
            time.sleep(1)
    loads = [0.,0.]
    chunks = [[],[]]
    pending = [(len(pairs(row)-cache)*row["duration_sec"],row) for row in rows if pairs(row)-cache]
    for load,row in sorted(pending,key=lambda x:(-x[0],x[1]["sample_id"])):
        i = loads.index(min(loads))
        chunks[i].append(row)
        loads[i] += load
    for chunk in chunks:
        chunk.sort(key=lambda row:(row["duration_sec"],row["sample_id"]))
    plan = dict(frozen_manifest_sha256=sha(full), cached_pairs=len(already), cached_audio_tokens=len(seed_audio),
                uncached_pairs=len(expected-already), rows_per_worker=list(map(len,chunks)),
                worker_ids=[[row["sample_id"] for row in chunk] for chunk in chunks],
                started_unix=time.time())
    if (stage/"shards.json").exists():
        old = json.loads((stage/"shards.json").read_text())
        if any(old[key] != plan[key] for key in ("frozen_manifest_sha256","worker_ids","cached_pairs")):
            raise ValueError("existing shard plan differs")
    else:
        atomic_json(stage/"shards.json",plan)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run_shard,run,stage,chunk,i,seed) for i,chunk in enumerate(chunks) if chunk]
        for job in jobs:
            job.result()
    remaining = cpu_misses(run,[full])
    if remaining["new_pairs"] or remaining["new_audio"]:
        raise RuntimeError("the frozen full manifest is not completely cached")
    # Produce the same sidecar as the original scorer, proving full source coverage
    # and preventing any further model inference during output assembly.
    def no_model():
        raise RuntimeError("unexpected cache miss during final sidecar assembly")
    opts = SimpleNamespace(batch_texts=12,token_budget=3500,workers=1)
    with sqlite3.connect(shared.as_uri()+"?mode=ro",uri=True) as db:
        write_rows(full.with_suffix(".read.jsonl"),
                   (record for i in range(0,len(rows),12) for record in run_batch(rows[i:i+12],opts,db,no_model)))
    atomic_json(stage/"verified.json",dict(**initial, remaining=remaining, checkpoint_pairs=len(already),
                new_shard_pairs=len(expected-already), workers=len(jobs), elapsed_seconds=time.time()-initial["started_unix"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    run = parser.parse_args().run.resolve()
    stage = run/"precompute/audit_read"
    with (stage/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        resume(run,stage)
