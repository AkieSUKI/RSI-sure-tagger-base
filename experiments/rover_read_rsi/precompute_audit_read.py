"""Warm frozen CPU READ audio/text scores from the baseline decodes before the final audit."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time

from read_acceleration import cpu_misses
from read_publish import atomic_json, sha
from read_score import audio_key, canonical
from reward_router import active, candidate_pool, fuse, norm


HERE = Path(__file__).resolve().parent
LOCATORS = ("sample_id", "audio", "duration_sec", "start_sample_16k", "end_sample_16k", "pcm_float32_sha256")


def build_manifest(source, frozen, destination):
    pairs = set()
    ids = set()
    tmp = destination.with_suffix(".tmp")
    with source.open() as incoming, tmp.open("w") as output:
        for line in incoming:
            raw = json.loads(line)
            row = {key: raw[key] for key in (*LOCATORS, "texts", "base_weights")}
            del raw
            sid = row["sample_id"]
            if sid in ids:
                raise ValueError("duplicate sample ID in precompute input")
            ids.add(sid)
            experts = active(row)
            weights = row.pop("base_weights")
            base = norm({expert: weights[expert] for expert in experts})
            configs = candidate_pool(row, (experts, base, None, None), frozen["candidate_count"], frozen["seed"])
            row["candidate_texts"] = {f"w{i:02d}": fuse(experts, w)["label"] for i, w in enumerate(configs)}
            pairs.update((audio_key(row), canonical(t)) for t in (*experts.values(), *row["candidate_texts"].values()))
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, destination)
    return ids, pairs


def merge_completed(private, shared, cache_id, expected, pending_audio, pending_pairs):
    """Copy only already committed observations with an exact model, audio and text match."""
    if not private.exists():
        return
    with sqlite3.connect(private.as_uri() + "?mode=ro", uri=True, timeout=2) as local:
        if not local.execute("select 1 from sqlite_master where name='scores'").fetchone():
            return
        if local.execute("select v from metadata").fetchall() != [(cache_id,)]:
            raise ValueError("private READ cache ID differs")
        tokens = [(a,v) for a,v in local.execute("select a,v from tokens") if a in pending_audio]
        scores = [(a,t,v) for a,t,v in local.execute("select a,t,v from scores") if (a,t) in pending_pairs]
    if any((a,t) not in expected for a,t,_ in scores):
        raise ValueError("unexpected audio/text pair")
    if not (scores or tokens):
        return
    with sqlite3.connect(shared, timeout=1) as official:
        if official.execute("select v from metadata").fetchall() != [(cache_id,)]:
            raise ValueError("production READ cache ID differs")
        official.executemany("insert or ignore into tokens(a,v) values(?,?)", tokens)
        official.executemany("insert or ignore into scores(a,t,v) values(?,?,?)", scores)
    pending_audio.difference_update(a for a,_ in tokens)
    pending_pairs.difference_update((a,t) for a,t,_ in scores)


def precompute(run, stage):
    source = run/"data/audit.jsonl"
    frozen_file = run/"round1/router/router.json"
    manifest = stage/"baseline_candidates.jsonl"
    frozen = json.loads(frozen_file.read_text())
    ids, pairs = build_manifest(source, frozen, manifest)
    score_manifest(run, stage, manifest, ids, pairs, candidate_count=frozen["candidate_count"])


def score_manifest(run, stage, manifest, ids, pairs, **provenance):
    started = time.time()
    before = cpu_misses(run, [manifest])
    cache_id = before["cache_id"]
    shared = run/"read_cache"/f"{cache_id}.part0.sqlite"
    private = stage/"cpu.sqlite"
    receipt = dict(rows=len(ids), distinct_pairs=len(pairs), **provenance,
                   scorer_sha256=sha(HERE/"read_score.py"), manifest_sha256=sha(manifest), initial_misses=before,
                   started_unix=started, device="cpu", precision="fp32")
    marker = stage/"start.json"
    if marker.exists():
        existing = json.loads(marker.read_text())
        if any(existing[k] != receipt[k] for k in ("manifest_sha256", "scorer_sha256", "distinct_pairs")):
            raise ValueError("precompute manifest or scorer changed")
        receipt = existing
    else:
        atomic_json(marker, receipt)
    if not private.exists():
        # Start from a consistent CPU-cache snapshot. The scoring process holds
        # write locks only in the private database during model forwards.
        temp = private.with_suffix(".partial")
        with sqlite3.connect(shared.as_uri() + "?mode=ro", uri=True) as src, sqlite3.connect(temp) as dst:
            src.backup(dst)
        os.replace(temp, private)
    cmd = [str(HERE.parents[2]/"cwh/dots-tts/.venv/bin/python"), "-u", str(HERE/"read_score.py"),
           "--device", "cpu", "--precision", "fp32", "--assets", str(run/"read_assets"),
           "--cache", str(private), "--workers", "1", "--batch-audio", "12", "--batch-texts", "12",
           "--token-budget", "3500", "--input", str(manifest)]
    pending_audio = {a for a,_ in pairs}
    pending_pairs = set(pairs)
    env = dict(os.environ, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    with (stage/"run.log").open("a") as log:
        worker = subprocess.Popen(["nice", "-n", "5", *cmd], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    merge_completed(private, shared, cache_id, pairs, pending_audio, pending_pairs)
                except sqlite3.OperationalError as exc:
                    if "locked" not in str(exc):
                        raise
                if worker.poll() is not None:
                    if worker.returncode:
                        raise RuntimeError(f"READ worker exited {worker.returncode}, see {log.name}")
                    if not pending_pairs and not pending_audio:
                        break
                    time.sleep(3)
                else:
                    try:
                        worker.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()
    after = cpu_misses(run, [manifest])
    if after["new_audio"] or after["new_pairs"]:
        raise RuntimeError("some frozen READ inputs remain uncached")
    atomic_json(stage/"verified.json",dict(**receipt, remaining=after,
                elapsed_seconds=time.time()-receipt["started_unix"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    run = parser.parse_args().run.resolve()
    stage = run/"precompute/audit_read"
    stage.mkdir(parents=True, exist_ok=True)
    with (stage/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        precompute(run, stage)
