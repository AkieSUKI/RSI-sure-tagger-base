"""Prioritize new final transcripts while background workers finish baseline audit scores."""
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from read_acceleration import cpu_misses
from read_publish import atomic_json, sha
from read_score import audio_key, available_texts, canonical


HERE = Path(__file__).resolve().parent
AUDIO_FIELDS = ("audio", "duration_sec", "start_sample_16k", "end_sample_16k", "pcm_float32_sha256")


def load_inputs(path):
    inputs = {}
    with path.open() as data:
        for line in data:
            row = json.loads(line)
            audio = audio_key(row)
            sid = row["sample_id"]
            if audio in inputs:
                raise ValueError("duplicate audio in final READ inputs")
            texts = {canonical(t) for field in ("texts","candidate_texts") for t in available_texts(row,field).values()}
            inputs[audio] = (dict(sample_id=sid, **{key:row[key] for key in AUDIO_FIELDS}), texts)
    return inputs


def required_pairs(inputs):
    return {(audio,text) for audio, (_,texts) in inputs.items() for text in texts}


def priority_work(missing, promised, tokens, warming_audio):
    return {(audio,text) for audio,text in missing-promised if audio in tokens or audio not in warming_audio}


def owner_active(stage):
    with (stage/"worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def priority_input(inputs, selected, path):
    subset = {}
    for audio,text in sorted(selected):
        subset.setdefault(audio,[]).append(text)
    temp = path.with_suffix(".tmp")
    with temp.open("w") as out:
        for audio,texts in subset.items():
            locators, _ = inputs[audio]
            row = dict(locators, texts={str(i):text for i,text in enumerate(texts)})
            out.write(json.dumps(row,ensure_ascii=False)+"\n")
    os.replace(temp,path)


def coordinate(run, source, argv, idle_timeout=1200):
    stage = source.parent
    warm = run/"precompute/audit_read"
    baseline = warm/"baseline_candidates.jsonl"
    start = json.loads((warm/"start.json").read_text())
    if sha(baseline) != start["manifest_sha256"] or sha(HERE/"read_score.py") != start["scorer_sha256"]:
        raise ValueError("audit precompute binding differs from frozen input or scorer")
    ident = cpu_misses(run,[source])["cache_id"]
    if ident != start["initial_misses"]["cache_id"]:
        raise ValueError("audit precompute cache has a different model identity")
    cache = run/"read_cache"/(ident+".part0.sqlite")
    inputs = load_inputs(source)
    required = required_pairs(inputs)
    baseline_inputs = load_inputs(baseline)
    promised = required_pairs(baseline_inputs)
    receipt = stage/"coordination.json"
    evidence = dict(input_sha256=sha(source),cache_id=ident,required=len(required),promised=len(required & promised),
                    new_final_texts=len(required-promised),started_unix=time.time(),priority_batches=[])
    if receipt.is_file():
        previous = json.loads(receipt.read_text())
        if previous["input_sha256"] == evidence["input_sha256"] and previous["cache_id"] == ident:
            evidence = previous
    progress_at = time.monotonic()
    previous_progress = None
    while True:
        with sqlite3.connect(cache.as_uri()+"?mode=ro",uri=True,timeout=30) as db:
            if db.execute("select v from metadata").fetchall() != [(ident,)]:
                raise ValueError("unexpected production READ cache identity")
            observed = set(db.execute("select a,t from scores"))
            tokens = {a for a, in db.execute("select a from tokens")}
        missing = required-observed
        progress = (len(missing),len(tokens & baseline_inputs.keys()),len(promised & observed))
        if progress != previous_progress:
            progress_at = time.monotonic()
            previous_progress = progress
        evidence["remaining_before_full_scorer"] = len(missing)
        if not missing:
            reason = "exact_final_pairs_cached"
        elif not owner_active(warm) or (warm/"verified.json").is_file():
            reason = "warm_worker_finished_or_inactive"
        elif time.monotonic()-progress_at >= idle_timeout:
            reason = "warm_worker_progress_timeout"
        else:
            reason = ""
        if reason:
            evidence.update(decision=reason,elapsed_seconds=time.time()-evidence["started_unix"])
            atomic_json(receipt,evidence)
            return
        ready = priority_work(missing,promised,tokens,baseline_inputs.keys())
        if ready:
            source_priority = stage/"priority.jsonl"
            priority_input(inputs,ready,source_priority)
            args = list(argv)
            args[args.index("--input")+1] = str(source_priority)
            subprocess.run([sys.executable,"-u",str(HERE/"read_score.py"),*args],check=True)
            evidence["priority_batches"].append(dict(pairs=len(ready),complete_unix=time.time()))
        else:
            time.sleep(20)
        evidence.update(decision="active",elapsed_seconds=time.time()-evidence["started_unix"])
        atomic_json(receipt,evidence)


if __name__ == "__main__":
    args = sys.argv[1:]
    source = Path(args[args.index("--input")+1]).absolute()
    run = source.parent.parents[1]
    try:
        coordinate(run, source, args)
    except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError) as exc:
        # Partial priority outputs already reside in the exact production cache.
        # Always let the normal scorer finish and the publisher check the full input.
        print(f"Audit precompute coordination ended: {exc}. Continuing full READ scoring.",flush=True)
    os.execv(sys.executable,[sys.executable,"-u",str(HERE/"read_score.py"),*args])
