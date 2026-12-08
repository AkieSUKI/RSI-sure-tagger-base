"""Decide whether a later READ scoring stage warrants one concurrent K100 worker."""
from __future__ import annotations

import datetime
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import uuid

from read_score import audio_key, available_texts, canonical, digest

HERE = Path(__file__).resolve().parent
# In round 1 the CPU needed 18.5 h for 2,002 audios and 7,572 distinct text pairs.
# 90 new audios at the same candidate density, or 350 uncached pairs, is about
# 50 min of that mixed workload. Reuse existing audio tokens whenever available.
MIN_NEW_AUDIO = 90
MIN_NEW_PAIRS = 350


def cpu_misses(run, sources):
    from read_publish import sha
    assets = run / "read_assets"
    model_id = digest([sha(HERE/"read_score.py"), json.loads((assets/"asset_versions.json").read_text()),
                       "cpu", "fp32"])[:12]
    path = run/"read_cache"/f"{model_id}.part0.sqlite"
    pairs = set()
    for source in sources:
        with source.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = audio_key(row)
                for name in ("texts", "candidate_texts"):
                    pairs.update((key,canonical(text)) for text in available_texts(row,name).values())
    audio = {a for a,_ in pairs}
    if path.is_file():
        with sqlite3.connect(path.absolute().as_uri()+"?mode=ro",uri=True,timeout=2) as db:
            if db.execute("SELECT v FROM metadata").fetchall() != [(model_id,)]:
                raise ValueError("Model or scorer ID differs from READ CPU cache")
            pairs.difference_update(db.execute("SELECT a,t FROM scores"))
            audio.intersection_update(a for a,_ in pairs)
            audio.difference_update(a for a, in db.execute("SELECT a FROM tokens"))
    return dict(new_audio=len(audio), new_pairs=len(pairs), cache_id=model_id)


def maybe_submit(run, src, names, iteration):
    """Return True when this decision is final. Transient lookup errors permit later checks."""
    from gang_control import complete
    from queue_status import QueueUnavailable, lookup_receipts
    from read_publish import atomic_json, read_json

    queue = run/"queue"
    marker = src/"read_publication.json"
    intent = queue/f"read-r{iteration}-submit-intent.json"
    report = run/f"read_cpu/r{iteration}/acceleration.json"
    with (queue/f".read-r{iteration}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists() or intent.exists() or any(queue.glob(f"read-r{iteration}-*/")):
            return True
        work = cpu_misses(run, [src/f"{name}.jsonl" for name in names])
        details = dict(iteration=iteration,**work,min_new_audio=MIN_NEW_AUDIO,min_new_pairs=MIN_NEW_PAIRS)
        policy = run/"queue_policy.json"
        if policy.exists() and read_json(policy).get("later_read_device") == "cpu":
            atomic_json(report,dict(details,decision="cpu_only_by_run_policy"))
            return True
        if work["new_audio"] < MIN_NEW_AUDIO and work["new_pairs"] < MIN_NEW_PAIRS:
            atomic_json(report,dict(details,decision="cpu_cache_sufficient"))
            return True
        prior = iteration-1
        previous = sorted(queue.glob(f"gang-r{prior}-*/submission.json"),
                          key=lambda p: read_json(p)["utc"])
        if (not (run/f"round{prior}/iteration.json").is_file() or not previous
                or not complete(run,prior,previous[-1].parent)):
            atomic_json(report,dict(details,decision="waiting_for_previous_eight_card_round"))
            return False
        prior_receipt = previous[-1]
        prior_job = read_json(prior_receipt)["job"]
        try:
            state = lookup_receipts([prior_receipt]).get(prior_job)
        except QueueUnavailable as e:
            atomic_json(report,dict(details,decision="waiting_for_queue_query",message=str(e)))
            return False
        if state not in {"completed", "succeeded"}:
            atomic_json(report,dict(details,decision="waiting_for_resource_release",job=prior_job,state=state))
            return False
        if marker.exists():
            return True
        nonce = uuid.uuid4().hex[:8]
        claim = dict(details,prior_gang_job=prior_job,stage="read",round=iteration,nonce=nonce,
                     label=f"rr-read-r{iteration}-{nonce}",decision="submission_requested",
                     utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        atomic_json(intent,claim)
        cmd = [sys.executable, str(HERE/"vc_stage.py"), "read", "--round", str(iteration), "--run",
               str(run), "--read-nonce", nonce]
        try:
            # A durable intent protects against an unknown scheduler result. Do not
            # repeat the submission after CLI timeouts or a controller restart.
            result=subprocess.run(cmd,capture_output=True,text=True,timeout=130)
            claim.update(decision="submitted" if result.returncode==0 else "submission_unconfirmed",
                         returncode=result.returncode,stdout=result.stdout[-3000:],stderr=result.stderr[-1500:])
        except (subprocess.TimeoutExpired,OSError) as e:
            claim.update(decision="submission_unconfirmed",message=str(e))
        atomic_json(report,claim)
        return True
