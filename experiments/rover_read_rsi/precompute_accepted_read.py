"""Warm round-two CPU READ inputs once the corresponding accepted predictions have receipts."""
import argparse
import fcntl
import json
import os
from pathlib import Path

from precompute_audit_read import LOCATORS, score_manifest
from read_publish import sha
from read_score import audio_key, canonical


def prepare(run, expert, stage):
    rd = run/"round1"
    worker = rd/"experts"/expert
    decision = json.loads((worker/"decision.json").read_text())
    adapter = worker/"adapter.pt"
    if (decision["expert"] != expert or not decision["accepted"]
            or Path(decision["adapter"]).resolve() != adapter.resolve()):
        raise ValueError("only accepted first-round adapters can produce the next round's candidates")
    adapter_hash = sha(adapter)
    pairs, ids, merged, receipts = set(), set(), [], {}
    for mode, source_name in (("validation", "validation.jsonl"), ("refresh", "refresh_audio.jsonl")):
        source = rd/source_name
        output = worker/f"{mode}_predictions.jsonl"
        receipt = json.loads((worker/f"{mode}_predictions.receipt.json").read_text())
        source_digest, output_digest = sha(source), sha(output)
        if (receipt.get("schema") != 1 or receipt["expert"] != expert or receipt["adapter_sha256"] != adapter_hash
                or receipt["manifest_sha256"] != source_digest or receipt["output_sha256"] != output_digest):
            raise ValueError(f"{mode} receipt does not bind this adapter and its predictions")
        with source.open() as incoming:
            rows = [{k:raw[k] for k in LOCATORS} for line in incoming if (raw:=json.loads(line))]
        with output.open() as predictions:
            records = [json.loads(line) for line in predictions]
        if len(rows) != len(records) or len(rows) != receipt["rows"]:
            raise ValueError(f"{mode} number of predictions differs from the source")
        for row, pred in zip(rows, records):
            sid = row["sample_id"]
            if sid != pred["sample_id"] or sid in ids or not isinstance(pred["prediction"], str):
                raise ValueError(f"{mode} prediction type or sample ID mismatch")
            ids.add(sid)
            pairs.add((audio_key(row), canonical(pred["prediction"])))
            merged.append(dict(row, texts={expert:pred["prediction"]}))
        receipts[mode] = output_digest
    manifest = stage/"accepted_candidates.jsonl"
    tmp = manifest.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for row in merged:
            stream.write(json.dumps(row, ensure_ascii=False)+"\n")
    os.replace(tmp, manifest)
    score_manifest(run, stage, manifest, ids, pairs, expert=expert, adapter_sha256=adapter_hash,
                   prediction_hashes=receipts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--expert", required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if not args.expert.isidentifier():
        parser.error("expert must be a model name")
    stage = run/"precompute"/("r2_read_"+args.expert)
    stage.mkdir(parents=True, exist_ok=True)
    with (stage/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare(run, args.expert, stage)
