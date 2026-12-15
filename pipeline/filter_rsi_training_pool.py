#!/usr/bin/env python3
"""Stage the existing ordinary RSI 1M pool with SURE-Tagger multi-speaker rows removed.

The three public manifest paths and the five-expert base prediction contract remain
the same. This command only writes a new staging directory and an external receipt;
it never publishes over the input pool.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m"
REUSE = ROOT / "runs/openasr_rsi_small_v1/config/predecoded_train_predictions_1m.receipt.json"
ORIGINAL_RECEIPT_SHA = "9fa495ad557ce16c156da8d8192becce394e859f61c2ce86944de131b62dc5d9"
KEYS = ("candidates", "assignments", "predictions")
REUSE_KEYS = ("train_candidates", "train_assignments", "predictions")
EXCLUDED = "excluded_multispeaker.jsonl.gz"
FILTER = "speaker_filter_receipt.json"
SOURCE_ROWS = 1_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path, opener=open):
    h = hashlib.sha256()
    with opener(path, "rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def stats():
    return {k: defaultdict(lambda: [0, 0.]) for k in ("family", "dataset", "cluster")}


def account(group, row, cluster):
    duration = row["duration_sec"]
    require(type(duration) in (float, int) and math.isfinite(duration) and duration > 0,
            f"invalid duration: {row['sample_id']}")
    for k, value in (("family", row["family"]), ("dataset", row["dataset"]), ("cluster", str(cluster))):
        entry = group[k][value]
        entry[0] += 1
        entry[1] += duration


def describe(group):
    result = {f"by_{k}": {value: {"rows": n, "audio_seconds": sec, "audio_hours": sec / 3600}
                          for value, (n, sec) in sorted(entries.items())} for k, entries in group.items()}
    result["rows"] = sum(n for n, _ in group["family"].values())
    result["audio_seconds"] = sum(sec for _, sec in group["family"].values())
    result["audio_hours"] = result["audio_seconds"] / 3600
    return result


def write_gz(stack, path):
    raw = stack.enter_context(path.open("xb"))
    return stack.enter_context(gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0))


def stage(args):
    source = args.source.resolve()
    output = args.output.resolve()
    external = (args.external_receipt_out or output.with_name(output.name + "." + args.predecoded_receipt.name)).resolve()
    require(not output.exists() and not external.exists(), "staged output and external receipt must be new paths")
    require(not output.is_relative_to(source) and not external.is_relative_to(source)
            and not external.is_relative_to(output), "stage outside the input pool; keep the reuse receipt separate")
    source_receipt = source / "subset_receipt.json"
    require(sha(source_receipt) == ORIGINAL_RECEIPT_SHA, "expected the frozen ordinary RSI 1M source receipt")
    old = load(source_receipt)
    require(old["rows"] == old["target_rows"] == SOURCE_ROWS, "unexpected source size")
    old_reuse = load(args.predecoded_receipt)
    require(old_reuse["rows"] == SOURCE_ROWS and sha(Path(old_reuse["source_contract"])) == old_reuse["source_contract_sha256"],
            "stale source contract for base predictions")
    pieces = old["artifacts"]
    source_files = {k: source / Path(art["path"]).name for k, art in pieces.items()}
    for k, f in source_files.items():
        require(sha(f) == pieces[k]["sha256"], f"source file SHA mismatch: {f}")
    for k, rk in zip(KEYS, REUSE_KEYS):
        require(old_reuse[rk + "_sha256"] == pieces[k]["sha256"] and old_reuse[rk] == pieces[k]["path"],
                f"predecoded prediction receipt refers to a different source: {k}")
    old_metadata = load(source_files["metadata_report"])
    require(source_files["metadata"].stat().st_size == 0 and old_metadata["sidecar_rows"] == 0 and
            old_metadata["candidate_manifest_sha256"] == pieces["candidates"]["sha256"],
            "this 1M pool must have its original empty sparse metadata sidecar")
    proof = load(args.decisions_receipt)
    evidence_sha = sha(args.decisions)
    require(proof.get("decisions_sha256") == evidence_sha, "decision manifest SHA differs from its audit receipt")
    output.parent.mkdir(parents=True, exist_ok=True)
    external.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="." + output.name + "-", dir=output.parent) as private:
        tmp = Path(private) / "pool"
        tmp.mkdir()
        kept, rejected, unresolved = stats(), stats(), stats()
        unknown_reasons = Counter()
        seen = set()
        raw_sha = {k: hashlib.sha256() for k in KEYS}
        sid_sha = hashlib.sha256()
        experts = set(old_reuse["experts"])
        cfg = load(ROOT / "pipeline/configs/ordinary_rsi_dev74k_fulltest_16dcu_epoch225_450.json")
        opener = gzip.open if args.decisions.suffix == ".gz" else open
        with ExitStack() as stack:
            sources = [stack.enter_context(gzip.open(source_files[k], "rb")) for k in KEYS]
            sources.append(stack.enter_context(opener(args.decisions, "rb")))
            writers = {k: write_gz(stack, tmp / source_files[k].name) for k in KEYS}
            dropped = write_gz(stack, tmp / EXCLUDED)
            for n, lines in enumerate(itertools.zip_longest(*sources), 1):
                require(all(line is not None for line in lines), f"aligned streams have different lengths at row {n}")
                c, a, p, decision = map(json.loads, lines)
                sid, pcm = c["sample_id"], c["pcm_float32_sha256"]
                require(isinstance(sid, str) and sid and sid not in seen, f"duplicate/invalid sample ID at {n}: {sid}")
                seen.add(sid)
                require(isinstance(pcm, str) and len(pcm) == 64 and all(ch in "0123456789abcdef" for ch in pcm),
                        f"invalid PCM at {n}: {sid}")
                require(all(r["sample_id"] == sid and r["pcm_float32_sha256"] == pcm for r in (a, p, decision)),
                        f"sample ID or PCM mismatch at {n}: {sid}")
                flag = decision["multi_speaker"]
                reason = decision.get("reason")
                require(type(flag) is bool or (flag is None and isinstance(reason, str) and reason.strip()),
                        f"multi_speaker must be a boolean or an explicitly explained unknown at {n}: {sid}")
                cl = a["cluster"]
                require(type(cl) is int and 0 <= cl < 12 and p["cluster"] == cl and p["distances"] == a["distances"]
                        and p["family"] == c["family"] and p["duration_sec"] == c["duration_sec"],
                        f"prediction/assignment/candidate disagree at {n}: {sid}")
                require(set(p["experts"]) == set(p["expert_status"]) == experts and
                        all(isinstance(p["experts"][e], str) and p["expert_status"][e] in ("ok", "empty") for e in experts)
                        and p["embedding_ref"].get("catalog") == cfg["embeddings"], f"prediction provenance mismatch: {sid}")
                if flag:
                    account(rejected, c, cl)
                    detail = dict(sample_id=sid, pcm_float32_sha256=pcm, source_row=n, family=c["family"],
                                  dataset=c["dataset"], cluster=cl, duration_sec=c["duration_sec"], multi_speaker=True)
                    dropped.write((json.dumps(detail, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
                else:
                    account(kept, c, cl)
                    if flag is None:
                        account(unresolved, c, cl)
                        unknown_reasons[reason] += 1
                    sid_sha.update(sid.encode("utf-8") + b"\n")
                    for k, line in zip(KEYS, lines):
                        raw_sha[k].update(line)
                        writers[k].write(line)
                if n % 100_000 == 0:
                    print(f"validated {n:,} original rows", flush=True)
        keep, drop, unknown = describe(kept), describe(rejected), describe(unresolved)
        require(len(seen) == keep["rows"] + drop["rows"] == SOURCE_ROWS and keep["rows"], "decision coverage mismatch")
        if "multi_speaker_true" in proof:
            require(drop["rows"] == proof["multi_speaker_true"], "decision receipt removed row count mismatch")
        if "multi_speaker_false" in proof:
            require(keep["rows"] - unknown["rows"] == proof["multi_speaker_false"], "decision receipt false row count mismatch")
        if "multi_speaker_unknown" in proof:
            require(unknown["rows"] == proof["multi_speaker_unknown"], "decision receipt unknown row count mismatch")
        for k, key in (("family", "subset_families"), ("cluster", "subset_clusters")):
            totals = {v: kept[k][v][0] + rejected[k][v][0] for v in set(kept[k]) | set(rejected[k])}
            require(totals == old[key], f"{k} count mismatch with frozen receipt")
        del seen
        # Re-read each complete gzip, including its CRC/end marker; identical SHA of
        # original retained bytes proves contents, order, IDs and embedding_refs.
        artifacts = dict()
        for k in KEYS:
            p = tmp / source_files[k].name
            require(sha(p, gzip.open) == raw_sha[k].hexdigest(), f"staged gzip verification failed: {p.name}")
            artifacts[k] = dict(path=pieces[k]["path"], sha256=sha(p))
        meta = tmp / source_files["metadata"].name
        meta.write_bytes(b"")
        mreport = tmp / source_files["metadata_report"].name
        dump(mreport, dict(old_metadata, candidate_manifest_sha256=artifacts["candidates"]["sha256"]))
        for k, p in (("metadata", meta), ("metadata_report", mreport)):
            artifacts[k] = dict(path=pieces[k]["path"], sha256=sha(p))
        publish = Path(pieces["candidates"]["path"]).parent
        artifacts["excluded_multispeaker"] = dict(path=str(publish / EXCLUDED), sha256=sha(tmp / EXCLUDED))
        filter_info = dict(protocol="ordinary_rsi_sure_tagger_speaker_filter_v1", status="verified", no_refill=True,
                           exclusion_rule="remove exactly multi_speaker == true",
                           source_pool_receipt_sha256=ORIGINAL_RECEIPT_SHA,
                           source_pool_artifacts=pieces, original_rows=SOURCE_ROWS, retained=keep, excluded=drop,
                           retained_explicit_false=keep["rows"] - unknown["rows"], retained_unknown=unknown,
                           unknown_reason_counts=dict(sorted(unknown_reasons.items())),
                           decisions=str(args.decisions.resolve()), decisions_sha256=evidence_sha,
                           decisions_receipt=str(args.decisions_receipt.resolve()), decisions_receipt_sha256=sha(args.decisions_receipt),
                           kept_ids_order_sha256=sid_sha.hexdigest(), excluded_audit=artifacts["excluded_multispeaker"],
                           kept_original_bytes_sha256={k: h.hexdigest() for k, h in raw_sha.items()})
        dump(tmp / FILTER, filter_info)
        artifacts["speaker_filter"] = dict(path=str(publish / FILTER), sha256=sha(tmp / FILTER))
        subset = dict(old, status="speaker_filtered_subset_prepared", rows=keep["rows"], target_rows=keep["rows"],
                      subset_clusters={k: v["rows"] for k, v in keep["by_cluster"].items()},
                      subset_families={k: v["rows"] for k, v in keep["by_family"].items()}, artifacts=artifacts,
                      selection=old["selection"] + "; then remove SURE-Tagger multi_speaker=true without replacement",
                      speaker_filter=artifacts["speaker_filter"],
                      original_stratification=dict(rows=SOURCE_ROWS, quotas=old["quotas"], sampling=old["sampling"]))
        subset["quotas"] = subset["subset_clusters"]
        dump(tmp / "subset_receipt.json", subset)
        reuse = dict(old_reuse, rows=keep["rows"])
        for k, rk in zip(KEYS, REUSE_KEYS):
            reuse[rk + "_sha256"] = artifacts[k]["sha256"]
        # Publish staging only once all checks have passed.
        dump(external, reuse)
        tmp.rename(output)
    print(json.dumps(dict(output=str(output), external_receipt=str(external), retained=keep["rows"],
                          excluded=drop["rows"], retained_unknown=unknown["rows"], retained_hours=keep["audio_hours"]), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=POOL)
    parser.add_argument("--predecoded-receipt", type=Path, default=REUSE)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--decisions-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external-receipt-out", type=Path)
    stage(parser.parse_args())
