"""Audit a filtered RSI pool against the original pool and the ordered SURE decisions.

Full verification reads six aligned data streams and one ordered decision per
original row. Its JSON report includes the intersection with the historical GT
selection. It writes nothing. Use --receipts-only for a faster checksum check;
that mode does not make any claim about row ownership, order, or speaker status.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT / "runs/ordinary_rsi_gt_20261210/data/train_gt.jsonl"
FILES = {
    "candidates": "train_candidates_1m.jsonl.gz",
    "assignments": "train_assignments_1m.jsonl.gz",
    "predictions": "train_predictions_1m.jsonl.gz",
    "metadata": "train_metadata_1m.jsonl",
    "metadata_report": "train_metadata_1m.jsonl.report.json",
}


def check(valid, message):
    if not valid:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def binary_rows(path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")


def identity(row):
    sid, pcm = row["sample_id"], row["pcm_float32_sha256"]
    check(isinstance(sid, str) and bool(sid), "empty or non-string sample_id")
    check(isinstance(pcm, str) and re.fullmatch(r"[0-9a-f]{64}", pcm),
          f"{sid}: invalid PCM SHA256")
    return sid, pcm


def load_pool(directory):
    receipt = json.loads((directory / "subset_receipt.json").read_bytes())
    check(type(receipt.get("rows")) is int and receipt["rows"] >= 0, f"{directory}: invalid rows")
    check(receipt.get("original_order_preserved") is True, f"{directory}: missing order guarantee")
    paths, hashes = {}, {}
    for kind, name in FILES.items():
        artifact = receipt["artifacts"][kind]
        check(Path(artifact["path"]).name == name, f"{directory}: wrong path for {kind}")
        paths[kind] = directory / name
        hashes[kind] = sha(paths[kind])
        check(hashes[kind] == artifact["sha256"], f"{directory}: {kind} checksum mismatch")
    meta_report = json.loads(paths["metadata_report"].read_bytes())
    check(meta_report["candidate_manifest_sha256"] == hashes["candidates"] and
          meta_report["output_sha256"] == hashes["metadata"],
          f"{directory}: metadata binding mismatch")
    with binary_rows(paths["metadata"]) as metadata:
        metadata_rows = sum(1 for line in metadata if line.strip())
    check(metadata_rows == meta_report["sidecar_rows"], f"{directory}: metadata row count")
    # The original 1M parent has no group sidecar rows. Do not silently accept
    # an unfamiliar nonempty sidecar under a protocol designed for this pool.
    check(metadata_rows == 0, f"{directory}: this audit requires the frozen empty metadata sidecar")
    for field in ("subset_families", "subset_clusters"):
        check(sum(receipt[field].values()) == receipt["rows"], f"{directory}: invalid {field} total")
    return receipt, paths, hashes


def hist_ids(path):
    result = {}
    with binary_rows(path) as file:
        for raw in file:
            sid, pcm = identity(json.loads(raw))
            check(sid not in result, f"historical selection repeats ID {sid}")
            result[sid] = pcm
    return result


def read_expected(src, label, index):
    row = src.readline()
    check(row and row.strip(), f"missing or blank {label} at original row {index}")
    return row


def verify(original, filtered, decisions_path, historical_path, receipts_only=False):
    before, old_files, old_sha = load_pool(original)
    after, new_files, new_sha = load_pool(filtered)
    decision_sha = sha(decisions_path)
    check(after["rows"] <= before["rows"], "filtered pool grew")
    proof_path = filtered / "speaker_filter_receipt.json"
    proof = json.loads(proof_path.read_bytes())
    expected_proof = after["speaker_filter"]
    check(Path(expected_proof["path"]).name == proof_path.name and sha(proof_path) == expected_proof["sha256"],
          "speaker-filter receipt checksum mismatch")
    check(proof["status"] == "verified" and proof["decisions_sha256"] == decision_sha and
          proof["source_pool_receipt_sha256"] == sha(original / "subset_receipt.json"),
          "speaker-filter source/decision binding mismatch")
    if "decisions_receipt_sha256" in proof:
        # Support both a relocated immutable evidence directory and the original
        # path on the receipt. The archive/source hashes are unchanged by relocation.
        decision_receipt = decisions_path.parent / "receipt.json"
        if not decision_receipt.is_file():
            decision_receipt = Path(proof["decisions_receipt"])
        check(sha(decision_receipt) == proof["decisions_receipt_sha256"], "decision receipt changed")
        evidence = json.loads(decision_receipt.read_bytes())
        check(evidence["decisions_sha256"] == decision_sha and evidence["rows"] == before["rows"] and
              evidence["original_candidates_sha256"] == old_sha["candidates"], "upstream evidence binding mismatch")
        chunk_proof = decision_receipt.parent / evidence["archive_chunk_proofs"]
        check(sha(chunk_proof) == evidence["archive_chunks_sha256"], "archived-chunk evidence proof changed")
    check(proof["original_rows"] == before["rows"] and proof["retained"]["rows"] == after["rows"] and
          proof["excluded"]["rows"] == before["rows"] - after["rows"] and
          proof["retained_unknown"]["rows"] + proof["retained_explicit_false"] == after["rows"],
          "speaker-filter receipts disagree about counts")
    excluded_path = filtered / "excluded_multispeaker.jsonl.gz"
    excluded_entry = after["artifacts"]["excluded_multispeaker"]
    check(Path(excluded_entry["path"]).name == excluded_path.name and sha(excluded_path) == excluded_entry["sha256"],
          "multi-speaker exclusion manifest checksum mismatch")
    report = dict(mode="receipts_only" if receipts_only else "full", original_rows=before["rows"],
                  retained_rows=after["rows"], original_sha256=old_sha, filtered_sha256=new_sha,
                  decisions_sha256=decision_sha)
    if receipts_only:
        return report

    historical = hist_ids(historical_path)
    old_families, old_clusters, kept_families, kept_clusters = (Counter() for _ in range(4))
    outcomes, hist_outcomes, removed_family, hist_removed_family = (Counter() for _ in range(4))
    outcome_names = {True: "true", False: "false", None: "unknown"}
    seen, unknown_reasons = set(), Counter()
    n_kept = n = 0
    streams = ("candidates", "assignments", "predictions")
    kept_hash = {k: hashlib.sha256() for k in streams}
    id_hash = hashlib.sha256()
    with ExitStack() as stack:
        old = {key: stack.enter_context(binary_rows(old_files[key])) for key in streams}
        new = {key: stack.enter_context(binary_rows(new_files[key])) for key in streams}
        evidence = stack.enter_context(binary_rows(decisions_path))
        rejected = stack.enter_context(binary_rows(excluded_path))
        for n, candidate in enumerate(old["candidates"], 1):
            if n % 100_000 == 0:
                print(f"auditing original row {n:,}", file=sys.stderr, flush=True)
            raw = {"candidates": candidate}
            raw.update({k: read_expected(old[k], k, n) for k in streams[1:]})
            old_row = {key: json.loads(val) for key, val in raw.items()}
            sid, pcm = identity(old_row["candidates"])
            check(sid not in seen, f"original row {n}: duplicate {sid}")
            seen.add(sid)
            for stream in streams[1:]:
                check(identity(old_row[stream]) == (sid, pcm), f"{stream}: ID or PCM mismatch at {n}")
            decision = json.loads(read_expected(evidence, "speaker decision", n))
            check(identity(decision) == (sid, pcm), f"speaker decision ID or PCM mismatch at {n}")
            status = decision["multi_speaker"]
            check(status is None or type(status) is bool, f"{sid}: non-boolean speaker decision")
            if "speaker_count" in decision:
                count = decision["speaker_count"]
                check((status is None and count is None) or
                      (type(count) is int and count >= 0 and status is (count >= 2)),
                      f"{sid}: exclusion decision disagrees with the SURE speaker count")
            if status is None:
                check(isinstance(decision.get("reason"), str) and decision["reason"].strip(),
                      f"{sid}: unknown decision requires reason")
                unknown_reasons[decision["reason"]] += 1
            name = outcome_names[status]
            family = old_row["candidates"]["family"]
            cluster = str(old_row["assignments"]["cluster"])
            check(str(old_row["predictions"]["cluster"]) == cluster, f"{sid}: prediction cluster mismatch")
            outcomes[name] += 1
            old_families[family] += 1
            old_clusters[cluster] += 1
            if sid in historical:
                check(historical[sid] == pcm, f"{sid}: historical selection has a different PCM")
                hist_outcomes[name] += 1
                if status is True:
                    hist_removed_family[family] += 1
            if status is True:
                rejected_row = json.loads(read_expected(rejected, "exclusion manifest", n))
                check(identity(rejected_row) == (sid, pcm) and rejected_row["multi_speaker"] is True and
                      rejected_row["source_row"] == n and rejected_row["family"] == family and
                      rejected_row["dataset"] == old_row["candidates"]["dataset"] and
                      rejected_row["duration_sec"] == old_row["candidates"]["duration_sec"] and
                      str(rejected_row["cluster"]) == cluster, f"{sid}: exclusion manifest mismatch at {n}")
                removed_family[family] += 1
                continue
            n_kept += 1
            kept_families[family] += 1
            kept_clusters[cluster] += 1
            id_hash.update(sid.encode("utf-8") + b"\n")
            for stream in streams:
                kept_raw = read_expected(new[stream], f"filtered {stream}", n)
                # Identical bytes prove identity, order, PCM, cluster, waveform
                # locator and, for predictions, complete original expert payload.
                check(kept_raw == raw[stream],
                      f"{sid}: row/order/content changed for filtered {stream} at retained row {n_kept}")
                kept_hash[stream].update(kept_raw)
        for key in streams[1:]:
            check(not old[key].readline(), f"excess original {key} rows")
        check(not evidence.readline(), "excess decision rows")
        check(not rejected.readline(), "excess exclusion manifest rows")
        for key in streams:
            check(not new[key].readline(), f"excess filtered {key} rows")

    check(n == before["rows"] and n_kept == after["rows"], "receipt row counts differ from full audit")
    check(n - n_kept == outcomes["true"] and n_kept == outcomes["false"] + outcomes["unknown"],
          "speaker decision totals differ from output")
    check(proof["retained_explicit_false"] == outcomes["false"] and
          proof["retained_unknown"]["rows"] == outcomes["unknown"] and
          proof["unknown_reason_counts"] == dict(unknown_reasons), "speaker receipt outcome mismatch")
    check(proof["kept_ids_order_sha256"] == id_hash.hexdigest() and
          proof["kept_original_bytes_sha256"] == {k: v.hexdigest() for k, v in kept_hash.items()},
          "uncompressed kept-stream / ordered-ID receipt hash mismatch")
    for receipt, families, clusters in ((before, old_families, old_clusters), (after, kept_families, kept_clusters)):
        check(receipt["subset_families"] == dict(families), "per-family receipt mismatch")
        check(receipt["subset_clusters"] == dict(clusters), "per-cluster receipt mismatch")
    check(sum(hist_outcomes.values()) == len(historical), "historical selection is outside the original pool")
    report.update(speaker_counts={k: outcomes[k] for k in outcome_names.values()},
                  removed_rows=outcomes["true"], removed_by_family=dict(removed_family),
                  retained_by_family=dict(kept_families), retained_by_cluster=dict(kept_clusters),
                  historical=dict(rows=len(historical), removed=hist_outcomes["true"],
                                  retained=hist_outcomes["false"]+hist_outcomes["unknown"],
                                  unknown_kept=hist_outcomes["unknown"], removed_by_family=dict(hist_removed_family),
                                  manifest_sha256=sha(historical_path)))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original-dir", type=Path, required=True,
                   help="source pool before publication, or the immutable before_pool backup afterward")
    p.add_argument("--filtered-dir", type=Path, required=True,
                   help="staged pool before publication, or the live pool afterward")
    p.add_argument("--decisions", type=Path, required=True,
                   help="one ordered JSONL row per original sample, with ID/PCM/multi_speaker")
    p.add_argument("--historical-selection", type=Path, default=HISTORICAL,
                   help="historical GT manifest to audit (default: paused baseline)")
    p.add_argument("--receipts-only", action="store_true",
                   help="check file SHA256, totals and metadata bindings only")
    args = p.parse_args()
    result = verify(args.original_dir, args.filtered_dir, args.decisions,
                    args.historical_selection, args.receipts_only)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
