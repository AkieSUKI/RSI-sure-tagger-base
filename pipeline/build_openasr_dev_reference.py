#!/usr/bin/env python3
"""Fit the frozen acoustic K-means contract on filtered Dev and map all views.

The legacy reference builder fits on the complete Audit/Test manifest.  This
entry point keeps that artifact immutable and creates a versioned contract
whose medoids are fit only on the quality-filtered Dev rows.  Audit and Train
are mapped into the same frozen feature space after the fit.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from build_openasr_reference import (
    build_sure_index,
    digest,
    join_test_rows,
    join_train_rows,
    make_assignment,
    robust_stats,
)
from features import extract_raw, row_id, vectorize


def write_assignments(path: Path, rows, medoids, centers, spreads):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        stream = gzip.open(path, "wt", encoding="utf-8", compresslevel=1)
    else:
        stream = path.open("w", encoding="utf-8")
    with stream:
        for row in rows:
            stream.write(json.dumps(make_assignment(row, medoids, centers, spreads),
                                    ensure_ascii=False, allow_nan=False) + "\n")


def assignment_summary(path: Path, expected_rows: int, k: int) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    seen = set()
    counts = collections.Counter()
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            sid = str(row.get("sample_id"))
            if not sid or sid in seen:
                raise ValueError(f"duplicate/missing assignment ID in {path}: {sid}")
            seen.add(sid)
            distances = row.get("distances")
            if not isinstance(distances, list) or len(distances) != k:
                raise ValueError(f"invalid distance vector in {path}:{line_no}")
            if any(not np.isfinite(float(value)) or float(value) < 0 for value in distances):
                raise ValueError(f"invalid distance value in {path}:{line_no}")
            cluster = int(row.get("cluster", -1))
            if not 0 <= cluster < k:
                raise ValueError(f"invalid cluster in {path}:{line_no}")
            counts[cluster] += 1
    if len(seen) != expected_rows:
        raise ValueError(f"{path} has {len(seen)} rows, expected {expected_rows}")
    return {"rows": len(seen), "cluster_counts": {str(i): counts[i] for i in range(k)},
            "sha256": digest(path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--audit-manifest", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--sure-tagger-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--skip-train", action="store_true",
                        help="fit/map Dev and Audit only; map the large Train pool from the acoustic reuse index separately")
    args = parser.parse_args()
    if args.k != 12:
        raise ValueError("the RSI protocol requires k=12")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    sure_index = build_sure_index(args.sure_tagger_results)
    dev_rows = join_test_rows(args.dev_manifest, sure_index)
    audit_rows = join_test_rows(args.audit_manifest, sure_index)
    train_rows = [] if args.skip_train else join_train_rows(args.train_manifest)
    if len(dev_rows) >= len(audit_rows):
        raise ValueError("filtered Dev must be a strict subset of Audit")
    dev_ids = [row_id(row) for row in dev_rows]
    audit_ids = [row_id(row) for row in audit_rows]
    if len(set(dev_ids)) != len(dev_ids) or len(set(audit_ids)) != len(audit_ids):
        raise ValueError("Dev/Audit manifests contain duplicate sample IDs")
    if not set(dev_ids) < set(audit_ids):
        raise ValueError("Dev IDs are not a strict subset of Audit IDs")

    raw = [extract_raw(row) for row in dev_rows]
    centers, spreads = robust_stats(raw)
    dev_vectors = np.asarray([vectorize(item, centers, spreads, {}) for item in raw], dtype=np.float32)
    if dev_vectors.shape[1] != 96:
        raise ValueError(f"unexpected feature dimension: {dev_vectors.shape[1]}")
    km = MiniBatchKMeans(
        n_clusters=args.k,
        random_state=args.seed,
        batch_size=args.batch_size,
        init_size=min(len(dev_vectors), max(args.k * args.batch_size * 10, 10000)),
        n_init=args.n_init,
        max_iter=args.max_iter,
        reassignment_ratio=0.01,
    )
    km.fit(dev_vectors)
    medoid_rows = []
    for cluster in range(args.k):
        distances = np.linalg.norm(dev_vectors - km.cluster_centers_[cluster], axis=1)
        medoid_rows.append(dev_rows[int(np.argmin(distances))])
    medoids = np.asarray([vectorize(extract_raw(row), centers, spreads, {})
                          for row in medoid_rows], dtype=np.float32)

    contract = {
        "version": "openasr-rsi-sure-tagger-acoustic-k12-dev-fit-v2",
        "k": args.k,
        "seed": args.seed,
        "fit_scope": "filtered_dev",
        "feature_contract": "sure_tagger_acoustic_tags_v1; no ASR/transcript/GT/WER/CER",
        "feature_numeric_paths": ["duration_sec", "silence_ratio", "speech_duration_sec",
                                   "silence_segment_count", "silence_total_sec", "snr_db",
                                   "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl", "dnsmos_p808",
                                   "clipping_ratio", "rms_amplitude", "peak_amplitude", "c50_db",
                                   "rt60_sec"],
        "feature_binary_paths": ["music_present"],
        "feature_vector_dim": int(dev_vectors.shape[1]),
        "hash_buckets": 32,
        "set_features": ["speech_music_events", "external_noise_type"],
        "centers": centers,
        "spreads": spreads,
        "kmeans": {"algorithm": "MiniBatchKMeans", "batch_size": args.batch_size,
                   "n_init": args.n_init, "max_iter": args.max_iter},
        "dev_manifest": str(args.dev_manifest),
        "dev_manifest_sha256": digest(args.dev_manifest),
        "audit_manifest": str(args.audit_manifest),
        "audit_manifest_sha256": digest(args.audit_manifest),
        "test_manifest_sha256": digest(args.audit_manifest),
        "sure_tagger_results": str(args.sure_tagger_results),
        "dev_rows": len(dev_rows),
        "audit_rows": len(audit_rows),
        "train_rows_mapped": len(train_rows),
    }
    (out / "cluster_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / "medoids.jsonl").open("w", encoding="utf-8") as stream:
        for cluster, row in enumerate(medoid_rows):
            stream.write(json.dumps({"cluster": cluster, "sample_id": row_id(row),
                                     "vector": medoids[cluster].tolist(),
                                     "raw": extract_raw(row)}, ensure_ascii=False) + "\n")

    paths = {
        "dev_assignments": out / "dev_assignments.jsonl",
        "audit_assignments": out / "audit_assignments.jsonl",
        "train_assignments": out / "train_assignments.jsonl.gz",
    }
    write_assignments(paths["dev_assignments"], dev_rows, medoids, centers, spreads)
    write_assignments(paths["audit_assignments"], audit_rows, medoids, centers, spreads)
    if train_rows:
        write_assignments(paths["train_assignments"], train_rows, medoids, centers, spreads)
    elif paths["train_assignments"].exists():
        paths["train_assignments"].unlink()
    summary_specs = [
            ("dev_assignments", paths["dev_assignments"], len(dev_rows)),
            ("audit_assignments", paths["audit_assignments"], len(audit_rows)),
        ]
    if train_rows:
        summary_specs.append(("train_assignments", paths["train_assignments"], len(train_rows)))
    summaries = {name: assignment_summary(path, expected, args.k)
                 for name, path, expected in summary_specs}
    contract["assignment_sha256"] = {name: value["sha256"] for name, value in summaries.items()}
    (out / "cluster_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {"contract": str(out / "cluster_contract.json"), "fit_scope": "filtered_dev",
               "dev_rows": len(dev_rows), "audit_rows": len(audit_rows),
               "train_rows": len(train_rows), "feature_vector_dim": int(dev_vectors.shape[1]),
               "assignments": summaries}
    (out / "reference_receipt.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
