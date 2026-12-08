#!/usr/bin/env python3
"""Build a scalable K=12 acoustic reference and pseudo-dev set.

Input is one or more JSONL.gz files produced by sure-tagger. The first pass
keeps a deterministic reservoir and robust-scaling statistics. The second pass
fits MiniBatchKMeans and selects real medoid candidates. A third pass assigns
all rows to frozen representatives and performs per-cluster stratified-ish
reservoir sampling without retaining the corpus.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import statistics
from pathlib import Path
from typing import Any, Iterator, List, Sequence, Dict, Tuple

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from features import NUMERIC_PATHS, extract_raw, row_id, source_audio, update_vocab, vectorize


def iter_rows(paths: Sequence[str]) -> Iterator[Dict[str, Any]]:
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def robust_stats(samples: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, float]]:
    centers: Dict[str, float] = {}
    spreads: Dict[str, float] = {}
    for path, _axis in NUMERIC_PATHS:
        values = sorted(float(x[path]) for x in samples if x.get(path) is not None)
        if not values:
            centers[path] = 0.0
            spreads[path] = 1.0
            continue
        center = statistics.median(values)
        q1 = values[(len(values) - 1) // 4]
        q3 = values[3 * (len(values) - 1) // 4]
        centers[path] = float(center)
        spreads[path] = max(float(q3 - q1), 1e-6)
    return centers, spreads


def choose_candidate_rows(rows: Sequence[Dict[str, Any]], labels: np.ndarray, centers: np.ndarray, max_per_cluster: int) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    for cluster in range(centers.shape[0]):
        indices = np.flatnonzero(labels == cluster)
        if len(indices) == 0:
            continue
        distances = np.linalg.norm(np.asarray([rows[i]["vector"] for i in indices]) - centers[cluster], axis=1)
        order = indices[np.argsort(distances)[:max_per_cluster]]
        selected.extend(rows[int(i)] for i in order)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-glob", action="append", required=True, help="glob(s) for merged JSONL.gz")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--sample-size", type=int, default=100000)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--medoid-candidates", type=int, default=512)
    ap.add_argument("--dev-per-cluster", type=int, default=1000)
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()
    import glob

    paths = sorted({p for pattern in args.input_glob for p in glob.glob(pattern)})
    if not paths:
        raise SystemExit("no input files")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    reservoir: List[Dict[str, Any]] = []
    n = 0
    for row in iter_rows(paths):
        if args.max_rows and n >= args.max_rows:
            break
        n += 1
        raw = extract_raw(row)
        item = {"id": row_id(row), "raw": raw, "audio": source_audio(row), "dataset": row.get("dataset"), "hash": row.get("audio_sha256") or row.get("pcm16_sha256")}
        if len(reservoir) < args.sample_size:
            reservoir.append(item)
        else:
            j = rng.randrange(n)
            if j < args.sample_size:
                reservoir[j] = item
    if len(reservoir) < args.k:
        raise SystemExit(f"only {len(reservoir)} usable rows, need at least k={args.k}")
    raw_samples = [x["raw"] for x in reservoir]
    centers, spreads = robust_stats(raw_samples)
    vocab: Dict[str, int] = {}
    for raw in raw_samples:
        update_vocab(vocab, raw)
    for item in reservoir:
        item["vector"] = vectorize(item["raw"], centers, spreads, vocab)
    X = np.asarray([x["vector"] for x in reservoir], dtype=np.float32)
    km = MiniBatchKMeans(n_clusters=args.k, random_state=args.seed, batch_size=args.batch_size, init_size=min(len(X), max(args.k * args.batch_size * 10, 10000)), n_init=10, max_iter=300, reassignment_ratio=0.01)
    labels = km.fit_predict(X)
    candidates = choose_candidate_rows(reservoir, labels, km.cluster_centers_, args.medoid_candidates)
    medoid_items: List[Dict[str, Any]] = []
    for cluster in range(args.k):
        group = [x for x in candidates if int(km.predict(np.asarray([x["vector"]], dtype=np.float32))[0]) == cluster]
        if not group:
            group = [reservoir[int(np.argmin(np.linalg.norm(X - km.cluster_centers_[cluster], axis=1)))]]
        best = min(group, key=lambda x: float(np.linalg.norm(np.asarray(x["vector"]) - km.cluster_centers_[cluster])))
        medoid_items.append(best)
    medoid_vectors = np.asarray([x["vector"] for x in medoid_items], dtype=np.float32)
    contract = {
        "version": "rsi-acoustic-k12-v1",
        "k": args.k,
        "seed": args.seed,
        "source_files": paths,
        "source_rows_seen": n,
        "reservoir_size": len(reservoir),
        "feature_numeric_paths": [p for p, _ in NUMERIC_PATHS],
        "feature_contract": "acoustic_tags_only; no ASR/transcript/GT/WER/CER",
        "centers": centers,
        "spreads": spreads,
        "hash_buckets": 32,
        "vocab": vocab,
        "kmeans": {"algorithm": "MiniBatchKMeans", "batch_size": args.batch_size, "init_size": min(len(X), max(args.k * args.batch_size * 10, 10000)), "n_init": 10, "max_iter": 300},
    }
    (out / "cluster_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "medoids.jsonl").open("w", encoding="utf-8") as handle:
        for cluster, item in enumerate(medoid_items):
            handle.write(json.dumps({"cluster": cluster, "id": item["id"], "audio": item["audio"], "dataset": item["dataset"], "vector": item["vector"], "raw": item["raw"]}, ensure_ascii=False) + "\n")
    dev: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(args.k)}
    counts = [0] * args.k
    seen = 0
    with (out / "cluster_assignments.jsonl").open("w", encoding="utf-8") as assign:
        for row in iter_rows(paths):
            if args.max_rows and seen >= args.max_rows:
                break
            seen += 1
            raw = extract_raw(row)
            vec = np.asarray(vectorize(raw, centers, spreads, vocab), dtype=np.float32)
            distances = np.linalg.norm(medoid_vectors - vec, axis=1)
            order = np.argsort(distances)
            cluster = int(order[0])
            counts[cluster] += 1
            item = {"sample_id": row_id(row), "cluster": cluster, "distances": [round(float(x), 6) for x in distances], "margin": round(float(distances[order[1]] - distances[order[0]]), 6), "support": round(float(1.0 / (1.0 + distances[order[0]])), 6), "dataset": row.get("dataset"), "audio": source_audio(row), "audio_sha256": row.get("audio_sha256") or row.get("pcm16_sha256")}
            assign.write(json.dumps(item, ensure_ascii=False) + "\n")
            bucket = dev[cluster]
            if len(bucket) < args.dev_per_cluster:
                bucket.append(item)
            else:
                j = rng.randrange(counts[cluster])
                if j < args.dev_per_cluster:
                    bucket[j] = item
    with (out / "pseudo_dev_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for cluster in range(args.k):
            for item in sorted(dev[cluster], key=lambda x: x["sample_id"]):
                item = dict(item)
                item["cluster"] = cluster
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = {"rows_assigned": seen, "cluster_counts": counts, "dev_counts": [len(dev[i]) for i in range(args.k)], "k": args.k, "contract": "cluster_contract.json"}
    (out / "cluster_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
