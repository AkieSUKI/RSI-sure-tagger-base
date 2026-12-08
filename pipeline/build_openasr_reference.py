#!/usr/bin/env python3
"""Build the OpenASR cluster contract from sure-tagger acoustic tags.

The OpenASR manifest is a flattened leaderboard view, while the old RSI
clusterer consumes the nested ``tags`` object produced by sure-tagger.  This
adapter joins those two representations and then runs the same fixed
sure-tagger acoustic-tag feature pipeline as ``build_reference.py``.  The K-means fit uses test audio
tags only; train candidates are mapped to the frozen test medoids afterwards.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from features import NUMERIC_PATHS, extract_raw, row_id, source_audio, vectorize


DATASET_ALIASES = {
    "hf_ami_cleaned": "ami_cleaned",
    "hf_earnings22_cleaned_aa": "earnings22_cleaned_aa_chunked",
    "hf_gigaspeech_cleaned": "gigaspeech_cleaned",
    "hf_librispeech_test_clean": "librispeech_test_clean",
    "hf_librispeech_test_other": "librispeech_test_other",
    "hf_monsoon_en_in": "monsoon_en_in",
    "hf_spgispeech": "spgispeech",
    "hf_urgent2024": "urgent2024",
    "hf_voxpopuli_cleaned_aa": "voxpopuli_cleaned_aa",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def norm_dataset(value: Any) -> str:
    text = str(value or "")
    return DATASET_ALIASES.get(text, text)


def build_sure_index(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(path):
        # The result rows also contain transcripts and provenance blobs.  Only
        # the structured labels are needed for this join; retaining the rest
        # needlessly multiplies memory while fitting K-means.
        compact = {"tags": row.get("tags"), "sample_id": row.get("sample_id")}
        metadata = row.get("source_metadata") or {}
        uttid = metadata.get("hf_uttid") or row.get("uttid")
        dataset = metadata.get("hf_dataset") or row.get("dataset")
        if uttid and dataset:
            index[(norm_dataset(dataset), str(uttid))] = compact
        if row.get("sample_id"):
            sample_id = str(row["sample_id"])
            index[("sample_id", sample_id)] = compact
            # Some sure-tagger shards omit source_metadata.  Their sample IDs
            # still carry the OpenASR utterance after the ``__`` separator.
            if "__" in sample_id:
                index[(norm_dataset(dataset), sample_id.split("__", 1)[1])] = compact
    return index


def join_test_rows(manifest: Path, sure_index: Mapping[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    joined: list[dict[str, Any]] = []
    missing: list[str] = []
    for row in read_jsonl(manifest):
        key = (norm_dataset(row.get("dataset")), str(row.get("uttid") or ""))
        sure = sure_index.get(key) or sure_index.get(("sample_id", str(row.get("sample_id") or row.get("id"))))
        if sure is None or not isinstance(sure.get("tags"), Mapping):
            missing.append(str(row.get("sample_id") or row.get("id")))
            continue
        item = {
            key: row.get(key)
            for key in ("sample_id", "id", "dataset", "uttid", "audio", "source", "duration_sec", "pcm_sha256", "audio_sha256")
            if key in row
        }
        item["tags"] = sure["tags"]
        item["sure_tagger_sample_id"] = sure.get("sample_id")
        item["feature_source"] = "sure_tagger_results/all.jsonl"
        joined.append(item)
    if missing:
        raise RuntimeError(f"missing nested sure-tagger tags for {len(missing)} test rows; first={missing[:3]}")
    return joined


def join_train_rows(manifest: Path) -> list[dict[str, Any]]:
    rows = list(read_jsonl(manifest))
    by_shard: dict[str, dict[int, dict[str, Any]]] = collections.defaultdict(dict)
    inline: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        # New receipt-bound candidate manifests may already contain the
        # label-free acoustic tags.  Prefer those over an external shard
        # lookup; this also makes the builder compatible with candidates that
        # were produced without legacy merged_shard/merged_line fields.
        if isinstance(row.get("tags"), Mapping):
            item = dict(row)
            item["feature_source"] = "candidate_inline_tags"
            inline[str(row.get("sample_id"))] = item
            continue
        shard = row.get("merged_shard")
        line = row.get("merged_line")
        if not shard or not isinstance(line, int):
            raise RuntimeError(
                f"train row {index} lacks acoustic tags: provide inline tags or "
                "receipt-bound merged_shard/merged_line"
            )
        by_shard[str(shard)][line] = row
    found: dict[str, dict[str, Any]] = {}
    found.update(inline)
    for shard, wanted in by_shard.items():
        opener = gzip.open if str(shard).endswith(".gz") else open
        with opener(shard, "rt", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if line_no not in wanted:
                    continue
                sure = json.loads(line)
                if not isinstance(sure.get("tags"), Mapping):
                    raise RuntimeError(f"missing nested tags in {shard}:{line_no}")
                item = dict(wanted[line_no])
                item["tags"] = sure["tags"]
                item["feature_source"] = f"{shard}:{line_no}"
                if item.get("sample_id") != sure.get("sample_id"):
                    raise RuntimeError(f"train sample mismatch at {shard}:{line_no}")
                found[str(item["sample_id"])] = item
    if len(found) != len(rows):
        raise RuntimeError(f"joined {len(found)} train rows, expected {len(rows)}")
    return [found[str(row["sample_id"])] for row in rows]


def robust_stats(rows: Iterable[dict[str, Any]]) -> tuple[dict[str, float], dict[str, float]]:
    values_by_path: dict[str, list[float]] = {path: [] for path, _axis in NUMERIC_PATHS}
    for raw in rows:
        for path in values_by_path:
            value = raw.get(path)
            if value is not None:
                values_by_path[path].append(float(value))
    centers: dict[str, float] = {}
    spreads: dict[str, float] = {}
    for path, values in values_by_path.items():
        values.sort()
        if not values:
            centers[path], spreads[path] = 0.0, 1.0
            continue
        q1 = values[(len(values) - 1) // 4]
        q3 = values[3 * (len(values) - 1) // 4]
        centers[path] = float(statistics.median(values))
        spreads[path] = max(float(q3 - q1), 1e-6)
    return centers, spreads


def make_assignment(row: Mapping[str, Any], medoids: np.ndarray, centers: Mapping[str, float], spreads: Mapping[str, float], vector: np.ndarray | None = None) -> dict[str, Any]:
    if vector is None:
        vector = np.asarray(vectorize(extract_raw(row), centers, spreads, {}), dtype=np.float32)
    distances = np.linalg.norm(medoids - vector, axis=1)
    order = np.argsort(distances)
    return {
        "sample_id": row_id(row),
        "cluster": int(order[0]),
        "distances": [round(float(x), 6) for x in distances],
        "margin": round(float(distances[order[1]] - distances[order[0]]), 6),
        "support": round(float(1.0 / (1.0 + distances[order[0]])), 6),
        "dataset": row.get("dataset"),
        "audio": source_audio(row) or row.get("audio"),
        "audio_sha256": row.get("audio_sha256") or row.get("pcm_sha256") or row.get("pcm16_sha256"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--sure-tagger-results", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=300)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    sure_index = build_sure_index(args.sure_tagger_results)
    test_rows = join_test_rows(args.test_manifest, sure_index)
    train_rows = join_train_rows(args.train_manifest)
    if len(test_rows) < args.k:
        raise RuntimeError(f"only {len(test_rows)} test rows, need k={args.k}")

    test_raw = [extract_raw(row) for row in test_rows]
    centers, spreads = robust_stats(test_raw)
    test_vectors = np.asarray([vectorize(raw, centers, spreads, {}) for raw in test_raw], dtype=np.float32)
    km = MiniBatchKMeans(
        n_clusters=args.k,
        random_state=args.seed,
        batch_size=args.batch_size,
        init_size=min(len(test_vectors), max(args.k * args.batch_size * 10, 10000)),
        n_init=args.n_init,
        max_iter=args.max_iter,
        reassignment_ratio=0.01,
    )
    km.fit(test_vectors)
    # Keep real medoids, as in the generic RSI cluster builder.
    medoid_rows: list[dict[str, Any]] = []
    for cluster in range(args.k):
        distances = np.linalg.norm(test_vectors - km.cluster_centers_[cluster], axis=1)
        medoid_rows.append(test_rows[int(np.argmin(distances))])
    medoids = np.asarray([vectorize(extract_raw(row), centers, spreads, {}) for row in medoid_rows], dtype=np.float32)

    contract = {
        "version": "openasr-rsi-sure-tagger-acoustic-k12-v1",
        "k": args.k,
        "seed": args.seed,
        "fit_scope": "full OpenASR test manifest acoustic tags; transductive and GT-free",
        "feature_contract": "sure_tagger_acoustic_tags_v1; no ASR/transcript/GT/WER/CER",
        "feature_numeric_paths": [path for path, _axis in NUMERIC_PATHS],
        "feature_binary_paths": ["music_present"],
        "feature_vector_dim": int(test_vectors.shape[1]),
        "hash_buckets": 32,
        "set_features": [path for path, _axis in (("speech_music_events", "content"), ("external_noise_type", "content"))],
        "centers": centers,
        "spreads": spreads,
        "kmeans": {"algorithm": "MiniBatchKMeans", "batch_size": args.batch_size, "n_init": args.n_init, "max_iter": args.max_iter},
        "test_manifest": str(args.test_manifest),
        "test_manifest_sha256": digest(args.test_manifest),
        "sure_tagger_results": str(args.sure_tagger_results),
        "test_rows": len(test_rows),
        "train_rows_mapped": len(train_rows),
    }
    (out / "cluster_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / "medoids.jsonl").open("w", encoding="utf-8") as stream:
        for cluster, row in enumerate(medoid_rows):
            stream.write(json.dumps({"cluster": cluster, "sample_id": row_id(row), "vector": medoids[cluster].tolist(), "raw": extract_raw(row)}, ensure_ascii=False) + "\n")

    counts = collections.Counter()
    with (out / "test_assignments.jsonl").open("w", encoding="utf-8") as stream:
        for row, vector in zip(test_rows, test_vectors):
            item = make_assignment(row, medoids, centers, spreads, vector)
            counts[item["cluster"]] += 1
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    train_counts = collections.Counter()
    with (out / "train_assignments.jsonl").open("w", encoding="utf-8") as stream:
        for row in train_rows:
            item = make_assignment(row, medoids, centers, spreads)
            train_counts[item["cluster"]] += 1
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = {
        "contract": "cluster_contract.json",
        "test_rows": len(test_rows),
        "train_rows": len(train_rows),
        "test_cluster_counts": {str(k): counts[k] for k in range(args.k)},
        "train_cluster_counts": {str(k): train_counts[k] for k in range(args.k)},
        "feature_vector_dim": int(test_vectors.shape[1]),
        "assignment_contract": "same frozen sure-tagger feature space and medoids for test and train",
    }
    (out / "cluster_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
