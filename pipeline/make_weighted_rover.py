#!/usr/bin/env python3
"""Cluster-conditioned weighted medoid ROVER for the first training round.

The calibration reference is the existing rover transcript because no human
GT is present in the supplied rows. The resulting reliability table and all
outputs are marked weak/proxy and must be replaced by GT-scored values when a
dev set becomes available.
"""

from __future__ import annotations

import argparse
import gzip
import glob
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Tuple

from rapidfuzz.distance import Levenshtein

TARGET = "qwen3_asr_1_7b_hf"
EXPERTS = ("canary_qwen_2_5b", "hojo_asr_v1", "ark_asr_3b", "parakeet_tdt_0_6b_v2", TARGET)
WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def toks(value: Any) -> List[str]:
    return WORD_RE.findall(str(value or "").lower())


def wer(ref: Sequence[str], hyp: Sequence[str]) -> float:
    return Levenshtein.distance(ref, hyp) / float(max(len(ref), 1))


def iter_rows(paths: Sequence[str]) -> Iterator[Dict[str, Any]]:
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def weighted_medoid(texts: Mapping[str, str], weights: Mapping[str, float]) -> Tuple[str, float, float]:
    tokenized = {k: toks(v) for k, v in texts.items() if toks(v)}
    if not tokenized:
        return "", 0.0, 0.0
    scores = {}
    for candidate, candidate_tokens in tokenized.items():
        scores[candidate] = sum(weights.get(other, 1.0) * wer(candidate_tokens, other_tokens) for other, other_tokens in tokenized.items() if other != candidate)
    ordered = sorted(scores, key=lambda k: (scores[k], k))
    best = ordered[0]
    margin = (scores[ordered[1]] - scores[best]) if len(ordered) > 1 else 0.0
    confidence = 1.0 / (1.0 + scores[best])
    return texts[best], confidence, margin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-glob", action="append", required=True)
    ap.add_argument("--assignments", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-rows", type=int, default=100000)
    ap.add_argument("--calibration-rows", type=int, default=20000)
    ap.add_argument("--max-examples", type=int, default=50000)
    ap.add_argument("--min-confidence", type=float, default=0.78)
    args = ap.parse_args()
    paths = sorted({p for pattern in args.input_glob for p in glob.glob(pattern)})
    # Weak calibration: estimate cluster-specific expert quality against the
    # existing ROVER text, with a conservative floor for sparse clusters.
    #
    # This is intentionally a separate pass.  The original prototype cached
    # every input row in memory, which made a full 6.3M-row run need hundreds
    # of GB and defeated the streaming design used by the clustering stage.
    # Re-opening gzip shards is cheap compared with token medoid computation
    # and keeps memory bounded by one JSON row.
    sums: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: Dict[int, int] = defaultdict(int)
    calibration_seen = 0
    with open(args.assignments, encoding="utf-8") as assignments:
      for index, row in enumerate(iter_rows(paths)):
        if args.max_rows and index >= args.max_rows:
            break
        line = assignments.readline()
        if not line:
            break
        if args.calibration_rows and calibration_seen >= args.calibration_rows:
            break
        assignment = json.loads(line)
        cluster = int(assignment["cluster"])
        asr = row.get("asr") if isinstance(row.get("asr"), Mapping) else {}
        reference = toks(row.get("rover_transcript"))
        if reference:
            counts[cluster] += 1
            for expert in EXPERTS:
                value = str(asr.get(expert) or "")
                if value:
                    sums[cluster][expert] += wer(reference, toks(value))
        calibration_seen += 1
    reliability: Dict[str, Dict[str, float]] = {}
    for cluster in sorted(counts):
        n = max(counts[cluster], 1)
        losses = {expert: sums[cluster][expert] / n for expert in EXPERTS}
        # Convert error to positive reliability. Temperature 3 keeps weights
        # close enough that a weak proxy cannot erase an expert.
        reliability[str(cluster)] = {expert: math.exp(-3.0 * min(loss, 3.0)) for expert, loss in losses.items()}
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "proxy_reliability.json").write_text(json.dumps({"basis": "rover_transcript proxy; no GT", "counts": counts, "losses": {str(c): {e: sums[c][e] / max(counts[c], 1) for e in EXPERTS} for c in counts}, "weights": reliability}, ensure_ascii=False, indent=2), encoding="utf-8")
    train_count = 0
    accepted = 0
    with (out / "train.jsonl").open("w", encoding="utf-8") as train, (out / "audit.jsonl").open("w", encoding="utf-8") as audit, open(args.assignments, encoding="utf-8") as assignments:
        for index, row in enumerate(iter_rows(paths)):
            if args.max_rows and index >= args.max_rows:
                break
            line = assignments.readline()
            if not line:
                break
            assignment = json.loads(line)
            if train_count >= args.max_examples:
                break
            cluster = str(int(assignment["cluster"]))
            asr = row.get("asr") if isinstance(row.get("asr"), Mapping) else {}
            status = row.get("asr_status") if isinstance(row.get("asr_status"), Mapping) else {}
            texts = {e: str(asr.get(e) or "") for e in EXPERTS if str(asr.get(e) or "").strip() and status.get(e, "ok") in ("ok", None)}
            if len(texts) < 3:
                continue
            label, confidence, margin = weighted_medoid(texts, reliability.get(cluster, {}))
            if confidence < args.min_confidence:
                continue
            source = row.get("source") if isinstance(row.get("source"), Mapping) else {}
            audio = source.get("audio_path") or source.get("path")
            if not audio:
                audio_source = row.get("audio_source") if isinstance(row.get("audio_source"), Mapping) else {}
                audio = audio_source.get("source_path") or audio_source.get("path")
            if not isinstance(audio, str) or not os.path.exists(audio):
                continue
            target = str(asr.get(TARGET) or "")
            rover = str(row.get("rover_transcript") or "")
            item = {"audio": audio, "text": f"language English<asr_text>{label.strip()}", "sample_id": row.get("sample_id") or row.get("key"), "cluster": int(cluster), "confidence": confidence, "margin": margin, "target_wer_to_label": wer(toks(label), toks(target)), "rover_wer_to_label": wer(toks(label), toks(rover)) if rover else None, "label": label}
            train.write(json.dumps({"audio": audio, "text": item["text"]}, ensure_ascii=False) + "\n")
            audit.write(json.dumps(item, ensure_ascii=False) + "\n")
            accepted += 1
            train_count += 1
    report = {"rows_calibrated": calibration_seen, "rows_scanned_for_output": index + 1 if 'index' in locals() else 0, "accepted": accepted, "experts": EXPERTS, "k": len(reliability), "proxy_reference": "rover_transcript (not human GT)", "memory_mode": "two_pass_streaming"}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
