#!/usr/bin/env python3
"""Construct conservative pseudo labels from the non-target ASR experts.

Qwen3-ASR-1.7B is deliberately excluded from the label anchor. A token-level
medoid of the four other systems is retained only when they agree strongly;
this prevents training the target model to reproduce its own mistakes.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

TARGET = "qwen3_asr_1_7b_hf"
EXPERTS = ("canary_qwen_2_5b", "hojo_asr_v1", "ark_asr_3b", "parakeet_tdt_0_6b_v2")
WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def iter_rows(paths: Sequence[str]) -> Iterator[Dict[str, Any]]:
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def words(text: Any) -> List[str]:
    return WORD_RE.findall(str(text or "").lower())


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def similarity(a: Sequence[str], b: Sequence[str]) -> float:
    if not a and not b:
        return 1.0
    # Multiset F1 is a fast, robust proxy for token edit similarity. The
    # exact Levenshtein routine remains available for audit WER below, but is
    # quadratic and too slow for millions of pseudo-label candidates.
    ca, cb = Counter(a), Counter(b)
    overlap = sum((ca & cb).values())
    return 2.0 * overlap / float(len(a) + len(b) or 1)


def peer_medoid(texts: Mapping[str, str]) -> Tuple[str, float, float]:
    tokenized = {k: words(v) for k, v in texts.items() if words(v)}
    if not tokenized:
        return "", 0.0, 0.0
    scores = {}
    for key, value in tokenized.items():
        sims = [similarity(value, other) for other_key, other in tokenized.items() if other_key != key]
        scores[key] = sum(sims) / float(max(len(sims), 1))
    anchor = max(scores, key=lambda k: (scores[k], len(tokenized[k]), k))
    sorted_scores = sorted(scores.values(), reverse=True)
    margin = sorted_scores[0] - (sorted_scores[1] if len(sorted_scores) > 1 else 0.0)
    return texts[anchor], float(scores[anchor]), float(margin)


def levenshtein_wer(reference: Sequence[str], hypothesis: Sequence[str]) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(reference, hypothesis) / float(len(reference))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-glob", action="append", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--max-examples", type=int, default=100000)
    ap.add_argument("--min-peer-agreement", type=float, default=0.80)
    ap.add_argument("--min-peer-margin", type=float, default=0.03)
    ap.add_argument("--include-matching-target", type=int, default=1)
    args = ap.parse_args()
    import glob

    paths = sorted({p for pattern in args.input_glob for p in glob.glob(pattern)})
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.jsonl"
    audit_path = out / "audit.jsonl"
    stats = Counter()
    examples = 0
    seen = 0
    with train_path.open("w", encoding="utf-8") as train, audit_path.open("w", encoding="utf-8") as audit:
        for row in iter_rows(paths):
            if args.max_rows and seen >= args.max_rows:
                break
            seen += 1
            asr = row.get("asr") if isinstance(row.get("asr"), Mapping) else {}
            status = row.get("asr_status") if isinstance(row.get("asr_status"), Mapping) else {}
            peer = {name: str(asr.get(name) or "") for name in EXPERTS if status.get(name, "ok") in ("ok", None) and str(asr.get(name) or "").strip()}
            if len(peer) < 3:
                stats["too_few_experts"] += 1
                continue
            label, agreement, margin = peer_medoid(peer)
            target = str(asr.get(TARGET) or "")
            target_sim = similarity(words(label), words(target))
            stats["rows_with_peers"] += 1
            stats["peer_agreement_sum"] += agreement
            if agreement < args.min_peer_agreement or margin < args.min_peer_margin:
                stats["low_agreement"] += 1
                continue
            if not args.include_matching_target and target_sim >= 0.999:
                stats["target_already_matches"] += 1
                continue
            audio = None
            source = row.get("source") if isinstance(row.get("source"), Mapping) else {}
            for key in ("audio_path", "path"):
                if isinstance(source.get(key), str) and source.get(key):
                    audio = source[key]
                    break
            audio_source = row.get("audio_source") if isinstance(row.get("audio_source"), Mapping) else {}
            if not audio:
                audio = audio_source.get("source_path") or audio_source.get("path")
            if not isinstance(audio, str) or not os.path.exists(audio):
                stats["missing_audio"] += 1
                continue
            stats["accepted"] += 1
            if target_sim < 0.999:
                stats["correction_candidates"] += 1
            if examples >= args.max_examples:
                continue
            language = "English"
            text = f"language {language}<asr_text>{label.strip()}"
            item = {"audio": audio, "text": text, "sample_id": row.get("sample_id") or row.get("key"), "confidence": round(agreement * (0.5 + 0.5 * min(1.0, margin / 0.2)), 6), "target_similarity": round(target_sim, 6), "peer_anchor": label, "target_text": target, "rover_text": row.get("rover_transcript") or ""}
            train.write(json.dumps({"audio": audio, "text": text}, ensure_ascii=False) + "\n")
            audit.write(json.dumps(item, ensure_ascii=False) + "\n")
            examples += 1
    stats["rows_seen"] = seen
    stats["mean_peer_agreement"] = stats["peer_agreement_sum"] / float(max(stats["rows_with_peers"], 1))
    stats.pop("peer_agreement_sum", None)
    (out / "pseudo_label_report.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
