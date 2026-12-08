#!/usr/bin/env python3
"""Compare accepted pseudo labels with the stored weak ROVER proxy.

This joins an audit JSONL emitted by ``make_weighted_rover.py`` back to the
merged shards by sample id.  It is deliberately separate from human-GT
evaluation: the supplied corpus has no reference transcripts.
"""

from __future__ import annotations

import argparse
import gzip
import glob
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Sequence

try:
    from rapidfuzz.distance import Levenshtein
except ImportError:  # pragma: no cover - minimal data-prep environments
    Levenshtein = None

WORD_RE = re.compile(r"[\w']+", re.UNICODE)
TARGET = "qwen3_asr_1_7b_hf"


def toks(value: Any) -> list[str]:
    return WORD_RE.findall(str(value or "").lower())


def wer(hyp: Any, ref: Any) -> float:
    left, right = toks(hyp), toks(ref)
    ref_len = len(right)
    if Levenshtein is not None:
        distance = int(Levenshtein.distance(left, right))
    else:
        if len(left) < len(right):
            left, right = right, left
        prev = list(range(len(right) + 1))
        for i, token in enumerate(left, 1):
            cur = [i]
            for j, other in enumerate(right, 1):
                cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (token != other)))
            prev = cur
        distance = prev[-1]
    return distance / float(max(ref_len, 1))


def rows(paths: Sequence[str]) -> Iterator[Dict[str, Any]]:
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def sid(row: Mapping[str, Any]) -> str:
    return str(row.get("sample_id") or row.get("key") or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-glob", action="append", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()
    accepted: Dict[str, Dict[str, Any]] = {}
    with open(args.audit, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                accepted[str(item.get("sample_id") or item.get("key") or "")] = item
    paths = sorted({p for pattern in args.input_glob for p in glob.glob(pattern)})
    qwen_sum = label_sum = 0.0
    matched = scanned = 0
    for row in rows(paths):
        if args.max_rows and scanned >= args.max_rows:
            break
        scanned += 1
        item = accepted.get(sid(row))
        if item is None:
            continue
        reference = row.get("rover_transcript")
        if not toks(reference):
            continue
        asr = row.get("asr") if isinstance(row.get("asr"), Mapping) else {}
        qwen_sum += wer(asr.get(TARGET), reference)
        label_sum += wer(item.get("label"), reference)
        matched += 1
        if matched == len(accepted):
            break
    result = {
        "reference": "rover_transcript (weak proxy, not human GT)",
        "audit_rows": len(accepted),
        "merged_rows_scanned": scanned,
        "matched_rows": matched,
        "base_qwen3_asr_1_7b_hf_wer": qwen_sum / float(max(matched, 1)),
        "weighted_rover_label_wer": label_sum / float(max(matched, 1)),
        "relative_proxy_improvement": 1.0 - label_sum / float(max(qwen_sum, 1e-12)),
    }
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
