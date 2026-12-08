#!/usr/bin/env python3
"""Proxy evaluation when a gold transcript is unavailable.

The report is explicitly labelled proxy: rover_transcript is an existing
consensus output, not a human GT. It is still useful for detecting whether the
expert-medoid selection is internally consistent and for measuring how many
Qwen samples are correction candidates.
"""

from __future__ import annotations

import argparse
import gzip
import glob
import json
import re
from collections import defaultdict
from typing import Any, Dict, Iterator, List, Mapping, Sequence

try:
    from rapidfuzz.distance import Levenshtein
except ImportError:  # pragma: no cover - only for minimal environments
    Levenshtein = None

TARGET = "qwen3_asr_1_7b_hf"
EXPERTS = ("canary_qwen_2_5b", "hojo_asr_v1", "ark_asr_3b", "parakeet_tdt_0_6b_v2")
WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def toks(value: Any) -> List[str]:
    return WORD_RE.findall(str(value or "").lower())


def distance(a: Sequence[str], b: Sequence[str]) -> int:
    if Levenshtein is not None:
        return int(Levenshtein.distance(a, b))
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(ref: Sequence[str], hyp: Sequence[str]) -> float | None:
    if not ref:
        return None
    return distance(ref, hyp) / float(len(ref))


def iter_rows(paths: Sequence[str]) -> Iterator[Dict[str, Any]]:
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-glob", action="append", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-rows", type=int, default=50000)
    args = ap.parse_args()
    paths = sorted({p for pattern in args.input_glob for p in glob.glob(pattern)})
    sums = defaultdict(float)
    counts = defaultdict(int)
    correction = 0
    rows = 0
    for row in iter_rows(paths):
        if args.max_rows and rows >= args.max_rows:
            break
        rows += 1
        asr = row.get("asr") if isinstance(row.get("asr"), Mapping) else {}
        ref = toks(row.get("rover_transcript"))
        if not ref:
            continue
        for model in (TARGET,) + EXPERTS:
            value = wer(ref, toks(asr.get(model)))
            if value is not None:
                sums[model] += value
                counts[model] += 1
        target = toks(asr.get(TARGET))
        if target != ref:
            correction += 1
    report = {"proxy_reference": "rover_transcript (not human GT)", "rows_scanned": rows, "rows_with_reference": counts[TARGET], "target_diff_rate": correction / float(max(counts[TARGET], 1)), "wer_vs_rover": {k: sums[k] / float(max(counts[k], 1)) for k in (TARGET,) + EXPERTS}, "counts": dict(counts)}
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
