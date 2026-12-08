#!/usr/bin/env python3
"""Merge sharded batch Dev reports and recompute corpus and macro WER."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("reports", nargs="+")
    args = ap.parse_args()
    rows = []
    for name in args.reports:
        report = json.loads(Path(name).read_text())
        rows.extend(report["rows"])
    rows.sort(key=lambda row: row["sample_id"])
    edits = sum(row["edits"] for row in rows)
    words = sum(row["reference_words"] for row in rows)
    result = {"model": json.loads(Path(args.reports[0]).read_text()).get("model"),
              "adapter": json.loads(Path(args.reports[0]).read_text()).get("adapter"),
              "items": len(rows), "edits": edits, "reference_words": words,
              "corpus_wer": edits / max(words, 1),
              "macro_wer": sum(row["wer"] for row in rows) / max(len(rows), 1),
              "reference": "independent human GT Dev", "rows": rows,
              "shards": args.reports}
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: result[k] for k in ("items", "edits", "reference_words", "corpus_wer", "macro_wer")}))


if __name__ == "__main__":
    main()
