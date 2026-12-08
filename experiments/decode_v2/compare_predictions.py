"""Compare two complete prediction streams in manifest order without loading a model."""
import argparse
from itertools import zip_longest
import json
from pathlib import Path

from rsi_manifest_shards import read_rows


def compare(manifest, baseline, candidate):
    rows = differences = 0
    examples = []
    for row, old, new in zip_longest(*(read_rows(p) for p in (manifest, baseline, candidate))):
        rows += 1
        if row is None or old is None or new is None:
            raise ValueError(f"row count mismatch at row {rows}")
        sid = row["sample_id"]
        for prediction in (old, new):
            if prediction["sample_id"] != sid:
                raise ValueError(f"expected {sid!r} at row {rows}, got {prediction['sample_id']!r}")
            text = prediction["prediction"]
            if not isinstance(text, str) or prediction["status"] != ("ok" if text else "empty"):
                raise ValueError(f"invalid prediction for {sid!r}")
        if old["prediction"] != new["prediction"]:
            differences += 1
            if len(examples) < 5:
                examples.append(dict(sample_id=sid, baseline=old["prediction"], candidate=new["prediction"]))
    return dict(rows=rows, exact_matches=rows - differences, differences=differences, examples=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "baseline", "candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(args.manifest, args.baseline, args.candidate)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(1 if report["differences"] else 0)
