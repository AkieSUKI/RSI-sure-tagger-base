#!/usr/bin/env python3
"""Project immutable full-Audit base predictions into a new route/cache.

The source cache is never modified.  Outputs are written under the exact
identity that the current RSI runner will request, with a provenance receipt
that records the source cache and manifest hashes.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import run_openasr_rsi_v1 as runner
from rsi_fusion import EXPERTS


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def manifest_ids(path):
    return [row["sample_id"] for row in runner.read_rows(path)]


def project_one(config, expert, source, manifest, output_root, model_hash):
    ids = manifest_ids(manifest)
    expected = set(ids)
    source_rows = {}
    for row in read_rows(source):
        sid = row.get("sample_id")
        if sid in source_rows:
            raise ValueError(f"duplicate source prediction ID: {sid}")
        if row.get("status") not in ("ok", "empty") or not isinstance(row.get("prediction"), str):
            raise ValueError(f"invalid source prediction: {sid}")
        source_rows[sid] = row
    if not expected <= set(source_rows):
        missing = sorted(expected - set(source_rows))[:3]
        extra = sorted(set(source_rows) - expected)[:3]
        raise ValueError(f"source coverage mismatch for {expert}: missing={missing} extra={extra}")
    # Match the dynamic fleet identity used by host_entry.sh: eight GPU lanes
    # with two deterministic sub-shards per lane.
    configured_shards = int(config.get("decode_shards", {}).get(expert, 1))
    shard_count = configured_shards * int(config.get("decode_subshards_per_gpu", 2))
    identity = runner._decode_identity(config, expert, manifest, "", model_hash,
                                       shard_count, scheduler="dynamic_shards_v1")
    import hashlib
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = Path(output_root) / expert / key / "predictions.jsonl.gz"
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=1) as stream:
        for sid in ids:
            stream.write(json.dumps(source_rows[sid], ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(output)
    receipt = output.with_suffix(".receipt.json")
    value = {
        "identity": identity,
        "output": str(output),
        "output_sha256": runner.digest(output),
        "rows": len(ids),
        "projection": {
            "kind": "deterministic_superset_projection",
            "source_full_cache": str(source),
            "source_full_cache_sha256": runner.digest(source),
            "source_manifest_sha256": runner.digest(config["audit_manifest"]),
            "output_manifest": str(manifest),
            "output_manifest_sha256": runner.digest(manifest),
            "output_order": "manifest_order",
            "projection_code_sha256": runner.digest(Path(__file__)),
        },
    }
    receipt.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config = dict(config, _code_sha256={p.name: runner.digest(p) for p in runner.PIPELINE.glob("*.py") if not p.name.startswith("test_")})
    hashes = {e: runner.digest(config["experts"][e]["model"]) for e in EXPERTS}
    sources = {
        "canary_qwen_2_5b": args.source_root / "canary_qwen_2_5b/d6dc3d1e51307efea8bf3afd48b2763bbcfe843385f84b80687be889fda8aa44/predictions.jsonl.gz",
        "hojo_asr_v1": args.source_root / "hojo_asr_v1/b10345015cec67210f798af85961084c5a7bab2e766937a39a317a56a08c308b/predictions.jsonl.gz",
        "ark_asr_3b": args.source_root / "ark_asr_3b/2f1a0ddd2b31502b4e4cc4944da6deaf4938aaa6e5ee500175ece61c70afc1d6/predictions.jsonl.gz",
        "parakeet_tdt_0_6b_v2": args.source_root / "parakeet_tdt_0_6b_v2/7104c7a8314df425304ef57911eae7cb407d12be0fd3df1ea87911e446b8f7c5/predictions.jsonl.gz",
        "qwen3_asr_1_7b_hf": args.source_root / "qwen3_asr_1_7b_hf/bfe442deca667187e9bcc0c76b290472f1db2dd718f2c5456b00c889613ee24d/predictions.jsonl.gz",
    }
    for expert in EXPERTS:
        if not sources[expert].is_file():
            raise FileNotFoundError(sources[expert])
        for manifest in (Path(config["dev_manifest"]), Path(config["audit_manifest"])):
            output, value = project_one(config, expert, sources[expert], manifest,
                                        config["cache_root"], hashes[expert])
            print(json.dumps({"expert": expert, "manifest": str(manifest),
                              "output": str(output), "rows": value["rows"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
