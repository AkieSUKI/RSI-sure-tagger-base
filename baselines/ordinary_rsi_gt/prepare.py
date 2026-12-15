"""Recover official supervised targets for the exact, ordered ordinary RSI R1 selection."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


from dataset_contract import FILTERED, HISTORICAL, ROOT, SOURCE_CONFIG, canonical, filtered_selection, load, run_root

ROUTE = ROOT / "runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450"
EXPECTED_SELECTION = "e5f4685156db5fff33a392ef3b34ac4b305a084f5419eb789d5814d49ab10246"
TARGET = "official_supervised_gt"
KEEP = ("sample_id", "dataset", "family", "split", "audio", "source_audio", "audio_container",
        "audio_format", "audio_byte_offset", "start_sample_16k", "end_sample_16k", "channel_policy",
        "preprocessing_id", "pcm_float32_sha256", "duration_sec", "sample_rate", "cluster")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def publish(path, payload):
    if path.exists():
        if path.read_bytes() == payload:
            return
        raise ValueError(f"Refusing to replace a different existing artifact: {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        out.write(payload)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def mounted(path):
    return str(path).removeprefix("/aistor") if str(path).startswith("/aistor/hpc_stor") else str(path)


def fetch(item):
    path, wanted = item
    expected = {r["source_manifest_sha256"] for _, r in wanted.values()}
    if expected != {digest(path)}:
        raise ValueError(f"official source shard digest mismatch: {path}")
    found = {}
    opener = gzip.open if path.endswith(".gz") else open
    last = max(wanted)
    with opener(path, "rt", encoding="utf8") as stream:
        for n, line in enumerate(stream, 1):
            if n not in wanted:
                continue
            source = json.loads(line)
            pos, selected = wanted[n]
            sid = selected["sample_id"]
            if (source["id"] != sid or selected["split"] != "train"
                or "train" not in source["split"].lower() or not selected["selected"]):
                raise ValueError(f"sample or train-split mismatch: {path}:{n} ({sid})")
            for key in ("dataset", "family", "pcm_float32_sha256", "start_sample_16k", "end_sample_16k",
                        "audio_format", "audio_byte_offset", "duration_sec", "sample_rate", "channel_policy",
                        "preprocessing_id", "source_audio", "audio_container"):
                if mounted(selected.get(key)) != mounted(source.get(key)):
                    raise ValueError(f"{sid}: selected/official {key} differ")
            if mounted(selected["audio"]) != mounted(source["source_audio"]):
                raise ValueError(f"{sid}: training audio differs from supervised source")
            raw = source["text"]
            if (not isinstance(raw, str) or not raw.strip() or
                hashlib.sha256(raw.encode("utf8")).hexdigest() != source["text_sha256"]):
                raise ValueError(f"{sid}: empty or corrupt official target")
            row = {k: selected[k] for k in KEEP if k in selected}
            row.update(label=raw, text="language English<asr_text>" + raw,
                       train_target_type=TARGET, human_gt_used_for_target=True,
                       source_manifest=path, source_record_index=n, official_split=source["split"],
                       source_manifest_sha256=selected["source_manifest_sha256"],
                       text_sha256=source["text_sha256"], label_source_text_sha256=source["text_sha256"])
            found[pos] = row
            if n == last:
                break
    if len(found) != len(wanted):
        raise ValueError(f"missing official records in {path}")
    return found


def dev_receipt(directory, train_rows):
    sys.path.insert(0, str(ROOT / "pipeline"))
    from rsi_metrics import scoring_units
    receipt = json.loads((directory / "receipt.json").read_text())
    names = ("dev.jsonl", "dev_scoring.jsonl", "metadata.jsonl")
    hashes = {name: digest(directory / name) for name in names}
    if any(hashes[n] != receipt["outputs"][n] for n in names):
        raise ValueError("dev files failed publisher digest verification")
    ids = set()
    train_ids = {r["sample_id"] for r in train_rows}
    train_pcm = {r["pcm_float32_sha256"] for r in train_rows}
    with (directory / "dev.jsonl").open() as dev:
        for line in dev:
            row = json.loads(line)
            sid = row["sample_id"]
            if sid in ids or sid in train_ids or row["pcm_float32_sha256"] in train_pcm:
                raise ValueError(f"duplicate Dev or train/Dev overlap: {sid}")
            ids.add(sid)
    with (directory / "dev_scoring.jsonl").open() as src:
        scoring = list(map(json.loads, src))
    if any(r["sample_id"] not in ids for r in scoring):
        raise ValueError("Dev scoring manifest is not a subset of decoded Dev")
    units = Counter(dataset for dataset, *_ in scoring_units(scoring))
    if (len(ids), len(scoring), sum(units.values()), len(units)) != (73347, 73158, 73042, 9):
        raise ValueError(f"unexpected dev version or malformed official scoring units: {directory}")
    return {"directory": str(directory), "real_directory": str(directory.resolve()), "sha256": hashes,
            "decode_rows": len(ids), "hours": receipt["hours"], "scoring_rows": len(scoring),
            "scoring_units": sum(units.values()), "scoring_units_by_dataset": dict(sorted(units.items())),
            "omitted_partial_parent_clips": len(ids) - len(scoring)}


def verify_filtered_membership(selected):
    manifest = Path(load(SOURCE_CONFIG)["train_candidates"])
    needed = {r["sample_id"]: r for r in selected}
    pcm = {r["pcm_float32_sha256"].encode() for r in selected}
    observed = set()
    with gzip.open(manifest, "rb") as src:
        for line in src:
            # The pool SHA was verified immediately before this scan. Parse full
            # records only for requested waveforms; validate ID and source locator.
            if line.split(b'"pcm_float32_sha256":"',1)[1].split(b'"',1)[0] not in pcm:
                continue
            row = json.loads(line)
            sid = row["sample_id"]
            if sid in needed:
                pick = needed[sid]
                if sid in observed or any(row[k] != pick[k] for k in ("pcm_float32_sha256", "merged_line", "merged_shard", "source_manifest_sha256")):
                    raise ValueError(f"filtered pool identity mismatch: {sid}")
                observed.add(sid)
    if observed != needed.keys():
        raise ValueError("selected rows are outside the filtered pool")


def main():
    run = run_root()
    default_selection = run / "selection/train.jsonl" if run == FILTERED else ROUTE / "rounds/iteration_01/selection/train.jsonl"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection", type=Path, default=default_selection)
    ap.add_argument("--dev", type=Path, default=Path("/hpc_stor01/home/huifei.wang_sx/dataset/dev/dev_without_multispeaker"))
    ap.add_argument("--out", type=Path, default=run / "data")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if run == HISTORICAL:
        # Preserve the path spelling in the frozen original GT receipt.
        args.out, args.selection = args.out.resolve(), args.selection.resolve()
    if canonical(args.out) != canonical(run / "data"):
        raise ValueError("selection and GT outputs must share the same run root")
    pool = filtered_selection(run, args.selection) if run == FILTERED else {}
    expected_selection = pool.get("selection_sha256", EXPECTED_SELECTION)
    if digest(args.selection) != expected_selection:
        raise ValueError("source selection differs from frozen ordinary RSI R1")
    with args.selection.open() as stream:
        selected = list(map(json.loads, stream))
    if len(selected) != 3600 or len({r["sample_id"] for r in selected}) != 3600:
        raise ValueError("expected 3600 unique train IDs")
    if Counter(r["cluster"] for r in selected) != Counter({k:300 for k in range(12)}):
        raise ValueError("expected 300 samples for each of 12 frozen clusters")
    if pool:
        verify_filtered_membership(selected)
    groups = defaultdict(dict)
    for pos, row in enumerate(selected):
        path, line = row["source_manifest"], int(row["merged_line"])
        if row["merged_shard"] != path or line <= 0 or line in groups[path]:
            raise ValueError(f"invalid/duplicate official source locator: {path}:{line}")
        groups[path][line] = (pos, row)
    rows = [None] * len(selected)
    with ThreadPoolExecutor(args.workers) as executor:
        for found in executor.map(fetch, groups.items()):
            for pos, row in found.items():
                rows[pos] = row
    dev = dev_receipt(args.dev, rows)
    payload = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode()
    out = args.out / "train_gt.jsonl"
    receipt = {"status": "complete", "target_type": TARGET, "train_path": str(out),
               "train_rows": len(rows), "train_hours": sum(r["duration_sec"] for r in rows) / 3600,
               "train_sha256": hashlib.sha256(payload).hexdigest(),
               "families": dict(sorted(Counter(r["family"] for r in rows).items())),
               "cluster_counts": dict(sorted(Counter(r["cluster"] for r in rows).items())),
               "selected_ids_sha256": hashlib.sha256("".join(r["sample_id"] + "\n" for r in rows).encode()).hexdigest(),
               "selection": str(args.selection), "selection_sha256": expected_selection,
               "official_source_shards_verified": len(groups), "labels_verified": len(rows),
               "training_manifest_uses_rover_targets": False, "dev": dev}
    if pool:
        cfg = load(SOURCE_CONFIG)
        audit = ROOT / cfg["audit_manifest"]
        audit_sha = digest(audit)
        if audit_sha != load(Path(cfg["run_root"]) / "run_contract.json")["inputs"]["audit_manifest"]:
            raise ValueError("frozen official full Test changed")
        train_ids = {r["sample_id"] for r in rows}
        train_pcm = {r["pcm_float32_sha256"] for r in rows}
        with audit.open() as f:
            test_count = 0
            for line in f:
                r = json.loads(line)
                if r["sample_id"] in train_ids or r["pcm_sha256"] in train_pcm:
                    raise ValueError("train/Test ID or PCM overlap: " + r["sample_id"])
                test_count += 1
        if test_count != 75443:
            raise ValueError("unexpected Test view")
        receipt.update(test_overlap_verified_rows=test_count, audit_manifest_sha256=audit_sha,
                       prepare_code_sha256=digest(Path(__file__)))
        receipt["pool"] = pool
        receipt["filtered_pool_ids_and_pcm_verified"] = len(selected)
    args.out.mkdir(parents=True, exist_ok=True)
    publish(out, payload)
    publish(args.out / "receipt.json", (json.dumps(receipt, indent=2, ensure_ascii=False) + "\n").encode())
    print(json.dumps({k: receipt[k] for k in ("train_path", "train_rows", "train_hours", "train_sha256", "families")}))


if __name__ == "__main__":
    main()
