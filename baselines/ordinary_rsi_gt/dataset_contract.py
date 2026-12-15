"""Bind the filtered GT experiment to its selection, live training pool and isolated run directory."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path("/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base")
FILTERED = ROOT / "runs/ordinary_rsi_gt_speaker_filtered_20261210"
HISTORICAL = ROOT / "runs/ordinary_rsi_gt_20261210"
SOURCE_CONFIG = ROOT / "pipeline/configs/ordinary_rsi_dev74k_fulltest_16dcu_epoch225_450.json"
POOL_ROWS = 960421
CANDIDATES_SHA = "f98952351b94d5b26c5aaa0892856d82da8a621e465f2cc36a67434e8a92c652"
POOL_RECEIPT_SHA = "11d40a065436413d2202032820d7400777b6547d0f039094d4cc09bff8586550"


def canonical(path):
    # In VC the two prefixes can be separate bind mounts of the same host path.
    resolved = str(Path(path).resolve())
    return resolved.removeprefix("/aistor") if resolved.startswith("/aistor/hpc_stor") else resolved


def run_root():
    roots = {canonical(os.environ[key]) for key in ("RSI_FLEET_ROOT", "RSI_GT_RUN_ROOT") if os.environ.get(key)}
    if len(roots) > 1:
        raise ValueError("GT output and fleet queue must use the same run root")
    # normalize aliases for artifact paths and stable host/VC run contracts.
    for root in (FILTERED, HISTORICAL):
        if not roots or canonical(root) in roots:
            return root
    raise ValueError("unexpected ordinary GT run root")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def filtered_selection(run, selection):
    if canonical(run) != canonical(FILTERED) or canonical(selection) != canonical(run / "selection/train.jsonl"):
        raise ValueError("filtered experiment requires its own newly frozen selection")
    cfg = load(SOURCE_CONFIG)
    pool = load(cfg["candidate_receipt"])
    proof_path = run / "selection/receipt.json"
    proof = load(proof_path)
    selection_sha = sha(selection)
    if (pool["rows"] != POOL_ROWS or pool["artifacts"]["candidates"]["sha256"] != CANDIDATES_SHA
        or sha(cfg["candidate_receipt"]) != POOL_RECEIPT_SHA or sha(cfg["train_candidates"]) != CANDIDATES_SHA
        or proof["rows"] != 3600 or proof["pool_rows"] != POOL_ROWS
        or proof["selection_sha256"] != selection_sha or proof["train_candidates_sha256"] != CANDIDATES_SHA):
        raise ValueError("filtered GT selection and candidate pool disagree")
    return dict(pool_rows=POOL_ROWS, train_candidates_sha256=CANDIDATES_SHA, pool_receipt_sha256=POOL_RECEIPT_SHA,
                selection_receipt_sha256=sha(proof_path), selection_sha256=selection_sha)
