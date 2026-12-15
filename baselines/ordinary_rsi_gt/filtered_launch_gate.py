"""Bind a new VC submission to the speaker-filtered pool and the verified GT manifest."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NEW_RUN = ROOT / "runs/ordinary_rsi_gt_speaker_filtered_20261210"
CFG = ROOT / "pipeline/configs/ordinary_rsi_dev74k_fulltest_16dcu_epoch225_450.json"
NEW_CANDIDATES = "f98952351b94d5b26c5aaa0892856d82da8a621e465f2cc36a67434e8a92c652"
OLD_TRAIN = "df299048ba61277e04260e2f09cdfa67a05638d4a1436e20e59f45665382ca76"


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    h = sha256()
    with p.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(run):
    if not run.samefile(NEW_RUN):
        raise ValueError("expected the dedicated speaker-filtered run directory")
    cfg = read(CFG)
    pool = read(Path(cfg["candidate_receipt"]))
    proof = read(run / "launch_ready.json")
    data = read(run / "data/receipt.json")
    inp = proof["inputs"]
    verified_train = sha(run / "data/train_gt.jsonl")
    if not (proof["status"] == "ready" and proof["rounds"] == 1 and
            set(proof["experts"]) == set(cfg["trainable_experts"]) and proof["steps"] == [113,225,338,450] and
            proof["reference_config_sha256"] == sha(CFG) and
            pool["rows"] == 960421 and pool["artifacts"]["candidates"]["sha256"] == NEW_CANDIDATES == inp["train_candidates_sha256"] and
            inp["train_manifest_sha256"] == data["train_sha256"] == verified_train != OLD_TRAIN and
            Path(data["selection"]).samefile(run / "selection/train.jsonl") and
            data["training_manifest_uses_rover_targets"] is False and data["train_rows"] == data["labels_verified"] == 3600):
        raise ValueError("CPU preflight, active pool, official GT or run identity differs")
    print(f"GT launch binding verified: filtered pool {pool['rows']}, 3600 official labels, sha256 {verified_train}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    check(ap.parse_args().run)
