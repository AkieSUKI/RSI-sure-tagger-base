"""One round of ordinary RSI with the frozen R1 sample IDs and official transcripts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path("/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base")
sys.path.insert(0, str(ROOT / "pipeline"))
from run_openasr_rsi_v1 import (active_parameters, backend_run, cached_decode, digest,
                                expert_parameters, frozen_json, load_predictions, read_rows,
                                train_settings, write_json, write_rows)
from rsi_epoch_trial import run_epoch_trial
from rsi_metrics import official_aligner, score

from dataset_contract import FILTERED, filtered_selection, run_root
OUT = run_root()
PLAN = ROOT / "baselines/ordinary_rsi_gt"
SOURCE_CONFIG = ROOT / "pipeline/configs/ordinary_rsi_dev74k_fulltest_16dcu_epoch225_450.json"
DEV = ROOT.parent / "dataset/dev/dev_without_multispeaker"
TRAIN = OUT / "data/train_gt.jsonl"
SPLIT = "macro_wer_9_datasets"
QWEN = "qwen3_asr_1_7b_hf"
STEPS = [113, 225, 338, 450]


def read(path):
    return json.loads(Path(path).read_text())


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def report_on(rows, predictions, units):
    subset = {row["sample_id"]: predictions[row["sample_id"]] for row in rows}
    report = score(rows, subset)
    require(sum(d["units"] for d in report["per_dataset"].values()) == units, "scoring unit count")
    report["empty_rate"] = sum(not r["prediction"].strip() for r in subset.values()) / len(subset)
    return report


def context():
    os.chdir(ROOT)
    conf = read(SOURCE_CONFIG)
    ordinary = read(Path(conf["run_root"]) / "run_contract.json")
    receipt = read(OUT / "data/receipt.json")
    require(receipt["train_rows"] == receipt["labels_verified"] == 3600 and
            receipt["target_type"] == "official_supervised_gt" and
            digest(TRAIN) == receipt["train_sha256"], "GT training receipt mismatch")
    dev_hash = receipt["dev"]["sha256"]
    for name, sha in dev_hash.items():
        require(digest(DEV / name) == sha, "Dev version changed: " + name)
    code_files = [PLAN / "run.py", PLAN / "dataset_contract.py", ROOT / "pipeline/run_rsi_expert.sh",
                  *(ROOT / "pipeline" / (n + ".py") for n in
                    ("rsi_audio", "rsi_epoch_trial", "rsi_expert_worker", "rsi_metrics",
                     "rsi_tdt_loss", "run_openasr_rsi_v1")),
                  *(ROOT / "experiments/decode_v2" / (n + ".py") for n in
                    ("backends", "rsi_decode_checkpoint_batched", "rsi_expert_worker_batched", "rsi_manifest_shards"))]
    conf.update(run_root=str(OUT), dev_manifest=str(DEV / "dev.jsonl"),
                legacy_cache_roots=[], train_checkpoint_schedule="half_epoch", max_rounds=1,
                _code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code_files})
    experts = [QWEN, *(e for e in conf["trainable_experts"] if e != QWEN)]
    models = ordinary["models"]
    for e in experts:
        conf["experts"][e]["train"] += ["--train-target-type", "official_supervised_gt"]
    policy = train_settings(conf)
    require(policy["batch_size"] * policy["grad_accum"] == 16 and len(experts) == 5,
            "ordinary expert or batch policy changed")
    require(official_aligner()("This is a test.", "this is a test") == (0, 4), "official scorer")
    scoring = list(read_rows(DEV / "dev_scoring.jsonl"))
    require(len(scoring) == 73158, "Dev scoring row count")
    common = dict(reference_config_sha256=digest(SOURCE_CONFIG), inputs=dict(
        train_manifest_sha256=receipt["train_sha256"], source_selection_sha256=receipt["selection_sha256"],
        dev_manifest_sha256=dev_hash["dev.jsonl"], dev_scoring_sha256=dev_hash["dev_scoring.jsonl"],
        dev_metadata_sha256=dev_hash["metadata.jsonl"], audit_manifest_sha256=ordinary["inputs"]["audit_manifest"],
        test_metadata_sha256=ordinary["inputs"]["test_metadata"]),
        target="official_supervised_gt", train_rows=3600, training_hours_audio=receipt["train_hours"],
        rounds=1, checkpoints=STEPS, training=policy, models=models, code=conf["_code_sha256"])
    if OUT == FILTERED:
        selection = OUT / "selection/train.jsonl"
        bound = filtered_selection(OUT, selection)
        require(bound == receipt.get("pool") and receipt["selection_sha256"] == bound["selection_sha256"] and
                receipt.get("filtered_pool_ids_and_pcm_verified") == 3600 and
                receipt.get("training_manifest_uses_rover_targets") is False and
                receipt["cluster_counts"] == {str(k):300 for k in range(12)}, "filtered pool or GT receipt mismatch")
        common["inputs"].update(train_candidates_sha256=bound["train_candidates_sha256"],
                                pool_receipt_sha256=bound["pool_receipt_sha256"],
                                pool_selection_sha256=bound["selection_sha256"],
                                selection_receipt_sha256=bound["selection_receipt_sha256"])
        common.update(candidate_pool_rows=bound["pool_rows"], init_policy="base_restart", train_data_receipt_sha256=digest(OUT/"data/receipt.json"))
        for e in experts:
            for split, n in (("dev",73158),("audit",75443)):
                baseline = read(OUT / "base" / e / (split+".json"))
                source = baseline["provenance"]
                require(source["checkpoint"] == "base" and source["adapter_sha256"] is None and
                        source["base_sha256"] == models[e] and source["dev_scoring_sha256"] == dev_hash["dev_scoring.jsonl"]
                        and source["audit_manifest_sha256"] == ordinary["inputs"]["audit_manifest"] and
                        baseline["items"] == n, f"{e}: incompatible baseline report")
    return conf, common, experts, scoring


def train_one(e, conf, common, scoring):
    out = OUT / "experts" / e
    weights = common["models"][e]
    # A model mismatch also invalidates reuse of its historical Base predictions.
    require(digest(conf["experts"][e]["model"]) == weights, e + " base model changed")
    [(candidate, lr, epochs)] = expert_parameters(e, active_parameters(conf), conf)
    settings = common["training"]
    seed = conf["seed"] + 1
    contract = out / "candidate_contract.json"
    frozen_json(contract, dict(**common, expert=e, lr=lr, epochs=epochs, seed=seed, candidate=candidate,
                               train_command=conf["experts"][e]["train"], decode_command=conf["experts"][e]["decode"]))
    binding = digest(contract)
    def train(step, directory, previous, scale):
        print(f"{e}: train to step {step}", flush=True)
        backend_run(conf, e, "train", dict(manifest=TRAIN, output=directory, adapter="", seed=seed,
                    lr=lr, epochs=epochs, steps=450, stop_step=step, resume=previous, lr_scale=scale,
                    contract_sha256=binding, **settings), out / "logs" / f"train_{step:06d}.log")

    def evaluate(adapter):
        print(f"{e}: Dev decode {adapter.parent.name}", flush=True)
        path = cached_decode(conf, e, conf["dev_manifest"], str(adapter), OUT / "decode_cache", weights)
        preds = load_predictions(path)
        require(len(preds) == 73347, "Dev decoded row count")
        report = report_on(scoring, preds, 73042)
        print(f"{e}: {adapter.parent.name} Dev macro={report[SPLIT]:.6f}", flush=True)
        return path, report

    best = run_epoch_trial(out, contract_sha256=binding, updates_per_epoch=225, epochs=epochs,
                           checkpoint_interval=settings["checkpoint_interval"],
                           checkpoint_schedule=settings["checkpoint_schedule"],
                           plateau_patience=settings["plateau_patience"], plateau_factor=settings["plateau_factor"],
                           min_lr_scale=settings["min_lr_scale"], train=train, evaluate=evaluate, digest=digest)
    require([p["step"] for p in best["checkpoints"]] == STEPS, "checkpoint steps changed")
    base = read(OUT / "base" / e / "dev.json")
    require(base["provenance"]["dev_scoring_sha256"] == common["inputs"]["dev_scoring_sha256"]
            and base["provenance"]["base_sha256"] == weights and base["items"] == 73158,
            e + " Base was scored on a different Dev or model")
    result = dict(expert=e, best_step=best["best_step"], dev_macro=best["best_dev_score"],
                  base_dev_macro=base[SPLIT], accepted=best["best_dev_score"] < base[SPLIT],
                  adapter=best["adapter"], adapter_sha256=digest(best["adapter"]),
                  dev_predictions=best["dev_predictions"], dev_predictions_sha256=digest(best["dev_predictions"]))
    frozen_json(out / "dev_selection.json", result)
    return e, result


def audit_views(conf, common):
    for name in ("audit_manifest", "test_metadata"):
        require(digest(conf[name]) == common["inputs"][name + "_sha256"], "full Test changed: " + name)
    rows = list(read_rows(conf["audit_manifest"]))
    side = {r["sample_id"]: r for r in read_rows(conf["test_metadata"])}
    audit = {r["sample_id"]: r for r in rows}
    require(len(rows) == len(audit) == 75443 and audit.keys() == side.keys(), "full Test ID coverage")
    for sid, row in audit.items():
        if row["dataset"] == "earnings22_cleaned_aa_chunked":
            row.update({k: side[sid][k] for k in ("parent_id", "chunk_index")})
    dev_ids = set()
    for r in read_rows(conf["dev_manifest"]):
        sid = r["sample_id"]
        a = audit[sid]
        fields = ("audio", "start", "end", "duration_sec", "pcm_sha256")
        require(all(r.get(k) == a.get(k) for k in fields) and
                r["pcm_float32_sha256"] == a["pcm_sha256"], "Dev/Test audio identity mismatch: " + sid)
        dev_ids.add(sid)
    require(len(dev_ids) == 73347, "unexpected Dev coverage")
    extra = OUT / "data/test_extra_audio.jsonl"
    fields = ("sample_id", "dataset", "audio", "start", "end", "duration_sec", "pcm_sha256",
              "channel_policy", "preprocessing_id", "start_sample_16k", "end_sample_16k")
    write_rows(extra, ({k: r[k] for k in fields if k in r} for r in rows if r["sample_id"] not in dev_ids))
    return rows, dev_ids, extra


def audit_one(e, state, conf, common, rows, dev_ids, extra):
    require(digest(state["adapter"]) == state["adapter_sha256"] and
            digest(state["dev_predictions"]) == state["dev_predictions_sha256"], e + " selected artifacts changed")
    remaining = cached_decode(conf, e, str(extra), state["adapter"], OUT / "decode_cache", common["models"][e],
                              gpu_slots=list(range(4)))
    preds, more = load_predictions(state["dev_predictions"]), load_predictions(remaining)
    require(set(preds) == dev_ids and len(more) == 2096 and not preds.keys() & more.keys(), "Test join coverage")
    preds.update(more)
    audit_dir = OUT / "experts" / e / "test"
    combined = audit_dir / "predictions.jsonl.gz"
    write_rows(combined, (preds[r["sample_id"]] for r in rows))
    report = report_on(rows, preds, 75108)
    require(report["reference_words"] == 1654518, "full Test word count")
    write_json(audit_dir / "candidate.json", dict(**report, adapter_sha256=state["adapter_sha256"],
               predictions_sha256=digest(combined), reused_dev=73347, decoded_extra=2096))
    base = read(OUT / "base" / e / "audit.json")
    require(base["items"] == 75443 and base["provenance"]["base_sha256"] == common["models"][e] and
            base["provenance"]["audit_manifest_sha256"] == common["inputs"]["audit_manifest_sha256"],
            "Test Base identity changed")
    final = report if state["accepted"] else base
    def metrics(r):
        return {k: r[k] for k in (SPLIT, "micro_wer", "edits")}
    seconds = []
    for step in STEPS:
        lines = (OUT / "experts" / e / "logs" / f"train_{step:06d}.log").read_text().splitlines()
        markers = [json.loads(s)["train_segment_wall_seconds"] for s in lines if s.startswith('{"train_segment_wall_seconds":')]
        if len(markers) == 1:
            seconds.extend(markers)
    return e, dict(**state, r0_test=metrics(base), r1_test=metrics(report), adopted_test=metrics(final),
                   adopted="R1" if state["accepted"] else "R0",
                   delta_pp={k: 100 * (final[k]-base[k]) for k in (SPLIT, "micro_wer")},
                   training_wall_seconds=sum(seconds) if len(seconds) == len(STEPS) else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    conf, common, experts, scoring = context()
    ready = dict(status="ready",experts=experts, rounds=1, steps=STEPS,
                 inputs=common["inputs"],reference_config_sha256=common["reference_config_sha256"],
                 code=common["code"],models=common["models"],train_data_receipt_sha256=common.get("train_data_receipt_sha256"))
    if args.preflight:
        if OUT == FILTERED:
            frozen_json(OUT / "launch_ready.json", ready)
        print(json.dumps(ready, indent=2))
        return
    require(os.environ.get("RSI_EXECUTION_MODE") == "fleet", "use submit.sh for the GPU run")
    require(OUT == FILTERED and read(OUT / "launch_ready.json") == ready, "GT launch preflight is missing or changed")
    frozen_json(OUT / "run_contract.json", common)
    started = time.time()
    with ThreadPoolExecutor(len(experts)) as pool:
        selected = dict(pool.map(lambda e: train_one(e, conf, common, scoring), experts))
    frozen_json(OUT / "dev_selection.json", selected)
    print("Dev selection frozen for all five experts; starting full Test", flush=True)
    rows, dev_ids, extra = audit_views(conf, common)
    with ThreadPoolExecutor(len(experts)) as pool:
        results = dict(pool.map(lambda e: audit_one(e, selected[e], conf, common, rows, dev_ids, extra), experts))
    write_json(OUT / "final_report.json", dict(test_items=len(rows), dev_decoded=len(dev_ids),
               dev_scored=len(scoring), run_wall_seconds=time.time()-started, experts=results))
    from report import write_report
    write_report()
    print(json.dumps(results[QWEN], indent=2), flush=True)


if __name__ == "__main__":
    main()
