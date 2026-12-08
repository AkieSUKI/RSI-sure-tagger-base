#!/usr/bin/env python3
"""Five reproducible proxy-RSI attempts with a resident Qwen3-ASR model.

Training/calibration/audit manifests must have exact, verified waveform segments.
Only calibration selects checkpoints; audit is reported without driving updates.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

TARGET = "qwen3_asr_1_7b_hf"
EXPERTS = ["canary_qwen_2_5b", TARGET, "hojo_asr_v1", "ark_asr_3b", "parakeet_tdt_0_6b_v2"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def log(event, **values):
    print(json.dumps(dict(event=event, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **values)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--accumulation", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--loss-items", type=int, default=60)
    ap.add_argument("--smoke", action="store_true", help="Run a two-item decode/gradient check before the full run.")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import soundfile as sf
    import torch
    from qwen_asr import Qwen3ASRModel
    from dcu_attention import configure_attention
    from rsi_fusion import fuse, expert_vote_weights, calibrate_proxy, normalized_tokens, edit_distance, render_training_text

    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError("A real HIP device is required")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    pools = {s: read_jsonl(args.data / (s + ".jsonl")) for s in ("train", "calibration", "audit")}
    for x, y in (("train", "calibration"), ("train", "audit"), ("calibration", "audit")):
        for key in ("sample_id", "group", "verified_pcm16_sha256"):
            if {r[key] for r in pools[x]} & {r[key] for r in pools[y]}:
                raise ValueError(f"{key} overlap in {x}/{y}")
    if any(not rows for rows in pools.values()):
        raise ValueError("Every pool must be nonempty")
    contract = {
        "version": 1, "rounds": args.rounds, "initial_model": args.model,
        "initialization": "original base; earlier leaked v4 explicitly excluded",
        "model_config_sha256": sha(Path(args.model) / "config.json"),
        "model_checkpoint_sha256": {p.name:sha(p) for p in sorted(Path(args.model).glob("*.safetensors*"))},
        "data_sha256": {s: sha(args.data / (s + ".jsonl")) for s in pools},
        "samples": {s: len(v) for s, v in pools.items()},
        "cluster_counts": {s: {str(k):n for k,n in Counter(r["cluster"] for r in v).items()} for s, v in pools.items()},
        "reference": "frozen supplied rover_transcript weak proxy; no human GT",
        "experts": EXPERTS, "dynamic_expert": TARGET,
        "reliability": "recalibrate on separate calibration pool each round; shrink cluster estimates to global; never use audit",
        "routing": "fixed K12 distances; softmax(-distance/tau), tau=1; absolute support independent",
        "fusion": "word-aligned weighted confusion network; valid empty text is deletion; failed text excluded",
        "selection": {"min_support": 0.02, "min_confidence": 0.60, "max_disagreement": 0.55,
                      "min_healthy_experts": 4, "current_expert_weight_cap": 0.25},
        "training": {"mode": "two audio projection layers, FP32 master parameters; frozen rest BF16",
                     "text_surface": "preserve voted normalized words; recover expert case/punctuation with deterministic nearest-hypothesis formatting",
                     "epochs_per_round": args.epochs, "gradient_accumulation": args.accumulation,
                     "learning_rate": args.lr, "schedule": "lr / sqrt(attempt)", "seed": args.seed,
                     "clip_grad_norm": 1.0, "optimizer": "AdamW default weight_decay=0.01"},
        "decoding": {"greedy": True, "language": "English", "batch_size": args.batch_size,
                     "max_new_tokens": args.max_new_tokens},
        "acceptance": "calibration corpus proxy WER <= accepted WER AND calibration token loss <= accepted loss * 1.02; audit never selects",
        "best": "minimum calibration corpus WER; calibration loss breaks ties",
        "loss_subset": "first fixed loss_items of each shuffled frozen calibration/audit manifest",
        "loss_items": args.loss_items,
    }
    contract_file = args.output / "contract.json"
    if contract_file.exists() and json.loads(contract_file.read_text()) != contract:
        raise ValueError("Existing run contract differs; use a new output directory")
    write_json(contract_file, contract)
    code_hashes = {p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("rsi_fusion.py"), Path(__file__).with_name("rsi_parallel_decode.py"))}
    code_file = args.output / "code_hashes.json"
    if code_file.exists() and json.loads(code_file.read_text()) != code_hashes:
        raise ValueError("Code changed since run initialization; use a new output directory")
    write_json(code_file, code_hashes)
    log("loading", samples=contract["samples"])
    wrapper = Qwen3ASRModel.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa", max_inference_batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
    model, processor = wrapper.model, wrapper.processor
    attention = configure_attention(model, "sdpa")
    trainable = []
    for name, param in model.named_parameters():
        active = name.endswith(tuple("audio_tower." + s for s in ("proj1.weight", "proj1.bias", "proj2.weight", "proj2.bias")))
        param.requires_grad_(active)
        if active:
            param.data = param.data.float()
            trainable.append((name, param))
    if sum(p.numel() for _, p in trainable) != 3148800:
        raise RuntimeError("Unexpected trainable projection parameter count")
    opt = torch.optim.AdamW([p for _, p in trainable], lr=args.lr, foreach=False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    write_json(args.output / "runtime.json", {"torch": torch.__version__, "hip": torch.version.hip,
        "attention": attention, "device": torch.cuda.get_device_name(),
        "trainable": {n: {"shape": list(p.shape), "dtype": str(p.dtype)} for n, p in trainable}})
    audio_cache = {}

    def waveform(row):
        sid = row["sample_id"]
        if sid not in audio_cache:
            path = Path(row["audio"])
            if not path.exists():
                path = args.data / "audio" / path.name
            pcm, sr = sf.read(path, dtype="int16")
            if sr != 16000 or pcm.ndim != 1 or abs(len(pcm)/sr-row["duration_sec"]) > .025:
                raise ValueError("Audio geometry mismatch: " + sid)
            if hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest() != row["verified_pcm16_sha256"]:
                raise ValueError("PCM identity mismatch: " + sid)
            audio_cache[sid] = pcm.astype(np.float32) / 32768.0
        return audio_cache[sid]

    def scores(rows, preds):
        pairs = [(r, p) for r, p in zip(rows, preds)]
        def metric(pairs):
            n = edits = words = 0
            macro = 0.0
            for row, pred in pairs:
                a, b = normalized_tokens(row["rover_proxy"]), normalized_tokens(pred["prediction"])
                if not a:
                    continue
                e = edit_distance(a, b)
                edits += e; words += len(a); macro += e / len(a); n += 1
            return {"samples": n, "edits": edits, "reference_words": words,
                    "corpus_wer": edits / max(words, 1), "macro_wer": macro / max(n, 1)}
        result = metric(pairs)
        result["by_cluster"] = {str(k): metric([(r, p) for r, p in pairs if r["cluster"] == k]) for k in range(12)}
        result["decode_status"] = dict(Counter(p["status"] for p in preds))
        return result

    def decode(rows, path):
        if path.exists():
            cached = read_jsonl(path)
            if [r["sample_id"] for r in rows] != [r["sample_id"] for r in cached]:
                raise ValueError("Cached prediction identities differ")
            return cached
        if os.environ.get("RSI_DECODE_POOL"):
            from rsi_parallel_decode import decode_parallel
            return decode_parallel(rows,path,model,os.environ["RSI_DECODE_POOL"],
                batch_size=args.batch_size,max_new_tokens=args.max_new_tokens)
        model.eval()
        processor.tokenizer.padding_side = "left"
        # Duration sorting bounds padding while output order stays fixed.
        ordered = sorted(enumerate(rows), key=lambda x: x[1]["duration_sec"])
        result = [None] * len(rows)
        started = time.monotonic()
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        for offset in range(0, len(ordered), args.batch_size):
            batch = ordered[offset:offset+args.batch_size]
            inputs = processor(text=[wrapper._build_text_prompt("", "English") for _ in batch],
                audio=[waveform(r) for _, r in batch], return_tensors="pt", padding=True)
            inputs = inputs.to(model.device).to(torch.bfloat16)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                generated = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens)
            new_ids = generated.sequences[:, inputs["input_ids"].shape[1]:]
            texts = processor.batch_decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for (index, row), ids, text in zip(batch, new_ids.tolist(), texts):
                eos_at = next((j for j, token in enumerate(ids) if token in eos), None)
                count = eos_at+1 if eos_at is not None else len(ids)
                status = "empty" if not text.strip() else ("truncated" if eos_at is None and count >= args.max_new_tokens else "ok")
                result[index] = {"sample_id": row["sample_id"], "cluster": row["cluster"], "prediction": text.strip(),
                                 "status": status, "generated_tokens": count}
            del generated, inputs, new_ids
            if offset == 0 or (offset // args.batch_size + 1) % 10 == 0:
                log("decode", file=str(path), done=min(offset+args.batch_size,len(rows)), total=len(rows),
                    seconds=round(time.monotonic()-started, 2))
        write_jsonl(path, result)
        return result

    def training_inputs(row, label):
        processor.tokenizer.padding_side = "right"
        prefix = wrapper._build_text_prompt("", None)
        target = "language English<asr_text>" + label
        wav = waveform(row)
        full = processor(text=[prefix+target+processor.tokenizer.eos_token], audio=[wav], return_tensors="pt", padding=True)
        pre = processor(text=[prefix], audio=[wav], return_tensors="pt", padding=True)
        n = int(pre["attention_mask"][0].sum())
        if not torch.equal(full["input_ids"][0, :n], pre["input_ids"][0, :n]):
            raise ValueError("Prefix token boundary changed")
        labels = full["input_ids"].clone()
        labels[:, :n] = -100
        labels[full["attention_mask"] == 0] = -100
        return {k:v.to("cuda") for k,v in full.items()}, labels.to("cuda")

    def loss(rows):
        model.eval()
        total = tokens = 0
        for row in rows[:args.loss_items]:
            inputs, labels = training_inputs(row, row["rover_proxy"])
            n = int((labels[:, 1:] != -100).sum())
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                output = model.thinker(**inputs, labels=labels, use_cache=False)
            if not torch.isfinite(output.loss):
                raise ValueError("Non-finite evaluation loss")
            total += float(output.loss) * n
            tokens += n
            del output, inputs, labels
        return {"token_loss": total/max(tokens, 1), "tokens": tokens, "samples": min(len(rows), args.loss_items)}

    def state():
        return {"projection": {n: p.detach().cpu().clone() for n,p in trainable},
                "optimizer": opt.state_dict(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(), "python_rng": random.getstate()}

    def load_state(path):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["projection"], strict=False)
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        random.setstate(saved["python_rng"])

    if args.smoke:
        rows = pools["train"][:2]
        pred = decode(rows, args.output / "smoke_predictions.jsonl")
        model.train()
        before = {n:p.detach().clone() for n,p in trainable}
        inputs, labels = training_inputs(rows[0], rows[0]["rover_proxy"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model.thinker(**inputs, labels=labels, use_cache=False)
        output.loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
        delta = {n:float((p-before[n]).abs().max()) for n,p in trainable}
        if not all(v>0 for v in delta.values()):
            raise RuntimeError("FP32 projection failed to update")
        log("smoke_complete", predictions=pred, loss=float(output.loss), parameter_max_delta=delta)
        write_json(args.output / "smoke.json", {"delta":delta,"loss":float(output.loss),"attention":attention})
        return

    base_dir = args.output / "round_00_base"
    base_dir.mkdir(exist_ok=True)
    accepted_state = base_dir / "state.pt"
    if not accepted_state.exists():
        torch.save(state(), accepted_state)
    load_state(accepted_state)
    if os.environ.get("RSI_DECODE_POOL") and not (args.output / "parallel_parity.json").exists():
        # Keep complete original batches so this compares identical inputs on
        # every helper HCU with already-frozen serial base predictions.
        original = read_jsonl(base_dir / "audit_predictions.jsonl")
        expected = {r["sample_id"]:r for r in original}
        check_rows = sorted(pools["audit"],key=lambda r:r["duration_sec"])[:args.batch_size*3]
        check = decode(check_rows,args.output / "parallel_parity_predictions.jsonl")
        for row in check:
            if row != expected[row["sample_id"]]:
                raise RuntimeError("Parallel helpers differ from original serial base predictions")
        write_json(args.output / "parallel_parity.json",{"status":"passed","samples":len(check),"workers":3,
            "comparison":"exact text, status, token counts and identity; same original duration-sorted batches"})
    cal_pred = decode(pools["calibration"], base_dir / "calibration_predictions.jsonl")
    audit_pred = decode(pools["audit"], base_dir / "audit_predictions.jsonl")
    if (base_dir / "metrics.json").exists():
        accepted_metrics = json.loads((base_dir / "metrics.json").read_text())
    else:
        accepted_metrics = {"calibration": scores(pools["calibration"],cal_pred), "audit": scores(pools["audit"],audit_pred),
            "calibration_loss": loss(pools["calibration"]), "audit_loss": loss(pools["audit"])}
        write_json(base_dir / "metrics.json", accepted_metrics)
    log("base_metrics", **accepted_metrics)
    summaries = []
    previous_labels = {}
    best = {"round":0, "metrics":accepted_metrics, "state":str(accepted_state)}
    for attempt in range(1, args.rounds+1):
        rd = args.output / f"round_{attempt:02d}"
        rd.mkdir(exist_ok=True)
        if (rd / "summary.json").exists():
            summary = json.loads((rd / "summary.json").read_text())
            summaries.append(summary)
            if summary["accepted"]:
                accepted_state = rd / "state.pt"
                accepted_metrics = summary["metrics"]
                cal_pred = read_jsonl(rd / "calibration_predictions.jsonl")
            previous_labels = {r["sample_id"]: r["label"] for r in read_jsonl(rd / "labels.jsonl")}
            best = summary["best"]
            load_state(accepted_state)
            continue
        load_state(accepted_state)
        log("round_start", attempt=attempt, accepted_state=str(accepted_state))
        train_pred = decode(pools["train"], rd / "current_train_predictions.jsonl")
        cal_rows = copy.deepcopy(pools["calibration"])
        for row, pred in zip(cal_rows, cal_pred):
            row["experts"][TARGET] = pred["prediction"]
            row["expert_status"][TARGET] = "ok" if pred["status"] in ("ok", "empty") else pred["status"]
        reliability = calibrate_proxy(cal_rows, EXPERTS, k=12)
        write_json(rd / "reliability.json", reliability)
        labels = []
        selected = []
        for row, pred in zip(pools["train"], train_pred):
            texts = {e: row["experts"][e] if row["expert_status"][e] == "ok" else None for e in EXPERTS}
            texts[TARGET] = pred["prediction"] if pred["status"] in ("ok", "empty") else None
            weights = expert_vote_weights(row["distances"], reliability, tau=1.0, experts=EXPERTS)
            weight_total = sum(weights.values())
            weights = {e:w/weight_total for e,w in weights.items()}
            # Bound current-model feedback, preserving the four teacher proportions.
            if weights[TARGET] > .25:
                scale = .75 / max(sum(w for e,w in weights.items() if e != TARGET), 1e-12)
                weights = {e:(.25 if e == TARGET else w*scale) for e,w in weights.items()}
            result = fuse(texts, weights)
            training_text = render_training_text(result["label"],texts,weights)
            healthy = sum(t is not None for t in texts.values())
            if row["support"] < .02:
                selection, reason = "UNKNOWN", "low_absolute_support"
            elif not result["label"] or healthy < 4:
                selection, reason = "DROP", "empty_label_or_too_few_experts"
            elif result["confidence"] < .60 or result["disagreement"] > .55:
                selection, reason = "QUARANTINE", "insufficient_consensus"
            else:
                selection, reason = "KEEP", "passed_frozen_rules"
            item = {"sample_id":row["sample_id"], "cluster":row["cluster"], "support":row["support"],
                    "selection":selection,"reason":reason,"weights":weights,"current_prediction":pred,
                    "training_text":training_text, **result}
            labels.append(item)
            if selection == "KEEP":
                selected.append((row, training_text))
        write_jsonl(rd / "labels.jsonl", labels)
        if len(selected) < 24:
            raise RuntimeError("Insufficient accepted training samples; inspect selection")
        changes = sum(previous_labels.get(r["sample_id"]) != r["label"] for r in labels) if previous_labels else None
        selection_stats = {"states":dict(Counter(r["selection"] for r in labels)),"keep_per_cluster":dict(Counter(r["cluster"] for r in labels if r["selection"]=="KEEP")),
            "label_change_count":changes,"label_change_rate":changes/len(labels) if changes is not None else None,
            "target_predictions_changed_from_stored":sum(normalized_tokens(p["prediction"])!=normalized_tokens(r["experts"][TARGET]) for r,p in zip(pools["train"],train_pred))}
        write_json(rd / "selection.json", selection_stats)
        previous_labels = {r["sample_id"]:r["label"] for r in labels}
        log("selection", attempt=attempt, **selection_stats)
        if not (rd / "trained.json").exists():
            before = {n:p.detach().cpu().clone() for n,p in trainable}
            for group in opt.param_groups:
                group["lr"] = args.lr / math.sqrt(attempt)
            model.train()
            opt.zero_grad(set_to_none=True)
            history = []
            order = selected * args.epochs
            random.Random(args.seed+attempt).shuffle(order)
            started = time.monotonic()
            for i, (row, label) in enumerate(order):
                inputs, targets = training_inputs(row, label)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = model.thinker(**inputs, labels=targets, use_cache=False)
                if not torch.isfinite(output.loss):
                    raise ValueError("Non-finite training loss")
                divisor = min(args.accumulation, len(order)-(i//args.accumulation)*args.accumulation)
                (output.loss/divisor).backward()
                value = float(output.loss.detach())
                update = (i+1)%args.accumulation == 0 or i+1 == len(order)
                if update:
                    norm = torch.nn.utils.clip_grad_norm_([p for _,p in trainable],1.0,error_if_nonfinite=True)
                    opt.step(); opt.zero_grad(set_to_none=True)
                    history.append({"microstep":i+1,"loss":value,"grad_norm":float(norm),"seconds":time.monotonic()-started})
                    if len(history)%10 == 0 or i == 0:
                        log("training",attempt=attempt,microstep=i+1,total=len(order),loss=value,seconds=round(time.monotonic()-started,2))
                del output, inputs, targets
            delta = {n:{"max":float((p.detach().cpu()-before[n]).abs().max()),
                        "l2":float((p.detach().cpu()-before[n]).norm()),
                        "changed_elements":int((p.detach().cpu()!=before[n]).sum())} for n,p in trainable}
            if not all(d["changed_elements"] for d in delta.values()):
                raise RuntimeError("Projection parameters did not all update")
            torch.save(state(),rd / "state.pt")
            torch.save({n:p.detach().cpu() for n,p in trainable},rd / "adapter.pt")
            write_json(rd / "trained.json", {"microsteps":len(order),"optimizer_steps":len(history),"history":history,
                "parameter_delta":delta,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes":torch.cuda.max_memory_reserved(),"seconds":time.monotonic()-started})
        else:
            load_state(rd / "state.pt")
        candidate_cal = decode(pools["calibration"],rd / "calibration_predictions.jsonl")
        candidate_audit = decode(pools["audit"],rd / "audit_predictions.jsonl")
        metrics = {"calibration":scores(pools["calibration"],candidate_cal),"audit":scores(pools["audit"],candidate_audit),
            "calibration_loss":loss(pools["calibration"]),"audit_loss":loss(pools["audit"])}
        accept = (metrics["calibration"]["corpus_wer"] <= accepted_metrics["calibration"]["corpus_wer"]+1e-12 and
                  metrics["calibration_loss"]["token_loss"] <= accepted_metrics["calibration_loss"]["token_loss"]*1.02)
        if accept:
            accepted_state = rd / "state.pt"
            accepted_metrics = metrics
            cal_pred = candidate_cal
            candidate_key = (metrics["calibration"]["corpus_wer"],metrics["calibration_loss"]["token_loss"])
            best_key = (best["metrics"]["calibration"]["corpus_wer"],best["metrics"]["calibration_loss"]["token_loss"])
            if candidate_key < best_key:
                best = {"round":attempt,"metrics":metrics,"state":str(accepted_state)}
        summary = {"attempt":attempt,"accepted":accept,"metrics":metrics,"selection":selection_stats,"best":best,
                   "accepted_state":str(accepted_state),"candidate_adapter_sha256":sha(rd / "adapter.pt")}
        write_json(rd / "summary.json",summary)
        summaries.append(summary)
        write_json(args.output / "progress.json",{"completed_attempts":attempt,"target_attempts":args.rounds,"best":best,"latest":summary})
        log("round_complete",**summary)
    load_state(best["state"])
    out = args.output / "best_merged_model"
    out.mkdir(exist_ok=True)
    # The adapter preserves exact FP32 projection tensors. A standard BF16
    # merged-checkpoint load rounds these tensors, so verify that separately.
    for module in (model,model.thinker):
        if not module.generation_config.do_sample:
            module.generation_config.temperature = 1.0
    model.save_pretrained(out,safe_serialization=True)
    processor.save_pretrained(out)
    model.generation_config.save_pretrained(out)
    torch.save({n:p.detach().cpu() for n,p in trainable},args.output / "best_adapter.pt")
    final = {"status":"complete","completed_attempts":len(summaries),"accepted_attempts":[s["attempt"] for s in summaries if s["accepted"]],
             "best":best,"base":json.loads((base_dir / "metrics.json").read_text()),"rounds":summaries,
             "best_merged_model":str(out),"best_adapter_sha256":sha(args.output / "best_adapter.pt"),
             "limitation":"Small proxy experiment; references are generated ROVER text, not independent human GT."}
    write_json(args.output / "results.json",final)
    if os.environ.get("RSI_DECODE_POOL"):
        (Path(os.environ["RSI_DECODE_POOL"]) / "STOP").touch()
    log("complete",best_round=best["round"],accepted_attempts=final["accepted_attempts"],output=str(out))


if __name__ == "__main__":
    main()
