#!/usr/bin/env python3
"""Reload an exported RSI checkpoint and compare BF16 versus FP32 projection.

Run inside the same Qwen3-ASR DCU image and attention environment as run_rsi5.py.
An optional adapter restores the exact FP32 projection tensors after measuring
the ordinary BF16 checkpoint load. Expected predictions are diagnostics only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read_rows(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Exported best_merged_model directory.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON report path; predictions are saved alongside it.")
    parser.add_argument("--adapter", type=Path, help="Optional best_adapter.pt; evaluate exact FP32 overlay too.")
    parser.add_argument("--expected-predictions", type=Path, help="Saved predictions of the calibration-selected best round.")
    parser.add_argument("--max-items", type=int, default=0, help="Zero evaluates the entire frozen manifest.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    import numpy as np
    import soundfile as sf
    import torch
    from dcu_attention import configure_attention
    from qwen_asr import Qwen3ASRModel
    from rsi_fusion import normalized_tokens, score_rows

    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError("A real HIP device is required")
    if args.batch_size <= 0 or args.max_new_tokens <= 0 or args.max_items < 0:
        raise ValueError("Invalid batch or item/token limits")
    torch.set_num_threads(args.threads)
    rows = read_rows(args.manifest)
    if args.max_items:
        rows = rows[:args.max_items]
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Manifest must contain unique, nonempty samples")
    expected = None
    if args.expected_predictions:
        expected = {r["sample_id"]: r for r in read_rows(args.expected_predictions)}
        if any(r["sample_id"] not in expected for r in rows):
            raise ValueError("Expected prediction IDs do not cover the manifest")

    wrapper = Qwen3ASRModel.from_pretrained(args.model, dtype=torch.bfloat16,
        device_map="cuda:0", attn_implementation="sdpa",
        max_inference_batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
    model, processor = wrapper.model, wrapper.processor
    attention = configure_attention(model, "sdpa")
    model.eval()
    processor.tokenizer.padding_side = "left"
    cache = {}

    def waveform(row):
        sid = row["sample_id"]
        if sid not in cache:
            path = Path(row["audio"])
            if not path.exists():
                path = args.manifest.parent / "audio" / path.name
            pcm, sr = sf.read(path, dtype="int16")
            if sr != 16000 or pcm.ndim != 1 or abs(len(pcm)/sr-row["duration_sec"]) > .025:
                raise ValueError("Audio geometry mismatch: " + sid)
            if hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest() != row["verified_pcm16_sha256"]:
                raise ValueError("PCM identity mismatch: " + sid)
            cache[sid] = pcm.astype(np.float32) / 32768.0
        return cache[sid]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"model": args.model, "manifest_sha256": digest(args.manifest),
              "items": len(rows), "attention": attention, "torch": torch.__version__,
              "hip": torch.version.hip, "batch_size": args.batch_size,
              "max_new_tokens": args.max_new_tokens,
              "reference": "Frozen ROVER weak proxy; no human GT", "variants": {}}

    def evaluate(variant):
        ordered = sorted(enumerate(rows), key=lambda pair: pair[1]["duration_sec"])
        result = [None] * len(rows)
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        for offset in range(0, len(ordered), args.batch_size):
            batch = ordered[offset:offset+args.batch_size]
            inputs = processor(text=[wrapper._build_text_prompt("", "English") for _ in batch],
                audio=[waveform(row) for _, row in batch], return_tensors="pt", padding=True)
            inputs = inputs.to(model.device).to(torch.bfloat16)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                generated = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens)
            ids = generated.sequences[:, inputs["input_ids"].shape[1]:]
            texts = processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for (index, row), tokens, text in zip(batch, ids.tolist(), texts):
                stop = next((j for j, token in enumerate(tokens) if token in eos), None)
                count = stop+1 if stop is not None else len(tokens)
                status = "empty" if not text.strip() else ("truncated" if stop is None and count >= args.max_new_tokens else "ok")
                result[index] = {"sample_id": row["sample_id"], "cluster": row["cluster"],
                    "reference": row["rover_proxy"], "prediction": text.strip(),
                    "status": status, "generated_tokens": count}
            print(json.dumps({"variant": variant, "done": min(offset+args.batch_size, len(rows)),
                              "total": len(rows)}), flush=True)
            del generated, inputs, ids
        pred_path = args.output.with_name(args.output.stem + "_" + variant + "_predictions.jsonl")
        pred_path.write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in result))
        # Match run_rsi5.py: empty reference rows do not enter WER denominators.
        scored = [row for row in result if normalized_tokens(row["reference"])]
        metrics = score_rows(scored)
        metrics["empty_reference_rows"] = len(result) - len(scored)
        metrics["predictions"] = str(pred_path)
        if expected is not None:
            differences = [{"sample_id": row["sample_id"], "expected": expected[row["sample_id"]]["prediction"],
                            "reloaded": row["prediction"]}
                           for row in result if normalized_tokens(row["prediction"]) !=
                           normalized_tokens(expected[row["sample_id"]]["prediction"])]
            metrics["expected_prediction_comparison"] = {
                "compared": len(result), "normalized_matches": len(result)-len(differences),
                "differences": differences}
        report["variants"][variant] = metrics
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")

    evaluate("standard_bf16")
    if args.adapter:
        state = torch.load(args.adapter, map_location="cpu", weights_only=True)
        expected_keys = {"thinker.audio_tower."+suffix for suffix in
            ("proj1.weight", "proj1.bias", "proj2.weight", "proj2.bias")}
        if set(state) != expected_keys or any(t.dtype != torch.float32 for t in state.values()):
            raise ValueError("Expected the four exact FP32 projection tensors")
        for name, param in model.named_parameters():
            if name in expected_keys:
                param.data = param.data.float()
        _, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError("Unexpected adapter keys: " + repr(unexpected))
        report["adapter_sha256"] = digest(args.adapter)
        evaluate("exact_fp32_projection")
    report["status"] = "complete"
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps({"status": "complete", "report": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
