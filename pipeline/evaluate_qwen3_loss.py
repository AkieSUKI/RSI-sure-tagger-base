#!/usr/bin/env python3
"""Teacher-forced loss check for base Qwen3-ASR and a projection adapter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-items", type=int, default=100)
    args = ap.parse_args()
    import librosa
    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("evaluation requires an actual HIP device")
    wrapper = Qwen3ASRModel.from_pretrained(args.model, dtype=torch.bfloat16,
                                            device_map="cuda:0", attn_implementation="sdpa")
    model, processor = wrapper.model, wrapper.processor
    if args.adapter:
        state = torch.load(args.adapter, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        expected = {"thinker.audio_tower.proj1.weight", "thinker.audio_tower.proj1.bias",
                    "thinker.audio_tower.proj2.weight", "thinker.audio_tower.proj2.bias"}
        if unexpected or set(state) != expected:
            raise RuntimeError(f"unexpected adapter load: keys={sorted(state)} unexpected={unexpected[:4]}")
    model.eval()
    rows = []
    losses = []
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            audio_path = row["audio"]
            if not Path(audio_path).exists() and audio_path.startswith("/aistor/"):
                audio_path = audio_path[len("/aistor"):]
            wav, _ = librosa.load(audio_path, sr=16000, mono=True)
            prefix = wrapper._build_text_prompt(row.get("prompt", ""), None)
            target = row["text"] if "<asr_text>" in row["text"] else "language English<asr_text>" + row["text"]
            full = processor(text=[prefix + target + processor.tokenizer.eos_token], audio=[wav], return_tensors="pt", padding=True)
            pre = processor(text=[prefix], audio=[wav], return_tensors="pt", padding=True)
            n = int(pre["attention_mask"][0].sum())
            labels = full["input_ids"].clone()
            labels[:, :n] = -100
            labels[full["attention_mask"] == 0] = -100
            inputs = {k: v.to("cuda") for k, v in full.items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                result = model.thinker(**inputs, labels=labels.to("cuda"), use_cache=False)
            loss = float(result.loss)
            losses.append(loss)
            rows.append({"audio": row["audio"], "loss": loss})
            print(json.dumps(rows[-1]), flush=True)
            if len(rows) >= args.max_items:
                break
    summary = {"model": args.model, "adapter": args.adapter, "items": len(rows),
               "mean_loss": sum(losses) / max(len(losses), 1), "rows": rows}
    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
