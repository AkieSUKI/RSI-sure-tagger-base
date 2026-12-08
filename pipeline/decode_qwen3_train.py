#!/usr/bin/env python3
"""Decode the Train pool with one Qwen3 checkpoint for the next ROVER round.

The four fixed teacher hypotheses remain in each input row.  This command
replaces only the dynamic Qwen3 hypothesis and writes rows that can be passed
to ``make_rsi_large_labels.py``.  It writes no references or Audit data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path


TARGET = "qwen3_asr_1_7b_hf"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve_audio(value: str) -> Path:
    path = Path(value)
    if path.exists():
        return path
    if value.startswith("/aistor/") and Path(value[6:]).exists():
        return Path(value[6:])
    marker = "/RSI-sure-tagger-base/"
    if marker in value:
        candidate = Path(__file__).resolve().parents[1] / value.split(marker, 1)[1]
        if candidate.exists():
            return candidate
    raise FileNotFoundError(value)


def prediction_text(item: object) -> str:
    value = getattr(item, "text", None)
    if value is None and isinstance(item, dict):
        value = item.get("text")
    return str(value or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.max_new_tokens <= 0:
        raise ValueError("batch size and max_new_tokens must be positive")

    import librosa
    import numpy as np
    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Train decoding requires a real HIP device")

    rows = [json.loads(line) for line in args.manifest.open(encoding="utf-8")
            if line.strip()]
    if not rows:
        raise ValueError("empty Train manifest")

    wrapper = Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        max_inference_batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    model, processor = wrapper.model, wrapper.processor
    if args.adapter:
        state = torch.load(args.adapter, map_location="cpu", weights_only=True)
        _, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected adapter keys: {unexpected}")
    model.eval()
    processor.tokenizer.padding_side = "left"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    started = time.monotonic()
    with temp.open("w", encoding="utf-8") as stream:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            audios = []
            for row in batch:
                wav, sample_rate = librosa.load(
                    resolve_audio(str(row["audio"])), sr=16000, mono=True,
                )
                if sample_rate != 16000:
                    raise ValueError("unexpected sample rate")
                audios.append(np.asarray(wav, dtype=np.float32))
            inputs = processor(
                text=[wrapper._build_text_prompt("", "English") for _ in batch],
                audio=audios,
                return_tensors="pt",
                padding=True,
            )
            inputs = inputs.to(model.device).to(torch.bfloat16)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                )
            new_ids = generated.sequences[:, inputs["input_ids"].shape[1]:]
            texts = processor.batch_decode(
                new_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for source, text in zip(batch, texts):
                item = dict(source)
                item["experts"] = dict(source.get("experts") or {})
                item["expert_status"] = dict(source.get("expert_status") or {})
                item["experts"][TARGET] = str(text).strip()
                item["expert_status"][TARGET] = "ok" if item["experts"][TARGET] else "empty"
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            done = min(start + len(batch), len(rows))
            print(json.dumps({
                "event": "train_decode_progress",
                "done": done,
                "total": len(rows),
                "seconds": round(time.monotonic() - started, 2),
            }), flush=True)
            del generated, inputs, new_ids
    temp.replace(args.output)
    meta = {
        "manifest": str(args.manifest),
        "manifest_sha256": digest(args.manifest),
        "output": str(args.output),
        "model": str(args.model),
        "adapter": str(args.adapter) if args.adapter else None,
        "rows": len(rows),
        "decode": "greedy",
        "max_new_tokens": args.max_new_tokens,
    }
    args.output.with_suffix(args.output.suffix + ".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"event": "train_decode_complete", **meta}, ensure_ascii=False))


if __name__ == "__main__":
    main()
