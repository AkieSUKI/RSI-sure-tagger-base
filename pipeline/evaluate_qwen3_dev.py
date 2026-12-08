#!/usr/bin/env python3
"""Batch-greedy Qwen3-ASR evaluation on the human-GT Dev manifest."""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def toks(value):
    return WORD_RE.findall(str(value or "").lower())


def distance(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, word in enumerate(ref, 1):
        cur = [i]
        for j, other in enumerate(hyp, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (word != other)))
        prev = cur
    return prev[-1]


def local_path(path):
    p = Path(path)
    if p.exists():
        return str(p)
    if path.startswith("/aistor/") and Path(path[6:]).exists():
        return path[6:]
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    import librosa
    import numpy as np
    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Dev evaluation requires a real HIP device")
    rows = [json.loads(line) for line in args.manifest.open() if line.strip()]
    if args.max_items:
        rows = rows[:args.max_items]
    wrapper = Qwen3ASRModel.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa", max_inference_batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens)
    model, processor = wrapper.model, wrapper.processor
    if args.adapter:
        state = torch.load(args.adapter, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected adapter keys: {unexpected}")
    model.eval()
    processor.tokenizer.padding_side = "left"
    outputs = []
    started = time.monotonic()
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        audios = []
        for row in batch:
            wav, sr = librosa.load(local_path(row["audio"]), sr=16000, mono=True)
            if sr != 16000:
                raise ValueError("unexpected sample rate")
            audios.append(np.asarray(wav, dtype=np.float32))
        inputs = processor(
            text=[wrapper._build_text_prompt("", "English") for _ in batch],
            audio=audios, return_tensors="pt", padding=True)
        inputs = inputs.to(model.device).to(torch.bfloat16)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            generated = model.generate(**inputs, do_sample=False,
                                       max_new_tokens=args.max_new_tokens)
        new_ids = generated.sequences[:, inputs["input_ids"].shape[1]:]
        texts = processor.batch_decode(new_ids, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
        for row, text in zip(batch, texts):
            ref = toks(row["text"])
            hyp = toks(text)
            edits = distance(ref, hyp)
            outputs.append({"sample_id": row["sample_id"], "audio": row["audio"],
                            "reference": row["text"], "prediction": text.strip(),
                            "edits": edits, "reference_words": len(ref),
                            "wer": edits / max(len(ref), 1)})
        print(json.dumps({"done": len(outputs), "total": len(rows),
                          "seconds": round(time.monotonic() - started, 2)}), flush=True)
        del generated, inputs, new_ids
    edits = sum(row["edits"] for row in outputs)
    words = sum(row["reference_words"] for row in outputs)
    report = {"model": args.model, "adapter": args.adapter, "items": len(outputs),
              "corpus_wer": edits / max(words, 1),
              "macro_wer": sum(row["wer"] for row in outputs) / max(len(outputs), 1),
              "edits": edits, "reference_words": words, "rows": outputs,
              "reference": "independent human GT Dev"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in ("items", "corpus_wer", "macro_wer", "edits", "reference_words")}))


if __name__ == "__main__":
    main()
