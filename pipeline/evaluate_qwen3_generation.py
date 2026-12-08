#!/usr/bin/env python3
"""Greedy decode and weak-label WER comparison for a Qwen3 checkpoint."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def toks(value: str):
    return WORD_RE.findall(str(value or "").lower())


def wer(ref, hyp):
    a, b = toks(ref), toks(hyp)
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nd = [i]
        for j, y in enumerate(b, 1):
            nd.append(min(nd[-1] + 1, d[j] + 1, d[j - 1] + (x != y)))
        d = nd
    return d[-1] / float(max(len(a), 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-items", type=int, default=30)
    args = ap.parse_args()
    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("generation requires an actual HIP device")
    wrapper = Qwen3ASRModel.from_pretrained(args.model, dtype=torch.bfloat16,
                                            device_map="cuda:0", attn_implementation="sdpa")
    if args.adapter:
        state = torch.load(args.adapter, map_location="cpu", weights_only=True)
        _, unexpected = wrapper.model.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected adapter keys: {unexpected}")
    wrapper.model.eval()
    rows = []
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            audio = row["audio"]
            if not Path(audio).exists() and audio.startswith("/aistor/"):
                audio = audio[len("/aistor"):]
            result = wrapper.transcribe(audio=audio, language="English")
            first = result[0]
            prediction = getattr(first, "text", None) or (first.get("text") if isinstance(first, dict) else "")
            reference = row["text"].split("<asr_text>", 1)[-1]
            item = {"audio": row["audio"], "reference": reference,
                    "prediction": prediction, "wer": wer(reference, prediction)}
            rows.append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)
            if len(rows) >= args.max_items:
                break
    summary = {"model": args.model, "adapter": args.adapter, "items": len(rows),
               "mean_wer_to_weak_label": sum(r["wer"] for r in rows) / max(len(rows), 1),
               "reference": "weighted ROVER pseudo-label (not human GT)", "rows": rows}
    Path(args.output).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
