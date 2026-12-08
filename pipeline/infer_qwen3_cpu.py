#!/usr/bin/env python3
"""Small CPU smoke evaluator for the local Qwen3-ASR-1.7B checkpoint."""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--max-items", type=int, default=3)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    import torch
    from qwen_asr import Qwen3ASRModel
    model = Qwen3ASRModel.from_pretrained(args.model, dtype=torch.float32, device_map="cpu")
    rows = []
    for line in open(args.manifest, encoding="utf-8"):
        item = json.loads(line)
        audio = item.get("audio")
        if not audio or not os.path.exists(audio):
            continue
        t = time.time()
        result = model.transcribe(audio=audio, language="English")
        first = result[0]
        text = getattr(first, "text", None) or (first.get("text") if isinstance(first, dict) else "")
        rows.append({"audio": audio, "prediction": text, "reference": item.get("label") or item.get("text", ""), "seconds": time.time() - t})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
        if len(rows) >= args.max_items:
            break
    Path(args.output).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
