#!/usr/bin/env python3
"""Evaluate one checkpoint on a locally stored Audit set without exporting rows.

The manifest and reference text belong to the isolated evaluator.  The output
contains only aggregate WER and integrity metadata, so the training pipeline
can use the score for accept/rollback without receiving Audit transcripts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def tokens(value: object) -> list[str]:
    return WORD_RE.findall(str(value or "").lower())


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        current = [i]
        for j, other in enumerate(hypothesis, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (word != other),
            ))
        previous = current
    return previous[-1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_audio(value: str, manifest: Path) -> Path:
    path = Path(value)
    if path.exists():
        return path
    candidate = manifest.parent / path
    if candidate.exists():
        return candidate
    # Existing manifests use /aistor paths while containers mount /aistor at
    # the host root.  Keep this compatibility path explicit and deterministic.
    if value.startswith("/aistor/") and Path(value[6:]).exists():
        return Path(value[6:])
    marker = "/RSI-sure-tagger-base/"
    if marker in value:
        candidate = Path(__file__).resolve().parents[1] / value.split(marker, 1)[1]
        if candidate.exists():
            return candidate
    raise FileNotFoundError(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Audit evaluator manifest containing audio and text")
    parser.add_argument("--output", type=Path, required=True,
                        help="Aggregate-only JSON report")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    import librosa
    import numpy as np
    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("isolated Audit evaluation requires a real HIP device")
    rows = [json.loads(line) for line in args.manifest.open(encoding="utf-8")
            if line.strip()]
    if args.max_items:
        rows = rows[:args.max_items]
    if not rows:
        raise ValueError("empty Audit manifest")

    wrapper = Qwen3ASRModel.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa", max_inference_batch_size=args.batch_size,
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

    edits = 0
    reference_words = 0
    item_wers: list[float] = []
    started = time.monotonic()
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        audios = []
        for row in batch:
            wav, sample_rate = librosa.load(
                resolve_audio(str(row["audio"]), args.manifest),
                sr=16000, mono=True,
            )
            if sample_rate != 16000:
                raise ValueError("unexpected sample rate")
            audios.append(np.asarray(wav, dtype=np.float32))
        inputs = processor(
            text=[wrapper._build_text_prompt("", "English") for _ in batch],
            audio=audios, return_tensors="pt", padding=True,
        )
        inputs = inputs.to(model.device).to(torch.bfloat16)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            generated = model.generate(
                **inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
            )
        new_ids = generated.sequences[:, inputs["input_ids"].shape[1]:]
        texts = processor.batch_decode(
            new_ids, skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        for row, text in zip(batch, texts):
            reference = tokens(row.get("text", row.get("reference", "")))
            if not reference:
                raise ValueError(f"missing reference text for {row.get('sample_id')}")
            distance = edit_distance(reference, tokens(text))
            edits += distance
            reference_words += len(reference)
            item_wers.append(distance / len(reference))
        print(json.dumps({
            "event": "audit_eval_progress",
            "done": min(start + len(batch), len(rows)),
            "total": len(rows),
            "seconds": round(time.monotonic() - started, 2),
        }), flush=True)
        del generated, inputs, new_ids

    report = {
        "evaluator": "isolated_audit",
        "model": str(args.model),
        "adapter": str(args.adapter) if args.adapter else None,
        "manifest_sha256": sha256(args.manifest),
        "items": len(rows),
        "edits": edits,
        "reference_words": reference_words,
        "corpus_wer": edits / max(reference_words, 1),
        "macro_wer": sum(item_wers) / max(len(item_wers), 1),
        "contains_predictions": False,
        "contains_references": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: report[key] for key in (
        "items", "corpus_wer", "macro_wer", "edits", "reference_words",
    )}))


if __name__ == "__main__":
    main()
