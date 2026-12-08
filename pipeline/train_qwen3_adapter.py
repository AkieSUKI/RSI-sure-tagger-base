#!/usr/bin/env python3
"""Memory-bounded Qwen3-ASR adapter training on a single HCU.

The native DCU trainer updates all 2B parameters and needs more free VRAM than
is available on shared debug cards.  This first executable training round
freezes the decoder and audio encoder and updates the two audio projection
layers only.  The saved adapter is applied to the same base checkpoint by
``apply_qwen3_adapter.py``.  It is a real gradient update, but its score must
still be measured on an independent GT set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--init-adapter", type=Path,
                    help="optional projection adapter from the previous RSI round")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    existing = []
    if args.output.exists():
        existing = [path for path in args.output.iterdir() if path.name != "train.log"]
    if existing:
        raise FileExistsError(f"output must be empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    import librosa
    import numpy as np
    import torch
    from qwen_asr import Qwen3ASRModel
    from dcu_attention import configure_attention

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("adapter training requires an actual HIP device")
    rows = []
    with args.train_file.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if args.limit and len(rows) >= args.limit:
                    break
    if not rows:
        raise ValueError("empty train file")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.Random(args.seed).shuffle(rows)
    wrapper = Qwen3ASRModel.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
    )
    model, processor = wrapper.model, wrapper.processor
    actual_attention = configure_attention(model, "sdpa")
    processor.tokenizer.padding_side = "right"

    # Freeze everything, then train only the audio-to-text projection.  These
    # layers are the natural interface between acoustic and language features.
    trainable = []
    for name, param in model.named_parameters():
        param.requires_grad_(name.endswith("audio_tower.proj1.weight") or
                             name.endswith("audio_tower.proj1.bias") or
                             name.endswith("audio_tower.proj2.weight") or
                             name.endswith("audio_tower.proj2.bias"))
        if param.requires_grad:
            trainable.append((name, param))
    if not trainable:
        raise RuntimeError("projection parameters were not found")
    if args.init_adapter:
        state = torch.load(args.init_adapter, map_location="cpu", weights_only=True)
        expected = {name for name, parameter in trainable}
        if set(state) != expected:
            raise RuntimeError(f"adapter keys differ: expected {sorted(expected)}, got {sorted(state)}")
        model.load_state_dict(state, strict=False)
    model.train()
    # Checkpointing keeps frozen decoder activations from exhausting shared VRAM.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW([p for _, p in trainable], lr=args.lr, foreach=False)
    history = []
    for step in range(args.steps):
        row = rows[step % len(rows)]
        audio_path = row["audio"]
        if not Path(audio_path).exists() and audio_path.startswith("/aistor/"):
            audio_path = audio_path[len("/aistor"):]
        marker = "/RSI-sure-tagger-base/"
        if not Path(audio_path).exists() and marker in str(row["audio"]):
            audio_path = str(Path(__file__).resolve().parents[1] / str(row["audio"]).split(marker, 1)[1])
        wav, _ = librosa.load(audio_path, sr=16000, mono=True)
        prefix = wrapper._build_text_prompt(row.get("prompt", ""), None)
        target = row["text"] if "<asr_text>" in row["text"] else "language English<asr_text>" + row["text"]
        eos = processor.tokenizer.eos_token
        full = processor(text=[prefix + target + eos], audio=[wav], return_tensors="pt", padding=True)
        pre = processor(text=[prefix], audio=[wav], return_tensors="pt", padding=True)
        n = int(pre["attention_mask"][0].sum())
        if not torch.equal(full["input_ids"][0, :n], pre["input_ids"][0, :n]):
            raise ValueError("prefix token boundary changed")
        labels = full["input_ids"].clone()
        labels[:, :n] = -100
        labels[full["attention_mask"] == 0] = -100
        inputs = {k: v.to("cuda") for k, v in full.items()}
        opt.zero_grad(set_to_none=True)
        started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = model.thinker(**inputs, labels=labels.to("cuda"), use_cache=False)
        if not torch.isfinite(result.loss):
            raise ValueError("non-finite loss")
        result.loss.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        record = {"step": step + 1, "loss": float(result.loss.detach()),
                  "seconds": time.perf_counter() - started,
                  "weights": [name for name, _ in trainable]}
        history.append(record)
        print(json.dumps(record), flush=True)
        del result, inputs, full, pre

    state = {name: param.detach().cpu() for name, param in trainable}
    torch.save(state, args.output / "adapter.pt")
    torch.save({"optimizer": opt.state_dict(), "step": args.steps}, args.output / "optimizer.pt")
    summary = {
        "status": "complete", "mode": "projection_adapter", "steps": args.steps,
        "learning_rate": args.lr, "parameters_trained": sum(p.numel() for _, p in trainable),
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "seed": args.seed,
        "train_file_sha256": sha(args.train_file), "base_model": str(args.model),
        "history": history, "torch": torch.__version__, "hip": torch.version.hip,
        "actual_attention": actual_attention,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "note": "Weak-label first round; validate against independent human GT before deployment.",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
