#!/usr/bin/env python3
"""Merge a projection adapter into a Qwen3-ASR base checkpoint."""
from __future__ import annotations
import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    import torch
    from qwen_asr import Qwen3ASRModel
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("merging requires an actual HIP device")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    wrapper = Qwen3ASRModel.from_pretrained(args.model, dtype=torch.bfloat16,
                                            device_map="cuda:0", attn_implementation="sdpa")
    state = torch.load(args.adapter, map_location="cpu", weights_only=True)
    _, unexpected = wrapper.model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected adapter keys: {unexpected}")
    for module in (wrapper.model, wrapper.model.thinker):
        if not module.generation_config.do_sample:
            module.generation_config.temperature = 1.0
    wrapper.model.save_pretrained(out, safe_serialization=True)
    wrapper.processor.save_pretrained(out)
    wrapper.model.generation_config.save_pretrained(out)
    print(f"saved merged checkpoint to {out}")


if __name__ == "__main__":
    main()
