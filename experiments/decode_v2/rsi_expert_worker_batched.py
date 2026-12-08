#!/usr/bin/env python3
"""Decode one ASR expert using length-bucketed batches of verified audio pieces."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PIPELINE = ROOT / "pipeline"
sys.path.insert(0, str(HERE))
# Preserve expert runtime precedence for dependencies such as librosa.filters.
if str(PIPELINE) not in sys.path:
    sys.path.append(str(PIPELINE))

from backends import ExpertDecoder
from rsi_audio import read_wave
from rsi_decode_checkpoint_batched import decode_resumable_batched, digest
from rsi_manifest_shards import read_rows, select_shard

DEFAULT_BATCHES = {
    "canary_qwen_2_5b": 16,
    "hojo_asr_v1": 16,
    "ark_asr_3b": 8,
    "parakeet_tdt_0_6b_v2": 32,
    "qwen3_asr_1_7b_hf": 8,
}
SAMPLES_PER_PIECE = 30 * 16000


@dataclass
class Piece:
    samples: int
    row: int
    index: int
    item: Any


@dataclass
class PreparedWindow:
    pieces: list[Piece]
    piece_counts: list[int]


class BatchedDecoder:
    def __init__(self, piece_decoder, batch_size: int, prep_workers: int):
        if batch_size < 1 or prep_workers < 1:
            raise ValueError("batch_size and prep_workers must be positive")
        self.piece_decoder = piece_decoder
        self.batch_size = batch_size
        self.readers = ThreadPoolExecutor(max_workers=prep_workers, thread_name_prefix="read_wave")

    def close(self):
        self.readers.shutdown(wait=True)

    def prepare_batch(self, rows: Sequence[dict]) -> PreparedWindow:
        # Audio I/O, resampling and the native PCM checks run in parallel. One
        # prefetch thread calls the shared processor while the device generates.
        pieces = []
        counts = []
        for row_index, wave in enumerate(self.readers.map(read_wave, rows)):
            count = (len(wave) + SAMPLES_PER_PIECE - 1) // SAMPLES_PER_PIECE
            counts.append(count)
            for index in range(count):
                audio = wave[index * SAMPLES_PER_PIECE:(index + 1) * SAMPLES_PER_PIECE]
                pieces.append(Piece(len(audio), row_index, index, self.piece_decoder.prepare(audio)))
        pieces.sort(key=lambda piece: piece.samples, reverse=True)
        return PreparedWindow(pieces, counts)

    def generate_prepared(self, prepared: PreparedWindow) -> list[str]:
        texts = [[""] * count for count in prepared.piece_counts]
        for start in range(0, len(prepared.pieces), self.batch_size):
            group = prepared.pieces[start:start + self.batch_size]
            predictions = self.piece_decoder.generate([piece.item for piece in group])
            if isinstance(predictions, (str, bytes)) or len(predictions) != len(group):
                raise ValueError(f"expected {len(group)} piece transcripts")
            for piece, prediction in zip(group, predictions):
                if not isinstance(prediction, str):
                    raise TypeError("piece transcript must be text")
                texts[piece.row][piece.index] = prediction.strip()
        return [" ".join(row).strip() for row in texts]


def _positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("decode",), default="decode")
    parser.add_argument("--expert", required=True, choices=sorted(DEFAULT_BATCHES))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--row-indices-file", type=Path,
                        help="ordered JSON array of 0-based manifest row indices instead of round-robin sharding")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--shard-count", type=_positive, default=1)
    parser.add_argument("--shard-cache", type=Path, help="cache shared by ranks; default: beside the output")
    parser.add_argument("--batch-size", type=_positive, help="maximum audio pieces per device call")
    parser.add_argument("--window-rows", type=_positive, help="input rows per sorting window; default: 4 x batch size")
    parser.add_argument("--prep-workers", type=_positive, default=4, help="parallel verified audio readers")
    parser.add_argument("--max-new-tokens", type=_positive, default=256,
                        help="generation cap for Qwen, ARK and Canary")
    parser.add_argument("--checkpoint-rows", type=_positive, default=128)
    parser.add_argument("--sdpa-backend", choices=("math", "auto", "efficient", "flash"), default="math",
                        help="Qwen/ARK SDPA implementation; math matches the native worker")
    args = parser.parse_args(argv)
    if not 0 <= args.shard_rank < args.shard_count:
        parser.error("--shard-rank must be in [0, --shard-count)")
    args.batch_size = args.batch_size or DEFAULT_BATCHES[args.expert]
    args.window_rows = args.window_rows or 4 * args.batch_size
    args.shard_cache = args.shard_cache or args.output.parent / ".rsi-manifest-shards"
    return args


def _binding(args, row_indices_bytes=None):
    identity = {
        "expert": args.expert,
        "manifest_sha256": digest(args.manifest),
        "base_sha256": digest(args.model),
        "adapter_sha256": digest(args.adapter) if args.adapter else None,
        "seed": args.seed,
    }
    parent = json.loads(os.environ.get("RSI_DECODE_IDENTITY", "{}"))
    if parent:
        for key, value in identity.items():
            if parent.get(key) != value or key not in parent:
                raise ValueError(f"{key} differs from coordinator contract")
        if "decode_shards" in parent and parent["decode_shards"] != args.shard_count:
            raise ValueError("shard count differs from coordinator contract")

    files = [Path(__file__), HERE / "backends.py", HERE / "rsi_decode_checkpoint_batched.py",
             HERE / "rsi_manifest_shards.py", HERE / "run_rsi_expert_batched.sh",
             PIPELINE / "rsi_audio.py", PIPELINE / "rsi_expert_worker.py"]
    if args.expert == "parakeet_tdt_0_6b_v2":
        files.append(PIPELINE / "rsi_tdt_loss.py")
    vendor = ROOT.parent / "dataset/test/rover_v1/code/vendor_tao/runtime"
    if args.expert == "canary_qwen_2_5b":
        files.append(vendor / "canary_gen.py")
    elif args.expert == "hojo_asr_v1":
        files.append(vendor / "hojo_gen.py")

    if args.row_indices_file is not None:
        if row_indices_bytes is None:
            row_indices_bytes = args.row_indices_file.read_bytes()
        identity["row_indices_sha256"] = hashlib.sha256(row_indices_bytes).hexdigest()

    return {**parent, **identity, "decoder": "rsi_decode_v2",
            "batch_size": args.batch_size, "window_rows": args.window_rows,
            "prep_workers": args.prep_workers, "max_new_tokens": args.max_new_tokens,
            "sdpa_backend": args.sdpa_backend, "shard_rank": args.shard_rank,
            "shard_count": args.shard_count, "checkpoint_rows": args.checkpoint_rows,
            "implementation_sha256": {path.name: digest(path) for path in files}}


def _load(args):
    import numpy as np
    import torch
    from rsi_expert_worker import Backend

    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError("actual HIP device required")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    backend = Backend(args.expert, str(args.model))
    backend.load_adapter(args.adapter)
    return BatchedDecoder(ExpertDecoder(args.expert, backend, args.sdpa_backend, args.max_new_tokens),
                          args.batch_size, args.prep_workers)


def main(argv=None):
    args = arguments(argv)
    raw = args.row_indices_file.read_bytes() if args.row_indices_file is not None else None
    binding = _binding(args, raw)
    if raw is None:
        manifest = select_shard(args.manifest, binding["manifest_sha256"], args.shard_rank,
                                args.shard_count, args.shard_cache)
        selected = read_rows(manifest)
    else:
        indices = json.loads(raw)
        if not isinstance(indices, list):
            raise ValueError("--row-indices-file must contain a JSON array")
        rows = list(read_rows(args.manifest))
        for position, idx in enumerate(indices):
            if type(idx) is not int or not 0 <= idx < len(rows):
                raise ValueError(f"--row-indices-file entry {position} must be an integer in [0, {len(rows)})")
        selected = [rows[i] for i in indices]
        del rows, indices, raw
    decoder = None

    def start():
        nonlocal decoder
        decoder = _load(args)

    try:
        receipt = decode_resumable_batched(
            selected, None, args.output, binding,
            batch_size=args.window_rows, checkpoint_rows=args.checkpoint_rows,
            progress=lambda event: print(json.dumps(event), flush=True),
            on_start=start,
            prepare_batch=lambda rows: decoder.prepare_batch(rows),
            generate_prepared=lambda prepared: decoder.generate_prepared(prepared),
        )
    finally:
        if decoder is not None:
            decoder.close()
    print(json.dumps({"event": "decode_complete", **receipt}), flush=True)


if __name__ == "__main__":
    main()
