#!/usr/bin/env python3
"""Synchronous multi-GPU training for the Parakeet trainable joint.

This is a companion entry point for the very slow HIP TDT/RNNT update.  It
keeps the encoder and decoder frozen, wraps only ``model.joint`` in DDP, and
publishes the same ``joint.*`` adapter state consumed by the normal RSI
decoder.  Launch it with ``torchrun --nproc_per_node=4``.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import tempfile
from pathlib import Path

from rsi_audio import read_wave
from rsi_expert_worker import Backend, read_rows


def loss_batch(backend, joint, waves, labels):
    """Compute a padded Parakeet batch while routing the joint through DDP."""
    torch = backend.torch
    signals = [torch.from_numpy(wave) for wave in waves]
    signal = torch.nn.utils.rnn.pad_sequence(signals, batch_first=True).to("cuda")
    lengths = torch.tensor([len(wave) for wave in waves],
                           device="cuda", dtype=torch.long)
    token_ids = [backend.model.tokenizer.text_to_ids(label) for label in labels]
    if any(not ids for ids in token_ids):
        raise ValueError("manifest contains an empty Parakeet target")
    transcript = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(ids, dtype=torch.long) for ids in token_ids],
        batch_first=True, padding_value=0).to("cuda")
    transcript_len = torch.tensor([len(ids) for ids in token_ids],
                                  device="cuda", dtype=torch.long)
    with torch.no_grad():
        encoded, encoded_len = backend.model(input_signal=signal,
                                             input_signal_length=lengths)
        decoded, target_len, _ = backend.model.decoder(targets=transcript,
                                                       target_length=transcript_len)
    joint_logits = joint(encoder_outputs=encoded, decoder_outputs=decoded)
    return backend.model.loss(log_probs=joint_logits, targets=transcript,
                              input_lengths=encoded_len, target_lengths=target_len)


def balanced_micro_batches(indices, rows, world_size, batch_size, grad_accum):
    """Build equal-sized microbatches with similar TDT work on every rank.

    The pure PyTorch TDT fallback scales roughly with the product of encoded
    time frames and target tokens.  Duration-only balancing leaves a long
    transcript as a straggler, which can hold the DDP all-reduce until its
    process-group timeout.  Character count is a stable tokenizer-independent
    proxy for target-token count and is sufficient for scheduling.
    """
    def work(index):
        row = rows[index]
        duration = max(float(row.get("duration_sec", 0.0)), 1.0 / 16000.0)
        target_chars = max(len(str(row.get("label") or "")), 1)
        return duration * target_chars

    slots = []
    for micro_index in range(grad_accum):
        ranks = [[] for _ in range(world_size)]
        totals = [0.0] * world_size
        slots.append((ranks, totals))
    ordered = sorted(indices, key=work, reverse=True)
    for index in ordered:
        candidates = [
            (totals[rank], micro_index, rank)
            for micro_index, (ranks, totals) in enumerate(slots)
            for rank in range(world_size)
            if len(ranks[rank]) < batch_size
        ]
        _, micro_index, rank = min(candidates)
        slots[micro_index][0][rank].append(index)
        slots[micro_index][1][rank] += work(index)
    return [[slots[micro_index][0][rank]
             for micro_index in range(grad_accum)]
            for rank in range(world_size)]


def save_checkpoint(path, backend, optimizer, history, step, args):
    """Atomically publish a decoder-compatible adapter from rank zero."""
    torch = backend.torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = backend._adapter_state()
    summary = dict(expert="parakeet_tdt_0_6b_v2", distributed=True,
                   world_size=args.world_size, steps=step, epochs=args.epochs,
                   learning_rate=args.lr, batch_size=args.batch_size,
                   grad_accum=args.grad_accum, history=history)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".ddp-") as tmp:
        tmp = Path(tmp)
        torch.save(state, tmp / "adapter.pt")
        torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
        (tmp / "summary.json").write_text(json.dumps(summary, allow_nan=False) + "\n")
        (tmp / "checkpoint_meta.json").write_text(json.dumps(
            dict(expert="parakeet_tdt_0_6b_v2", optimizer_step=step,
                 world_size=args.world_size, global_batch=args.global_batch),
            indent=2) + "\n")
        tmp.rename(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--lr", type=float, default=3e-7)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4,
                    help="per-rank microbatch before gradient accumulation")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--checkpoint-interval", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--max-steps", type=int,
                    help="optional bounded smoke or resume run")
    args = ap.parse_args()

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    args.rank = int(os.environ.get("RANK", "0"))
    args.local_rank = int(os.environ.get("LOCAL_RANK", str(args.rank)))
    args.world_size = int(os.environ.get("WORLD_SIZE", "1"))
    args.global_batch = args.batch_size * args.grad_accum * args.world_size
    torch.cuda.set_device(args.local_rank)
    if args.world_size > 1:
        dist.init_process_group(backend="nccl", init_method="env://")
    random.seed(args.seed + args.rank)
    torch.manual_seed(args.seed + args.rank)

    rows = list(read_rows(args.manifest))
    if not rows or args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1:
        raise ValueError("invalid empty manifest or training budget")
    backend = Backend("parakeet_tdt_0_6b_v2", args.model)
    backend._training_mode()
    joint = DDP(backend.model.joint, device_ids=[args.local_rank],
                output_device=args.local_rank, broadcast_buffers=False,
                find_unused_parameters=False) if args.world_size > 1 else backend.model.joint
    optimizer = torch.optim.AdamW(backend.trainable.values(), lr=args.lr,
                                  betas=(0.9, 0.999), eps=1e-8, foreach=False)

    updates_per_epoch = math.ceil(len(rows) / args.global_batch)
    total_steps = updates_per_epoch * args.epochs
    if args.max_steps is not None:
        if args.max_steps < 1:
            raise ValueError("max-steps must be positive")
        total_steps = min(total_steps, args.max_steps)
    history = []
    for step in range(1, total_steps + 1):
        epoch, update = divmod(step - 1, updates_per_epoch)
        order = list(range(len(rows)))
        random.Random(args.seed + epoch).shuffle(order)
        begin = update * args.global_batch
        chosen = order[begin:begin + args.global_batch]
        if not chosen:
            continue
        required = args.global_batch
        chosen += [chosen[-1]] * (required - len(chosen))
        # Spread short and long utterances across ranks so one rank does not
        # hold the entire long-duration tail of a global batch.  The random
        # shuffle still determines which examples belong to this update.
        local_micro_batches = balanced_micro_batches(
            chosen, rows, args.world_size, args.batch_size, args.grad_accum)[args.rank]
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        local_rows = sum(len(indices) for indices in local_micro_batches)
        for micro_index, indices in enumerate(local_micro_batches):
            waves = []
            labels = []
            for index in indices:
                row = rows[index]
                label = str(row.get("label") or "").strip()
                if row.get("train_target_type") != "weighted_rover_pseudo_label" or not label:
                    raise ValueError("manifest contains a non-finalized training target")
                waves.append(read_wave(row))
                labels.append(label)
            sync = micro_index == len(local_micro_batches) - 1
            context = (contextlib.nullcontext() if sync or not hasattr(joint, "no_sync")
                       else joint.no_sync())
            with context:
                value = loss_batch(backend, joint, waves, labels)
                if not torch.isfinite(value):
                    raise RuntimeError("nonfinite Parakeet loss")
                (value * (len(indices) / local_rows)).backward()
            total_loss += float(value.detach()) * len(indices)
        norm = torch.nn.utils.clip_grad_norm_(backend.trainable.values(), 1.,
                                              error_if_nonfinite=True)
        optimizer.step()
        stats = torch.tensor([total_loss / local_rows], device="cuda")
        if args.world_size > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            stats /= args.world_size
        record = dict(step=step, epoch=epoch + 1, loss=float(stats.item()),
                      gradient_norm=float(norm), local_rows=local_rows,
                      global_batch=args.global_batch)
        history.append(record)
        if args.rank == 0:
            print(json.dumps(record), flush=True)
            if step == 1 or step % args.checkpoint_interval == 0 or step == total_steps:
                save_checkpoint(Path(args.output) / f"step_{step:06d}", backend,
                                optimizer, history, step, args)
        if args.world_size > 1:
            dist.barrier()
    if args.world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
