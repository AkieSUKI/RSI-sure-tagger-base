#!/usr/bin/env python3
"""Mini-batch Qwen3-ASR RSI adaptation. Run directly or with torchrun."""
from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
import difflib
import gzip
import json
import math
import os
from pathlib import Path
import queue
import random
import re
import tempfile
import threading
import time

from qwen3_lora import validate_kl_mode


AUDIO_FIELDS = ("sample_id", "audio", "source_audio", "audio_path", "audio_container",
                "audio_byte_offset", "audio_format", "start_sample_16k", "end_sample_16k",
                "start", "end", "sample_rate", "channel_policy", "preprocessing_id",
                "pcm_float32_sha256", "pcm16_sha256", "verified_pcm16_sha256", "prompt")


def language_prefix(language):
    return f"language {language}<asr_text>" if language else ""


def clean_transcript(text, language="English"):
    if not isinstance(text, str):
        raise ValueError("missing transcript")
    marker = language_prefix(language)
    text = text.strip().removeprefix(marker).strip()
    if not text or (marker and text.startswith(marker)):
        raise ValueError("empty transcript or repeated language prefix")
    return text


def build_official_prefix(processor, prompt="", language="English"):
    # Same build_prefix_messages(prompt, None) as qwen3_asr_sft_final, without
    # importing datasets/transformers/torch in the login-node helpers.
    messages = [{"role": "system", "content": prompt or ""},
                {"role": "user", "content": [{"type": "audio", "audio": None}]}]
    template = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return template + language_prefix(language)


def build_prompt_inputs(processor, backend, waves, prompts, language="English"):
    if backend == "official":
        texts = [build_official_prefix(processor, p, language) for p in prompts]
        return processor(text=texts, audio=waves, return_tensors="pt", padding=True)
    if backend == "hf":
        return processor.apply_transcription_request(audio=waves, language=language,
                                                     sampling_rate=16000, return_tensors="pt")
    raise ValueError(f"unknown backend: {backend}")


def _unpad(batch):
    ids, masks = batch["input_ids"], batch["attention_mask"]
    if hasattr(ids, "tolist"):
        ids, masks = ids.tolist(), masks.tolist()
    return [[token for token, keep in zip(seq, mask) if keep] for seq, mask in zip(ids, masks)]


def verify_prompt_parity(processor, backend, language="English", wrapper=None):
    """Check the actual packed training batch against three independent decode requests."""
    import numpy as np

    durations = (.5, 1.3, 2.7)
    waves = [np.zeros(round(16000 * sec), dtype=np.float32) for sec in durations]
    rows = [dict(label=f"test transcript {i}", qwen_hyp="", is_anchor=False,
                 duration_sec=sec, sample_weight=1., student_gap=0.)
            for i, sec in enumerate(durations)]
    tokenizer = processor.tokenizer
    audio_id = getattr(processor, "audio_token_id", None)
    if audio_id is None:
        audio_id = tokenizer.convert_tokens_to_ids(getattr(processor, "audio_token", "<|audio_pad|>"))
    training = build_prompt_inputs(processor, backend, waves, [""] * len(waves), language)
    packed = pack_targets(training, rows, tokenizer)
    sequences = _unpad(packed["inputs"])
    for i, wave in enumerate(waves):
        if backend == "official":
            expected = processor(text=[wrapper._build_text_prompt("", language)], audio=[wave],
                                 return_tensors="pt", padding=True)
        else:
            expected = processor.apply_transcription_request(audio=wave, language=language,
                                                             sampling_rate=16000, return_tensors="pt")
        inference, = _unpad(expected)
        labels = packed["labels"][i].tolist()
        first = next((j for j, label in enumerate(labels) if label != -100), len(labels))
        prefix = sequences[i][:first]
        if not inference or prefix != inference:
            raise AssertionError(f"{backend} item {i}: training/inference prompt token IDs differ")
        if not prefix.count(audio_id) or prefix.count(audio_id) != inference.count(audio_id):
            raise AssertionError(f"{backend} item {i}: invalid audio placeholder count")
        decoded = tokenizer.decode(prefix, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if language and decoded.count(language_prefix(language)) != 1:
            raise AssertionError(f"{backend} item {i}: expected exactly one language marker")
        transcript = list(tokenizer(rows[i]["label"], add_special_tokens=False)["input_ids"])
        target = transcript + [tokenizer.eos_token_id]
        padding = len(labels) - len(inference) - len(target)
        if (not transcript or target.count(tokenizer.eos_token_id) != 1 or
                sequences[i] != inference + target or
                labels != [-100] * len(inference) + target + [-100] * padding):
            raise AssertionError(f"{backend} item {i}: invalid transcript, EOS or label masking")


class Corpus:
    def __init__(self, path, max_duration_sec=None, backend="official", language="English",
                 label_reader=None, *, target_mode="pseudo_label", allow_custom_prompt=False):
        if target_mode not in ("pseudo_label", "official_gt"):
            raise ValueError(f"unknown target mode: {target_mode}")
        seen_ids = set()
        limit = (30. if backend == "hf" else 45.) if max_duration_sec is None else max_duration_sec
        self.rows, self.lengths = [], []
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as src:
            for number, line in enumerate(src, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                try:
                    sample_id = row.get("sample_id")
                    if not isinstance(sample_id, str) or not sample_id.strip():
                        raise ValueError("missing sample_id")
                    if sample_id in seen_ids:
                        raise ValueError(f"duplicate sample_id: {sample_id}")
                    seen_ids.add(sample_id)
                    if row.get("prompt") and not allow_custom_prompt:
                        raise ValueError("non-empty prompt requires --allow-custom-prompt")
                    if target_mode == "pseudo_label":
                        if row.get("train_target_type") != "weighted_rover_pseudo_label":
                            raise ValueError("train_target_type must be weighted_rover_pseudo_label")
                        target = label_reader(row) if label_reader else row.get("label") or row.get("text")
                    else:
                        # Reuse the authorized GT control's provenance and checksum checks.
                        from rsi_expert_worker import OFFICIAL_TARGET, training_label
                        target = training_label(row, OFFICIAL_TARGET)
                    label = clean_transcript(target, language)
                    duration = float(row["duration_sec"])
                    weight = float(row.get("sample_weight", 1.))
                    gap = float(row.get("student_gap", 0.))
                    if not math.isfinite(duration) or not 0 < duration <= limit:
                        raise ValueError(f"invalid duration_sec: {duration}")
                    if not math.isfinite(weight) or weight < 0 or not math.isfinite(gap):
                        raise ValueError("invalid sample_weight or student_gap")
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
                item = {k: row[k] for k in AUDIO_FIELDS if k in row}
                container, offset = row.get("audio_container"), row.get("audio_byte_offset")
                if container and not (row.get("audio") or row.get("source_audio") or row.get("audio_path")):
                    item["audio"] = f"{container}:{offset}" if offset is not None else container
                item.update(label=label, duration_sec=duration, sample_weight=weight,
                            qwen_hyp=row.get("qwen_hyp") or "", is_anchor=bool(row.get("is_anchor", False)),
                            student_gap=gap)
                self.rows.append(item)
                self.lengths.append(round(duration * 13 + len(label) / 4))
        if not self.rows:
            raise ValueError(f"empty manifest: {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def build_length_grouped_indices(lengths, mega_batch_size, seed, epoch):
    if mega_batch_size < 1:
        raise ValueError("mega_batch_size must be positive")
    order = list(range(len(lengths)))
    random.Random(seed + epoch).shuffle(order)
    for start in range(0, len(order), mega_batch_size):
        block = slice(start, start + mega_batch_size)
        order[block] = sorted(order[block], key=lengths.__getitem__, reverse=True)
    return order


def shard_indices_for_ddp(indices, rank, world_size, drop_last=False, batch_size=1):
    if not 0 <= rank < world_size or batch_size < 1:
        raise ValueError("invalid rank, world size or batch size")
    width = world_size * batch_size
    n = len(indices)
    total = n - n % width if drop_last else n + (-n % width)
    # Cyclic padding also covers tiny manifests smaller than one rank's batch.
    return [indices[i % n] for i in range(rank, total, world_size)]


class DistributedLengthGroupedSampler:
    def __init__(self, lengths, batch_size, rank=0, world_size=1, seed=42, drop_last=False,
                 mega_batch_size=None):
        self.lengths, self.batch_size = lengths, batch_size
        self.rank, self.world_size = rank, world_size
        self.seed, self.epoch, self.drop_last = seed, 0, drop_last
        self.mega_batch_size = mega_batch_size or 8 * world_size * batch_size

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        batches, tail = divmod(len(self.lengths), self.world_size * self.batch_size)
        return (batches + int(bool(tail) and not self.drop_last)) * self.batch_size

    def __iter__(self):
        indices = build_length_grouped_indices(self.lengths, self.mega_batch_size, self.seed, self.epoch)
        return iter(shard_indices_for_ddp(indices, self.rank, self.world_size, self.drop_last, self.batch_size))


_WORD = re.compile(r"[^\W_]+(?:['‘’][^\W_]+)*")


def compute_word_diff_spans(qwen_hyp, label, is_anchor=False):
    if is_anchor or not qwen_hyp or not qwen_hyp.strip():
        return []

    def normalized(matches):
        return [m.group().casefold().replace('’', "'").replace('‘', "'") for m in matches]

    words = list(_WORD.finditer(label))
    source, target = normalized(_WORD.finditer(qwen_hyp)), normalized(words)
    if not source or source == target:
        return []
    matcher = difflib.SequenceMatcher(None, source, target, autojunk=False)
    return [m.span() for kind, _, _, start, end in matcher.get_opcodes()
            if kind in ("replace", "insert") for m in words[start:end]]


def _token_offsets(label, ids, tokenizer):
    try:
        encoded = tokenizer(label, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded["offset_mapping"]
        if list(encoded["input_ids"]) == ids and len(offsets) == len(ids):
            return offsets
    except (TypeError, NotImplementedError, ValueError, KeyError):
        pass
    # Slow tokenizer: only trust decoded prefixes that agree with the original.
    # Multiple byte tokens completing a single character share its offset.
    offsets, pending, start = [], 0, 0
    for end in range(1, len(ids) + 1):
        try:
            prefix = tokenizer.decode(ids[:end], clean_up_tokenization_spaces=False)
        except TypeError:
            prefix = tokenizer.decode(ids[:end])
        if label.startswith(prefix) and len(prefix) > start:
            offsets.extend([(start, len(prefix))] * (end - pending))
            start, pending = len(prefix), end
    if start != len(label):
        return [(0, 0)] * len(ids)
    return offsets + [(0, 0)] * (len(ids) - pending)


def build_token_diff_mask(label, target_token_ids, tokenizer, diff_spans):
    ids = list(target_token_ids)
    if not diff_spans or not ids:
        return [False] * len(ids)
    eos = ids[-1] == tokenizer.eos_token_id
    offsets = _token_offsets(label, ids[:-1] if eos else ids, tokenizer)
    return [a < b and any(a < end and b > start for start, end in diff_spans)
            for a, b in offsets] + ([False] if eos else [])


def pack_target(prefix, row, tokenizer):
    """Append the cleaned transcript and EOS, never supervising the inference prompt."""
    label = row["label"]
    target = list(tokenizer(label, add_special_tokens=False)["input_ids"]) + [tokenizer.eos_token_id]
    spans = compute_word_diff_spans(row["qwen_hyp"], label, row["is_anchor"])
    diff = build_token_diff_mask(label, target, tokenizer, spans)
    return prefix + target, [-100] * len(prefix) + target, [False] * len(prefix) + diff


def pack_targets(inputs, rows, tokenizer):
    """Preserve audio features; remove inference padding before appending targets."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    prefixes = _unpad(inputs)
    if len(prefixes) != len(rows) or not all(prefixes):
        raise ValueError("invalid prompt batch")
    sequences, labels, masks = [], [], []
    for prefix, row in zip(prefixes, rows):
        sequence, supervised, diff = pack_target(prefix, row, tokenizer)
        sequences.append(torch.tensor(sequence, dtype=torch.long))
        labels.append(torch.tensor(supervised, dtype=torch.long))
        masks.append(torch.tensor(diff, dtype=torch.bool))
    batch = dict(inputs)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    batch["input_ids"] = pad_sequence(sequences, batch_first=True, padding_value=pad)
    lengths = torch.tensor([len(seq) for seq in sequences])
    batch["attention_mask"] = (torch.arange(lengths.max())[None, :] < lengths[:, None]).long()
    for key in ("token_type_ids", "mm_token_type_ids"):
        if key in inputs:
            types = torch.zeros_like(batch["input_ids"])
            for i, prefix in enumerate(prefixes):
                types[i, :len(prefix)] = inputs[key][i][inputs["attention_mask"][i].bool()]
            batch[key] = types
    return dict(inputs=batch, labels=pad_sequence(labels, batch_first=True, padding_value=-100),
                is_diff=pad_sequence(masks, batch_first=True, padding_value=False),
                sample_weight=torch.tensor([r["sample_weight"] for r in rows], dtype=torch.float32),
                stats=torch.tensor([len(rows), sum(r["duration_sec"] for r in rows),
                                    sum(r["student_gap"] for r in rows), sum(r["is_anchor"] for r in rows)]))


class Collate:
    def __init__(self, processor, backend, language):
        self.processor, self.backend, self.language = processor, backend, language

    def __call__(self, rows):
        from rsi_audio import read_wave
        inputs = build_prompt_inputs(self.processor, self.backend, [read_wave(r) for r in rows],
                                     [r.get("prompt", "") for r in rows], self.language)
        return pack_targets(inputs, rows, self.processor.tokenizer)


def _loss_positions(labels, is_diff, sample_weight, diff_token_weight, kl_scope):
    import torch
    if kl_scope not in ("all", "unchanged"):
        raise ValueError("invalid KL scope")
    valid = labels[:, 1:].ne(-100)
    diff = is_diff[:, 1:][valid]
    weights = sample_weight.float()[:, None].expand_as(valid)[valid]
    active = ~diff if kl_scope == "unchanged" else torch.ones_like(diff)
    return valid, active, weights * torch.where(diff, diff_token_weight, 1.), weights[active]


class _WindowPrefetcher:
    """One producer for a known number of accumulation windows."""
    def __init__(self, batches, total_batches, accumulation):
        self._queue = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._produce, daemon=True,
                                        args=(batches, total_batches, accumulation))
        self._thread.start()

    def _put(self, item):
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=.1)
                return
            except queue.Full:
                continue

    def _produce(self, batches, total_batches, accumulation):
        try:
            for start in range(0, total_batches, accumulation):
                window = []
                for _ in range(min(accumulation, total_batches - start)):
                    if self._stop.is_set():
                        return
                    window.append(next(batches))
                self._put(window)
        except StopIteration:
            self._put(RuntimeError("DataLoader ended before the expected batch count"))
        except BaseException as exc:
            self._put(exc)

    def get(self):
        item = self._queue.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self._stop.set()
        self._thread.join()


def window_denominators(window, diff_token_weight=1., kl_scope="unchanged", *, device="cpu", world_size=1):
    """Sum actual shifted token weights before any backward, including short final windows."""
    import torch
    import torch.distributed as dist
    sums = []
    for batch in window:
        _, _, ce, kl = _loss_positions(batch["labels"], batch["is_diff"], batch["sample_weight"],
                                       diff_token_weight, kl_scope)
        sums.append(torch.stack((ce.sum(), kl.sum())))
    denoms = torch.stack(sums).sum(dim=0).to(device)
    if world_size > 1:
        dist.all_reduce(denoms)
        # DDP averages gradients across ranks. Divide by global weights / world_size.
        denoms /= world_size
    return denoms


def _chunked_numerator(fn, student, target, weights, chunk_size):
    # Recompute each chunk during backward: otherwise autograd saves FP32 log-probs
    # for *every* chunk until backward and peak memory still grows with token count.
    if not len(student):
        return student.sum().float()  # differentiable zero, even with no active KL tokens
    if len(student) <= chunk_size:
        return fn(student, target, weights)
    from torch.utils.checkpoint import checkpoint
    total = student.new_zeros((), dtype=weights.dtype)
    for start in range(0, len(student), chunk_size):
        sl = slice(start, start + chunk_size)
        total = total + checkpoint(fn, student[sl], target[sl], weights[sl],
                                   use_reentrant=False, preserve_rng_state=False)
    return total


def compute_weighted_loss(logits, labels, is_diff, sample_weight, diff_token_weight=1.,
                          ref_logits=None, kl_weight=0., kl_scope="unchanged", kl_temp=1.,
                          *, denoms=None, chunk_size=256, positions=None):
    """Causal CE and KL(ref || student); reference may already be compact [active, vocab]."""
    import torch
    import torch.nn.functional as F

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    valid, active, ce_weights, kl_weights = positions or _loss_positions(
        labels, is_diff, sample_weight, diff_token_weight, kl_scope)
    student = logits[:, :-1][valid]
    if denoms is None:
        denoms = torch.stack((ce_weights.sum(), kl_weights.sum()))
    ce_denom, kl_denom = torch.where(denoms > 0, denoms, 1.)

    def ce_chunk(scores, targets, weights):
        return (F.cross_entropy(scores.float(), targets, reduction="none") * weights).sum()

    def kl_chunk(scores, reference, weights):
        log_ref = F.log_softmax(reference.float() / kl_temp, dim=-1)
        log_student = F.log_softmax(scores.float() / kl_temp, dim=-1)
        kl = (log_ref.exp() * (log_ref - log_student)).sum(dim=-1)
        return (kl * weights).sum() * kl_temp ** 2

    ce_loss = _chunked_numerator(ce_chunk, student, labels[:, 1:][valid], ce_weights, chunk_size) / ce_denom
    kl_loss = ce_loss.new_zeros(())
    if kl_weight > 0:
        if ref_logits is None or kl_temp <= 0:
            raise ValueError("invalid KL reference or temperature")
        ref = ref_logits.detach()
        if ref.ndim == 3:
            ref = ref[:, :-1][valid][active]
        kl_student = student[active]
        if ref.shape != kl_student.shape:
            raise ValueError("KL reference shape does not match active tokens")
        kl_loss = _chunked_numerator(kl_chunk, kl_student, ref, kl_weights, chunk_size) / kl_denom
    return ce_loss + kl_weight * kl_loss, ce_loss, kl_loss


def _microbatch(model, unwrapped, batch, args, device, denoms):
    import torch
    from qwen3_lora import disable_adapter
    inputs = {k: v.to(device, non_blocking=True) for k, v in batch["inputs"].items()}
    labels, diff, weights = (batch[k].to(device, non_blocking=True)
                             for k in ("labels", "is_diff", "sample_weight"))
    positions = _loss_positions(labels, diff, weights, args.diff_token_weight, args.kl_scope)
    valid, active = positions[:2]
    ref_active = None
    if args.kl_weight > 0:
        # Separate autocast scopes: don't reuse no-grad cached casts for the student.
        was_training = unwrapped.training
        try:
            unwrapped.eval()
            with torch.no_grad(), disable_adapter(unwrapped), torch.autocast("cuda", dtype=torch.bfloat16):
                ref_full = unwrapped(**inputs, use_cache=False).logits
                ref_active = ref_full[:, :-1][valid][active].detach()
                del ref_full
        finally:
            unwrapped.train(was_training)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(**inputs, use_cache=False).logits
    return compute_weighted_loss(logits, labels, diff, weights, args.diff_token_weight,
                                 ref_active, args.kl_weight, args.kl_scope, args.kl_temp,
                                 denoms=denoms, chunk_size=args.loss_chunk_size, positions=positions)


def _check_trainable_gradients(model):
    import torch
    missing, finite = [], {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is None:
                missing.append(name)
            else:
                finite[name] = torch.isfinite(param.grad).all()
    bad = []
    if finite:
        flags = torch.stack(list(finite.values())).tolist()
        bad = [name for name, ok in zip(finite, flags) if not ok]
    if missing or bad:
        raise RuntimeError(f"Invalid first-step gradients: missing={missing}, nonfinite={bad}")


def enable_batched_audio_encoder(thinker):
    """Pack official Qwen3-ASR audio inputs while keeping utterances isolated."""
    if not (hasattr(thinker, "audio_tower") and hasattr(thinker, "get_audio_features")
            and hasattr(thinker.audio_tower, "_prepare_attention_mask")):
        return

    import types
    import torch
    from torch import nn
    from torch.nn import functional as F
    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
        BaseModelOutput, _get_feat_extract_output_lengths,
    )

    # Mirror Qwen3ASRAudioEncoder.forward, adding a shared mask for non-FA2 layers.
    def forward(
        self,
        input_features,
        feature_lens=None,
        aftercnn_lens=None,
    ):
        r"""
        feature_lens (`torch.LongTensor` of shape `(batch_size,)`):
            mel length
        aftercnn_lens (`torch.LongTensor` of shape `(batch_size,)`):
            mel length after cnn
        """
        aftercnn_lens = _get_feat_extract_output_lengths(feature_lens)
        chunk_num = torch.ceil(feature_lens / (self.n_window * 2)).long()

        chunk_lengths = torch.tensor(
            [self.n_window * 2] * chunk_num.sum(),
            dtype=torch.long,
            device=feature_lens.device,
        )
        tail_chunk_index = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
        chunk_lengths[tail_chunk_index] = feature_lens % (self.n_window * 2)
        chunk_lengths[chunk_lengths == 0] = self.n_window * 2

        chunk_list = input_features.T.split(chunk_lengths.tolist(), dim=0)
        padded_feature = nn.utils.rnn.pad_sequence(chunk_list, batch_first=True).transpose(1, 2)
        feature_lens_after_cnn = _get_feat_extract_output_lengths(chunk_lengths)
        padded_mask_after_cnn = nn.utils.rnn.pad_sequence(
            [torch.ones(length, dtype=torch.bool, device=padded_feature.device) for length in feature_lens_after_cnn],
            batch_first=True,
        )
        padded_feature = padded_feature.unsqueeze(1)
        # Split to chunk to avoid OOM during convolution
        padded_embeds = []
        for chunk in padded_feature.split(self.conv_chunksize, dim=0):
            padded_embed = F.gelu(self.conv2d1(chunk))
            padded_embed = F.gelu(self.conv2d2(padded_embed))
            padded_embed = F.gelu(self.conv2d3(padded_embed))
            padded_embeds.append(padded_embed)
        padded_embed = torch.cat(padded_embeds, dim=0)
        b, c, f, t = padded_embed.size()
        padded_embed = self.conv_out(padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))

        positional_embedding = (
            self.positional_embedding.positional_embedding[: padded_embed.shape[1], :]
            .unsqueeze(0)
            .to(padded_embed.dtype)
        )
        padded_embed = padded_embed + positional_embedding
        hidden_states = padded_embed[padded_mask_after_cnn]
        cu_chunk_lens = [0]
        window_aftercnn = padded_mask_after_cnn.shape[-1] * (self.n_window_infer // (self.n_window * 2))
        for cnn_len in aftercnn_lens:
            cu_chunk_lens += [window_aftercnn] * (cnn_len // window_aftercnn)
            remainder = cnn_len % window_aftercnn
            if remainder != 0:
                cu_chunk_lens += [remainder]
        cu_seqlens = torch.tensor(cu_chunk_lens, device=aftercnn_lens.device).cumsum(-1, dtype=torch.int32)

        attention_mask = None
        if self.config._attn_implementation != "flash_attention_2":
            # The original non-FA2 loop attends across all windows of each utterance.
            utt_seqlens = F.pad(aftercnn_lens, (1, 0), value=0).cumsum(-1, dtype=torch.int32)
            attention_mask = self._prepare_attention_mask(hidden_states, utt_seqlens)
        for encoder_layer in self.layers:
            layer_outputs = encoder_layer(hidden_states, cu_seqlens, attention_mask=attention_mask)
            hidden_states = layer_outputs[0]

        hidden_states = self.ln_post(hidden_states)
        hidden_states = self.proj1(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.proj2(hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states)

    def get_audio_features(self, input_features, feature_attention_mask=None, audio_feature_lengths=None):
        feature_lens = (torch.sum(feature_attention_mask, dim=1) if feature_attention_mask is not None
                        else audio_feature_lengths)
        packed = torch.cat([feat[:, :int(length)] for feat, length in zip(input_features, feature_lens)], dim=1)
        return self.audio_tower(packed, feature_lens=feature_lens).last_hidden_state

    thinker.audio_tower.forward = types.MethodType(forward, thinker.audio_tower)
    thinker.get_audio_features = types.MethodType(get_audio_features, thinker)


def _load_model(args):
    import torch
    from qwen3_lora import apply_qwen3_adaptation
    dtype = torch.float32 if args.train_mode == "full_kl" else torch.bfloat16
    wrapper = None
    if args.backend == "official":
        from qwen_asr import Qwen3ASRModel
        wrapper = Qwen3ASRModel.from_pretrained(str(args.model), dtype=dtype, device_map=None,
                                               local_files_only=True)
        model, processor = wrapper.model, wrapper.processor
    else:
        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
        processor = AutoProcessor.from_pretrained(str(args.model), local_files_only=True)
        model = Qwen3ASRForConditionalGeneration.from_pretrained(
            str(args.model), dtype=dtype, attn_implementation="sdpa", local_files_only=True)
    if args.verify_prompt_parity:
        verify_prompt_parity(processor, args.backend, args.language, wrapper)
    info = apply_qwen3_adaptation(model, train_mode=args.train_mode, lora_profile=args.lora_profile,
                                  r=args.r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                                  audio_mlp=args.audio_mlp, llm_mlp=args.llm_mlp,
                                  kl_weight=args.kl_weight)
    if not info["trainable_params"]:
        raise RuntimeError("no Qwen3 adaptation targets found")
    # The official outer forward is generation-only. Wrap the thinker itself
    # in DDP, while retaining the original outer namespace for native exports.
    forward_model = getattr(model, "thinker", model)
    if args.backend == "official" and args.batched_audio_encoder:
        enable_batched_audio_encoder(forward_model)
    if args.gradient_checkpointing:
        forward_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        forward_model.gradient_checkpointing_disable()
    model.train()
    return model, forward_model, processor, info


def _export(model, processor, args, destination, metadata):
    from qwen3_lora import merge_and_save_model, save_lora_adapter

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "TRAINING_COMPLETE.json").unlink(missing_ok=True)
    if args.train_mode != "full_kl":
        save_lora_adapter(model, destination / "adapter", metadata)
    # Old official assets have sampling-only temperature under greedy decoding.
    # Normalize it before the merge helper revalidates the copied config. Leave
    # the source model directory and live training config untouched.
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        base = Path(tmp)
        for asset in args.model.iterdir():
            if asset.is_file() and asset.suffix in (".json", ".txt", ".jinja"):
                (base / asset.name).symlink_to(asset.resolve())
        generation = base / "generation_config.json"
        if generation.exists():
            config = json.loads(generation.read_text())
            if not config.get("do_sample", False):
                generation.unlink()
                config["temperature"] = 1.
                generation.write_text(json.dumps(config))
        merge_and_save_model(model, processor, base, destination, args.backend, metadata)


def _cosine(step, steps, warmup):
    if step < warmup:
        return (step + 1) / warmup
    return .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def train(args, label_reader=None):
    validate_kl_mode(args.train_mode, args.kl_weight)
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader
    from torch.nn.parallel import DistributedDataParallel

    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if world < 1 or not torch.cuda.is_available():
        raise RuntimeError("training requires at least one CUDA or HIP device")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group(backend="nccl")  # RCCL on ROCm builds
    try:
        rank = dist.get_rank() if world > 1 else 0
        torch.manual_seed(args.seed)
        corpus = Corpus(args.manifest, args.max_duration_sec, args.backend, args.language, label_reader,
                        target_mode=args.target_mode, allow_custom_prompt=args.allow_custom_prompt)
        sampler = DistributedLengthGroupedSampler(corpus.lengths, args.batch_size, rank, world, args.seed)
        outer, unwrapped, processor, info = _load_model(args)
        outer.to(device)
        model = (DistributedDataParallel(unwrapped, device_ids=[local], find_unused_parameters=False)
                 if world > 1 else unwrapped)
        torch.manual_seed(args.seed + rank)
        loader = DataLoader(corpus, batch_size=args.batch_size, sampler=sampler,
                            collate_fn=Collate(processor, args.backend, args.language),
                            num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
                            prefetch_factor=args.prefetch if args.workers else None)
        accumulation = args.grad_acc or max(1, round(args.global_batch / (args.batch_size * world)))
        updates = math.ceil(len(loader) / accumulation)
        steps = math.ceil(args.epochs * updates)
        if args.max_steps is not None:
            steps = min(steps, args.max_steps)
        warmup = math.ceil(steps * args.warmup_ratio)
        params = [p for p in unwrapped.parameters() if p.requires_grad]
        if any(p.dtype != torch.float32 for p in params):
            raise RuntimeError("trainable master parameters must be FP32")
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(.9, .999))
        info.update(base_model=str(args.model), backend=args.backend, rows=len(corpus), world_size=world,
                    gradient_checkpointing=args.gradient_checkpointing, loss_chunk_size=args.loss_chunk_size,
                    grad_acc=accumulation, batch_size=args.batch_size, audio_mlp=args.audio_mlp,
                    llm_mlp=args.llm_mlp, language=args.language, train_file=str(args.manifest),
                    target_mode=args.target_mode, allow_custom_prompt=args.allow_custom_prompt)
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "TRAINING_COMPLETE.json").unlink(missing_ok=True)
            print(json.dumps(dict(event="train_ready", steps=steps, **info)), flush=True)

        def save(destination):
            if rank == 0:
                _export(outer, processor, args, destination, dict(info, global_step=step, epochs=epoch))
            if world > 1:
                dist.barrier()

        step = 0
        for epoch_index in range(math.ceil(args.epochs)):
            sampler.set_epoch(epoch_index)
            total_batches = min(len(loader), (steps - step) * accumulation)
            with closing(_WindowPrefetcher(iter(loader), total_batches, accumulation)) as windows:
                for start in range(0, total_batches, accumulation):
                    begin = time.perf_counter()
                    window = windows.get()
                    ready = time.perf_counter()
                    count = len(window)
                    lr = args.lr * _cosine(step, steps, warmup)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    optimizer.zero_grad(set_to_none=True)
                    totals = torch.zeros(7, device=device)
                    denoms = window_denominators(window, args.diff_token_weight, args.kl_scope,
                                                 device=device, world_size=world)
                    for micro, batch in enumerate(window):
                        sync = model.no_sync() if world > 1 and micro + 1 < count else nullcontext()
                        with sync:
                            losses = _microbatch(model, unwrapped, batch, args, device, denoms)
                            losses[0].backward()
                        totals[:3] += torch.stack([v.detach() for v in losses]) / world
                        totals[3:] += batch["stats"].to(device, non_blocking=True)
                    del window
                    if step == 0:
                        _check_trainable_gradients(outer)
                    norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm, error_if_nonfinite=True)
                    optimizer.step()
                    if world > 1:
                        dist.all_reduce(totals)
                    loss, ce, kl, samples, audio, gap, anchors = totals.tolist()
                    # totals.tolist() above synchronizes the step's device work.
                    end = time.perf_counter()
                    elapsed = end - begin
                    step += 1
                    epoch = epoch_index + (start + count) / len(loader)
                    if rank == 0:
                        record = dict(step=step, epoch=epoch, loss=loss, ce_loss=ce, kl_loss=kl,
                                      grad_norm=float(norm), lr=lr, samples_per_sec=samples / elapsed,
                                      peak_mem_gib=torch.cuda.max_memory_allocated() / 1024**3,
                                      audio_sec_per_sec=audio / elapsed, step_time_sec=elapsed,
                                      data_time_sec=ready - begin, compute_time_sec=end - ready,
                                      mean_student_gap=gap / samples, anchor_frac=anchors / samples)
                        line = json.dumps(record, allow_nan=False)
                        with (args.output / "train_metrics.jsonl").open("w" if step == 1 else "a") as out:
                            print(line, file=out)
                        print(line, flush=True)
                    if args.save_steps and step % args.save_steps == 0 and step < steps:
                        save(args.output / f"checkpoint-{step}")
                    if step == steps:
                        save(args.output)
                        return
    finally:
        if world > 1:
            dist.destroy_process_group()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "manifest", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--backend", choices=("official", "hf"), default="official")
    p.add_argument("--batched-audio-encoder", action=argparse.BooleanOptionalAction, default=True,
                   help="Encode all utterances in one audio tower pass (official backend only)")
    p.add_argument("--language", default="English")
    p.add_argument("--verify-prompt-parity", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--allow-custom-prompt", action="store_true")
    p.add_argument("--target-mode", choices=("pseudo_label", "official_gt"), default="pseudo_label",
                   help="Use official_gt only for authorized ground-truth controls")
    p.add_argument("--max-duration-sec", type=float)
    p.add_argument("--train-mode", choices=("lora", "projector", "full_kl"), default="lora")
    p.add_argument("--lora-profile", choices=("default", "conservative"), default="default")
    p.add_argument("--r", "--lora-r", type=int)
    p.add_argument("--lora-alpha", type=float)
    p.add_argument("--lora-dropout", type=float, default=.05)
    p.add_argument("--audio-mlp", action="store_true")
    p.add_argument("--llm-mlp", action="store_true")
    p.add_argument("--diff-token-weight", type=float, default=1.)
    p.add_argument("--kl-weight", type=float, default=0.)
    p.add_argument("--kl-scope", choices=("unchanged", "all"), default="unchanged")
    p.add_argument("--loss-chunk-size", type=int, default=256)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--kl-temp", type=float, default=1.)
    p.add_argument("--batch-size", "--per-device-batch-size", type=int, default=8)
    p.add_argument("--grad-acc", type=int)
    p.add_argument("--global-batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--prefetch", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--warmup-ratio", type=float, default=.05)
    p.add_argument("--max-grad-norm", type=float, default=1.)
    p.add_argument("--epochs", type=float, default=1.)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--save-steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    validate_kl_mode(args.train_mode, args.kl_weight)
    if args.model.resolve() == args.output.resolve():
        p.error("output must not overwrite the base model")
    if (any(not math.isfinite(v) for v in vars(args).values() if isinstance(v, float)) or
            any(v is not None and v <= 0 for v in (args.epochs, args.batch_size, args.global_batch,
                args.grad_acc, args.max_steps, args.loss_chunk_size, args.kl_temp, args.max_duration_sec, args.prefetch,
                args.lr, args.max_grad_norm, args.r)) or not 0 <= args.warmup_ratio < 1 or
            min(args.workers, args.save_steps, args.weight_decay, args.kl_weight, args.diff_token_weight) < 0):
        p.error("invalid training hyperparameters")
    return args


def main(argv=None):
    train(parse_args(argv))


if __name__ == "__main__":
    main()
