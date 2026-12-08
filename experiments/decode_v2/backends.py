"""Piece-level ASR batching with the generation settings of the native RSI worker."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from functools import wraps
from threading import Lock
from unittest.mock import patch


def _pad(items, value, left=False):
    """Collate singleton tensors along their last dimension."""
    tensor = items[0]
    width = max(x.shape[-1] for x in items)
    out = tensor.new_full((len(items), *tensor.shape[1:-1], width), value)
    for i, item in enumerate(items):
        if item.shape[0] != 1 or item.shape[1:-1] != tensor.shape[1:-1]:
            raise ValueError("incompatible processor output shapes")
        start = width - item.shape[-1] if left else 0
        out[i, ..., start:start + item.shape[-1]] = item[0]
    return out


@contextmanager
def _ark_lengths(model, lengths):
    """Supply true feature lengths and left-padding-aware positions during one generate()."""
    if len(lengths) == 1:
        yield
        return
    original_inject = model._inject_audio_embeddings_batch_encode_then_loop_scatter
    original_prepare = model.prepare_inputs_for_generation

    def inject(input_ids, inputs_embeds, audios):
        # The ARK Whisper encoder has no padding mask. Use the original injection
        # (including its feature alignment) separately for each true-length audio.
        if min(lengths) == max(lengths):
            return original_inject(input_ids, inputs_embeds, audios)
        for i, length in enumerate(lengths):
            original_inject(input_ids[i:i + 1], inputs_embeds[i:i + 1],
                            audios[i:i + 1, ..., :length])
        return inputs_embeds

    @wraps(original_prepare)
    def prepare(input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs):
        result = original_prepare(input_ids, past_key_values=past_key_values,
                                  attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs)
        if attention_mask is not None:
            positions = attention_mask.long().cumsum(-1) - 1
            positions.masked_fill_(attention_mask == 0, 1)
            result["position_ids"] = positions[:, -result["input_ids"].shape[1]:]
        return result

    # Restrict hooks to the generation call. input features and this model are
    # prepared and used by separate threads, but only the consumer calls generate.
    with patch.object(model, "_inject_audio_embeddings_batch_encode_then_loop_scatter", inject), \
            patch.object(model, "prepare_inputs_for_generation", prepare):
        yield


@contextmanager
def _hojo_left_padding(decoder_model):
    """The SDK right-pads speech. HF samples the final prompt column for every beam."""
    import torch
    original_generate = decoder_model.generate

    @wraps(original_generate)
    def generate(*, inputs_embeds, attention_mask, **kwargs):
        width = attention_mask.shape[1]
        indices = (torch.arange(width, device=attention_mask.device)[None, :]
                   + attention_mask.long().sum(-1, keepdim=True)) % width
        left_mask = attention_mask.gather(1, indices)
        left_embeds = inputs_embeds.gather(1, indices.unsqueeze(-1).expand_as(inputs_embeds))
        return original_generate(inputs_embeds=left_embeds, attention_mask=left_mask, **kwargs)

    with patch.object(decoder_model, "generate", generate):
        yield


def _hojo_cap(model, frames):
    # SDK 0.1.3 encode_speech splits into 3000-frame windows, with three
    # stride-2 stages. The checkpoint's linear bottleneck preserves this length.
    if model.config.model.get("input_layer") != "linear":
        raise ValueError("Hojo duration grouping requires the linear bottleneck")
    encoded = (frames // 3000) * 375 + ((frames % 3000 + 7) // 8)
    return max(10, min(int(model.config.generate.get("max_new_tokens", 200)), 2 * encoded + 10))


def _texts(items, expected):
    if not isinstance(items, (list, tuple)) or len(items) != expected:
        raise ValueError(f"decoder returned an unexpected number of hypotheses (expected {expected})")
    if any(not isinstance(item, str) for item in items):
        raise TypeError("decoder returned a non-text hypothesis")
    return [item.strip() for item in items]


class ExpertDecoder:
    """CPU feature preparation followed by generation of one transcript per piece."""

    def __init__(self, expert, backend, sdpa_backend="math", max_new_tokens=256):
        self.expert = expert
        self.backend = backend
        self.model = backend.model
        # One CPU producer prepares future inputs while the consumer decodes
        # tokens. Fast tokenizers can mutate padding/truncation during encode.
        self.processor_lock = Lock()
        self.sdpa_backend = sdpa_backend
        self.max_new_tokens = max_new_tokens
        if expert not in ("qwen3_asr_1_7b_hf", "ark_asr_3b", "canary_qwen_2_5b",
                          "hojo_asr_v1", "parakeet_tdt_0_6b_v2"):
            raise ValueError(f"unsupported ASR expert {expert}")

    def prepare(self, piece):
        if self.expert == "qwen3_asr_1_7b_hf":
            with self.processor_lock:
                return self.backend.processor.apply_transcription_request(
                    audio=piece, language="English", sampling_rate=16000, return_tensors="pt")
        if self.expert == "ark_asr_3b":
            with self.processor_lock:
                return self.backend.processor.apply_chat_template(
                    [{"role": "user", "content": [
                        {"type": "audio", "array": piece},
                        {"type": "text", "text": "Transcribe the audio into text."}]}],
                    add_generation_prompt=True, return_tensors="pt", sampling_rate=16000,
                    audio_padding="longest", text_kwargs={"padding": "longest"}, audio_max_length=480000)
        if self.expert == "hojo_asr_v1":
            feat = self.model.feat_extractor(
                piece, sampling_rate=16000, return_tensors="pt", padding=False
            ).input_features[0].transpose(0, 1)
            return feat
        return piece

    def generate(self, items):
        if not items:
            return []
        if self.expert == "canary_qwen_2_5b":
            import canary_gen
            ids = canary_gen.decode(self.model, items, self.max_new_tokens)
            texts = [canary_gen.text(self.model, row) for row in ids]
        elif self.expert == "hojo_asr_v1":
            texts = self._hojo(items)
        elif self.expert == "parakeet_tdt_0_6b_v2":
            result = self.model.transcribe(audio=items, batch_size=len(items), return_hypotheses=True,
                                           num_workers=0, verbose=False)
            hyps = result[0] if isinstance(result, tuple) else result
            texts = [getattr(hyp, "text", hyp) for hyp in hyps]
        else:
            texts = self._hf(items)
        return _texts(texts, len(items))

    def _hojo(self, features):
        import torch
        from hojo_asr.dataset import padding_for_batch
        from hojo_asr.utils import prepare_sample

        # HOJO_ASR.infer applies the longest item's token cap to all examples.
        # Equal-cap grouping preserves the single-example generation budget.
        groups = defaultdict(list)
        for i, feat in enumerate(features):
            groups[_hojo_cap(self.model, feat.shape[0])].append(i)
        texts = [None] * len(features)
        with torch.no_grad(), self.model.autocast_context():
            for indices in groups.values():
                examples = [{"key": str(i), "feat": features[i]} for i in indices]
                batch = prepare_sample(padding_for_batch(examples), cuda_enabled=True, device=self.model.device)
                # For a singleton keep the exact SDK call. For mixed lengths
                # move decoder prompt padding left so the first generated token
                # is conditioned on the final speech embedding of each item.
                ctx = _hojo_left_padding(self.model.decoder_model) if len(indices) > 1 else nullcontext()
                with ctx:
                    result = _texts(self.model.infer(batch, self.model.config.generate), len(indices))
                for i, text in zip(batch["original_index"], result):
                    texts[indices[i]] = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
        return texts

    def _hf(self, items):
        import torch

        processor = self.backend.processor
        is_ark = self.expert == "ark_asr_3b"
        features = "audios" if is_ark else "input_features"
        keys = {"input_ids", "attention_mask", features}
        if not is_ark:
            keys.add("input_features_mask")
        for item in items:
            if set(item) != keys:
                raise ValueError(f"{self.expert}: unexpected processor fields {set(item)}")

        pad = processor.tokenizer.pad_token_id
        if pad is None:
            pad = processor.tokenizer.eos_token_id
        if len(items) == 1:
            inputs = dict(items[0])
        else:
            pads = {"input_ids": pad, "attention_mask": 0, features: 0.0}
            if not is_ark:
                pads.update(input_features=getattr(processor.feature_extractor, "padding_value", 0.0),
                            input_features_mask=0)
            inputs = {key: _pad([item[key] for item in items], value,
                                left=key in ("input_ids", "attention_mask")) for key, value in pads.items()}
        inputs = {key: tensor.to(device="cuda", dtype=torch.bfloat16 if key == features else tensor.dtype)
                  for key, tensor in inputs.items()}
        if self.sdpa_backend == "auto":
            attention = nullcontext()
        else:
            choice = {"math": "MATH", "flash": "FLASH_ATTENTION", "efficient": "EFFICIENT_ATTENTION"}[self.sdpa_backend]
            attention = torch.nn.attention.sdpa_kernel(getattr(torch.nn.attention.SDPBackend, choice))
        lengths = [item[features].shape[-1] for item in items]
        hook = _ark_lengths(self.model, lengths) if is_ark else nullcontext()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), attention, hook:
            result = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens)
        ids = getattr(result, "sequences", result)[:, inputs["input_ids"].shape[1]:].tolist()
        if is_ark:
            with self.processor_lock:
                return processor.batch_decode(ids, skip_special_tokens=True)
        eos = self.model.generation_config.eos_token_id
        eos_set = {eos} if isinstance(eos, int) else set(eos or [])
        # Keep the first EOS and drop padding. The Qwen tokenizer accepts a
        # list of token lists, and returns one transcription per input sequence.
        rows = [row[:next((i + 1 for i, token in enumerate(row) if token in eos_set), len(row))]
                for row in ids]
        with self.processor_lock:
            return processor.decode(rows, return_format="transcription_only")
