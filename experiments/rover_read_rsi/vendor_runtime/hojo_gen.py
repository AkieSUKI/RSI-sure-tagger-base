"""Hojo-ASR-V1 loading and batched decoding for the pipeline (hojo_asr 0.1.3 SDK, runtime/hojo).

Decoding is the SDK's own HOJO_ASR.infer with the model's config.yaml generate settings (beam 4, repetition_penalty
2.0, max_new_tokens 200 capped at 2x speech frames + 10) under the SDK's float16 autocast. The only change from
HOJO_ASR.run_infer is the input: features come from the model's WhisperFeatureExtractor (padding=False) on the
pipe_audio float32 waveform instead of a WAV file/bytes round trip; batches are built by the SDK's padding_for_batch
(sorted by length, zero-padded) and results returned in input order.
"""
BATCHING_ID = 'hojo_sdk_padding_for_batch_v1'


def load(path, device='cuda:0'):
    from hojo_asr import HOJO_ASR
    return HOJO_ASR.load_model(str(path), device=device)


def decode(model, waves):
    """list of 16 kHz float32 waveforms -> list of texts in input order (one SDK micro-batch)."""
    import torch
    from hojo_asr.dataset import padding_for_batch
    from hojo_asr.utils import prepare_sample
    samples = []
    for i, w in enumerate(waves):
        f = model.feat_extractor(w, sampling_rate=16000, return_tensors='pt', padding=False).input_features
        samples.append({'key': str(i), 'feat': f.squeeze(0).transpose(0, 1)})
    batch = prepare_sample(padding_for_batch(samples), cuda_enabled=True, device=model.device)
    with torch.no_grad(), model.autocast_context():
        texts = model.infer(batch, model.config.generate)
    out = [None] * len(waves)
    for j, t in enumerate(texts):
        out[batch['original_index'][j]] = t.replace('<|im_end|>', '').replace('<|endoftext|>', '').strip()
    return out


def token_cap(model, wave):
    """Token budget HOJO_ASR.infer gives a batch whose longest item is this waveform: min(max_new_tokens,
    2 x speech frames + 10), speech frames as in HOJO_ASR.encode_speech (the linear Conformer adapter keeps length)."""
    n = model.feat_extractor(wave, sampling_rate=16000, return_tensors='np', padding=False).input_features.shape[-1]
    sub = (n % 3000 - 1) // 2 + 1
    frames = ((sub - 1) // 2 + 1 - 1) // 2 + 1 + (n // 3000) * 375
    return max(min(int(model.config.generate.get('max_new_tokens', 200)), frames * 2 + 10), 10)


def n_tokens(model, text):
    return len(model.tokenizer(text, add_special_tokens=False).input_ids)
