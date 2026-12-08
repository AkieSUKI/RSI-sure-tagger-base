"""FireRed VAD/AED batches using the official PCM16 frontend and empty-frame rule.

The benchmark adapter reads FLOAT WAV samples as int16 without converting their
scale.  Its AED ratio also divides by zero for clips shorter than one analysis
window.  This local adapter preserves the upstream model and postprocessors,
normalizes audio through the official frontend, and explicitly audits clips
which have no analysis frames.  No waveform padding or fabricated model score
is used to turn such clips into model observations.
"""
from __future__ import annotations

import contextlib
import math
import threading


FRONTEND_POLICY = 'official_firered_pcm16_v1'
EMPTY_FRAME_POLICY = 'official_empty_frame_postprocess_v1'
_MASK_LOCK = threading.RLock()


def _prepare_audio(path):
    from tagger.tools.firered_audio import prepare_firered_audio
    return prepare_firered_audio(str(path), normalize_to_16k_mono_pcm=True)


def _predict_probabilities(runtime, features, aed):
    """Run positive-length features with the upstream mask at every DFSMN layer."""
    import torch
    from fireredvad.core import detect_model

    model = runtime.model if aed else runtime.vad_model
    device = next(model.parameters()).device
    if not features or any(len(feat) <= 0 for feat in features):
        raise ValueError('FireRed batch inference requires positive frame counts')
    if any(not torch.isfinite(feat).all().item() for feat in features):
        raise ValueError('FireRed frontend returned nonfinite features')
    lengths = torch.tensor([len(feat) for feat in features], device=device)
    batch = torch.nn.utils.rnn.pad_sequence(features, batch_first=True).to(device)
    # The pinned upstream mask has uint8 dtype. Modern torch requires bool.
    # Scope its replacement to this forward and restore it even on failure.
    with _MASK_LOCK:
        old_mask = detect_model.get_mask_from_lengths
        detect_model.get_mask_from_lengths = lambda ls: (
            torch.arange(int(ls.max()), device=ls.device)[None, :] >= ls[:, None]
        )
        try:
            with torch.no_grad():
                hidden, _ = model.dfsmn(batch, input_lengths=lengths)
                probs = torch.sigmoid(model.out(hidden)).cpu()
        finally:
            detect_model.get_mask_from_lengths = old_mask
    channels = len(runtime.IDX2EVENT) if aed else 1
    if tuple(probs.shape) != (len(features), max(map(len, features)), channels):
        raise ValueError('FireRed model returned an unexpected batch shape')
    if not torch.isfinite(probs).all().item():
        raise ValueError('FireRed model returned nonfinite probabilities')
    return [probs[i, :len(feat)].tolist() for i, feat in enumerate(features)]


def _postprocess(runtime, values, duration, aed):
    """Use upstream event segmentation, including its empty-frame convention."""
    channels = len(runtime.IDX2EVENT) if aed else 1
    for row in values:
        if len(row) != channels or any(
            not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1
            for p in row
        ):
            raise ValueError('FireRed model returned invalid event probabilities')
    if not aed:
        post = runtime.vad_postprocessor
        return post.decision_to_segment(post.process([row[0] for row in values]), duration)
    segments, ratios = {}, {}
    for index, event in runtime.IDX2EVENT.items():
        ps = [row[index] for row in values]
        post = runtime.event2postprocessor[event]
        segments[event] = post.decision_to_segment(post.process(ps), duration)
        threshold = getattr(runtime.config, event + '_threshold')
        # This is exactly FireRedAed.detect's postprocessing convention. It is
        # separately audited as 'no_analysis_frames', not a model prediction.
        ratios[event] = round(sum(p >= threshold for p in ps) / len(ps), 3) if ps else 0.0
    return {'dur': round(duration, 3), 'event2timestamps': segments, 'event2ratio': ratios}


def fire_batch(client, paths, aed=False, *, return_evidence=False):
    """Return ordered raw outputs, optionally paired with ordered audit evidence.

    ``fire_batch(..., return_evidence=True)`` returns ``(results, evidence)``.
    Each evidence row records ``frontend_policy``, ``analysis_frames``,
    ``duration_sec`` and ``execution``.  Zero-frame rows also declare
    ``empty_frame_policy`` and ``model_inference_performed=False``. These fields
    should be persisted beside the extraction result, so an absence of frames
    cannot silently look like a model-observed absence of speech/music.
    """
    if not paths:
        return ([], []) if return_evidence else []
    runtime = client._get_aed() if aed else client._get_vad()
    method = client.detect_audio_events if aed else client.detect_speech_segments
    results, evidence = [None] * len(paths), [None] * len(paths)
    normal, features = [], []
    with contextlib.ExitStack() as cleanups:
        for i, path in enumerate(paths):
            prepared, cleanup = _prepare_audio(path)
            if cleanup is not None:
                cleanups.callback(cleanup.cleanup)
            feat, duration = runtime.audio_feat.extract(str(prepared))
            duration = float(duration)
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError('FireRed frontend returned an invalid duration')
            count = len(feat)
            evidence[i] = {'frontend_policy': FRONTEND_POLICY,
                           'analysis_frames': count, 'duration_sec': duration,
                           'model_inference_performed': count > 0}
            if count == 0:
                results[i] = _postprocess(runtime, [], duration, aed)
                evidence[i].update(execution='no_analysis_frames',
                                   empty_frame_policy=EMPTY_FRAME_POLICY)
            elif count > runtime.config.chunk_max_frame:
                results[i] = method(str(prepared))
                evidence[i]['execution'] = 'upstream_singleton'
            else:
                normal.append(i)
                features.append(feat)
                evidence[i]['execution'] = 'masked_batch'
        if normal:
            values = _predict_probabilities(runtime, features, aed)
            if len(values) != len(normal):
                raise ValueError('FireRed batch lost output rows')
            for i, feat, probs in zip(normal, features, values):
                if len(probs) != len(feat):
                    raise ValueError('FireRed batch lost analysis frames')
                results[i] = _postprocess(runtime, probs, evidence[i]['duration_sec'], aed)
    return (results, evidence) if return_evidence else results
