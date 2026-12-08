"""Exact-waveform acoustic feature contracts and frozen OpenASR assignments."""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path

from features import NUMERIC_PATHS, extract_raw, vectorize
from rsi_data import digest

MODELS = ('vad', 'brouhaha', 'dnsmos', 'aed', 'dass', 'recrir')
MODEL_FIELDS = {
    'vad': ('basic_acoustic.silence_segments', 'basic_acoustic.silence_ratio', 'basic_acoustic.speech_duration_sec'),
    'brouhaha': ('audio_quality.snr_db',),
    'dnsmos': ('audio_quality.dnsmos_sig', 'audio_quality.dnsmos_bak', 'audio_quality.dnsmos_ovrl', 'audio_quality.dnsmos_p808'),
    'aed': ('sound_field_scene.speech_music_events', 'sound_field_scene.music_present'),
    'dass': ('sound_field_scene.external_noise_type',),
    'recrir': ('room_acoustic.c50_db', 'room_acoustic.rt60_sec'),
}
CPU_FIELDS = ('audio_quality.clipping_ratio', 'audio_quality.rms_amplitude', 'audio_quality.peak_amplitude')


def field(tags, path):
    item = tags
    for key in path.split('.'):
        if not isinstance(item, dict) or key not in item:
            return None
        item = item[key]
    return item


def put(tags, path, value):
    parts = path.split('.')
    for key in parts[:-1]:
        tags = tags.setdefault(key, {})
    tags[parts[-1]] = copy.deepcopy(value)


def waveform_hash(row):
    """Only an exact decoded/cropped float32 hash permits cross-source reuse."""
    values = [row.get('pcm_float32_sha256')]
    for key in ('audio_source', 'source'):
        if isinstance(row.get(key), dict):
            values.append(row[key].get('pcm_float32_sha256'))
    hashes = {str(x).lower() for x in values if x}
    if len(hashes) != 1:
        return None
    value = next(iter(hashes))
    if len(value) != 64:
        return None
    try:
        bytes.fromhex(value)
    except ValueError:
        return None
    return value


def valid_field(path, value):
    if path.endswith(('silence_segments', 'speech_music_events', 'external_noise_type')):
        if not isinstance(value, list):
            return False
        if path.endswith('silence_segments'):
            return all(isinstance(v, dict) and isinstance(v.get('start_sec'), (float, int)) and
                       isinstance(v.get('end_sec'), (float, int)) and
                       math.isfinite(v['start_sec']) and math.isfinite(v['end_sec']) and
                       0 <= v['start_sec'] <= v['end_sec'] for v in value)
        return all(isinstance(v, str) for v in value)
    if path.endswith('music_present'):
        return isinstance(value, bool)
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def missing_models(tags, status):
    return [model for model in MODELS if status.get(model) not in ('ok', 'reused') or
            any(not valid_field(path, field(tags, path)) for path in MODEL_FIELDS[model])]


def compact_labels(row, added=None):
    """Keep acoustic evidence only; transcripts and recognition scores never enter."""
    tags = {}
    original = row.get('tags') or {}
    for path in (*CPU_FIELDS, *(p for paths in MODEL_FIELDS.values() for p in paths)):
        value = field(original, path)
        if valid_field(path, value):
            put(tags, path, value)
    status = {model: (row.get('model_status') or {}).get(model, 'missing') for model in MODELS}
    for model, result in (added or {}).items():
        if model not in MODELS or not result or result.get('status') not in ('ok', 'reused'):
            continue
        features = result.get('features') or {}
        # Partial or failed model outputs never masquerade as an empty list.
        if all(valid_field(path, features.get(path)) for path in MODEL_FIELDS[model]):
            for path in MODEL_FIELDS[model]:
                put(tags, path, features[path])
            status[model] = result['status']
    duration = row.get('duration_sec')
    if not isinstance(duration, (float, int)) or not math.isfinite(duration) or duration <= 0:
        raise ValueError('acoustic source has invalid duration')
    return dict(pcm_float32_sha256=waveform_hash(row), duration_sec=float(duration),
                tags=tags, model_status=status, missing_models=missing_models(tags, status),
                missing_cpu_fields=[p for p in CPU_FIELDS if not valid_field(p, field(tags, p))])


class FrozenMapper:
    def __init__(self, reference):
        import numpy as np
        self.np = np
        reference = Path(reference)
        self.contract_path = reference / 'cluster_contract.json'
        self.medoids_path = reference / 'medoids.jsonl'
        self.contract = json.loads(self.contract_path.read_text())
        c = self.contract
        if c['k'] != 12 or c['feature_vector_dim'] != 96 or c['hash_buckets'] != 32:
            raise ValueError('unrecognized frozen OpenASR feature contract')
        if c['feature_numeric_paths'] != [p for p, _ in NUMERIC_PATHS]:
            raise ValueError('numeric feature schema differs from frozen contract')
        rows = [json.loads(line) for line in self.medoids_path.read_text().splitlines() if line.strip()]
        if [r['cluster'] for r in rows] != list(range(12)):
            raise ValueError('frozen medoid order/coverage differs')
        self.medoids = np.asarray([r['vector'] for r in rows], dtype=np.float32)
        if self.medoids.shape != (12, 96) or not np.isfinite(self.medoids).all():
            raise ValueError('invalid frozen medoid vectors')
        self.binding = {'cluster_contract_sha256': digest(self.contract_path),
                        'medoids_sha256': digest(self.medoids_path),
                        'feature_code_sha256': digest(Path(__file__).with_name('features.py'))}

    def assign(self, candidate, acoustic):
        np = self.np
        checksum = waveform_hash(candidate)
        if checksum is None or acoustic.get('pcm_float32_sha256') != checksum:
            raise ValueError('candidate and acoustic evidence identify different decoded audio')
        if abs(candidate['duration_sec'] - acoustic['duration_sec']) > 0.001:
            raise ValueError('matched acoustic evidence has a different waveform duration')
        missing = missing_models(acoustic['tags'], acoustic['model_status'])
        missing_cpu = [p for p in CPU_FIELDS if not valid_field(p, field(acoustic['tags'], p))]
        if missing or missing_cpu:
            raise ValueError('acoustic evidence is incomplete: ' + ','.join(missing + missing_cpu))
        raw = extract_raw({'duration_sec': candidate['duration_sec'], 'tags': acoustic['tags']})
        vector = np.asarray(vectorize(raw, self.contract['centers'], self.contract['spreads'], {}), dtype=np.float32)
        distances = np.linalg.norm(self.medoids - vector, axis=1)
        order = np.argsort(distances)
        return {'sample_id': candidate['sample_id'], 'cluster': int(order[0]),
                'distances': [round(float(x), 6) for x in distances],
                'margin': round(float(distances[order[1]] - distances[order[0]]), 6),
                'support': round(float(1 / (1 + distances[order[0]])), 6),
                'pcm_float32_sha256': checksum}
