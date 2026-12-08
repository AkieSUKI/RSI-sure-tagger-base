"""Streaming acoustic feature extraction for the RSI first version.

The feature contract intentionally excludes ASR text, reference text and all
recognition-derived values. It is small enough to run from a JSONL.gz stream
and deterministic across the sampling and assignment passes.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, Mapping, List, Tuple


NUMERIC_PATHS: Tuple[Tuple[str, str], ...] = (
    ("duration_sec", "spatial"),
    ("silence_ratio", "quality"),
    ("speech_duration_sec", "spatial"),
    ("silence_segment_count", "spatial"),
    ("silence_total_sec", "spatial"),
    ("snr_db", "quality"),
    ("dnsmos_sig", "quality"),
    ("dnsmos_bak", "quality"),
    ("dnsmos_ovrl", "quality"),
    ("dnsmos_p808", "quality"),
    ("clipping_ratio", "quality"),
    ("rms_amplitude", "quality"),
    ("peak_amplitude", "quality"),
    ("c50_db", "spatial"),
    ("rt60_sec", "spatial"),
)
BINARY_PATHS: Tuple[Tuple[str, str], ...] = (("music_present", "content"),)
SET_PATHS: Tuple[Tuple[str, str], ...] = (
    ("speech_music_events", "content"),
    ("external_noise_type", "content"),
)
AXES = ("content", "interaction", "quality", "spatial")


def _num(x: Any) -> float | None:
    if isinstance(x, bool):
        return None
    try:
        y = float(x)
    except (TypeError, ValueError):
        return None
    return y if math.isfinite(y) else None


def _tags(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("tags")
    return value if isinstance(value, Mapping) else {}


def extract_raw(row: Mapping[str, Any]) -> Dict[str, Any]:
    tags = _tags(row)
    basic = tags.get("basic_acoustic") if isinstance(tags.get("basic_acoustic"), Mapping) else {}
    quality = tags.get("audio_quality") if isinstance(tags.get("audio_quality"), Mapping) else {}
    room = tags.get("room_acoustic") if isinstance(tags.get("room_acoustic"), Mapping) else {}
    scene = tags.get("sound_field_scene") if isinstance(tags.get("sound_field_scene"), Mapping) else {}
    silence = basic.get("silence_segments")
    if isinstance(silence, list):
        segs = [s for s in silence if isinstance(s, Mapping)]
        total = sum(max(0.0, (_num(s.get("end_sec")) or 0.0) - (_num(s.get("start_sec")) or 0.0)) for s in segs)
        seg_count: float | None = float(len(segs))
        silence_total: float | None = total
    else:
        seg_count = None
        silence_total = None
    return {
        "duration_sec": _num(row.get("duration_sec")) or _num(basic.get("duration_sec")),
        "silence_ratio": _num(basic.get("silence_ratio")),
        "speech_duration_sec": _num(basic.get("speech_duration_sec")),
        "silence_segment_count": seg_count,
        "silence_total_sec": silence_total,
        "snr_db": _num(quality.get("snr_db")),
        "dnsmos_sig": _num(quality.get("dnsmos_sig")),
        "dnsmos_bak": _num(quality.get("dnsmos_bak")),
        "dnsmos_ovrl": _num(quality.get("dnsmos_ovrl")),
        "dnsmos_p808": _num(quality.get("dnsmos_p808")),
        "clipping_ratio": _num(quality.get("clipping_ratio")),
        "rms_amplitude": _num(quality.get("rms_amplitude")),
        "peak_amplitude": _num(quality.get("peak_amplitude")),
        "c50_db": _num(room.get("c50_db")),
        "rt60_sec": _num(room.get("rt60_sec")),
        "music_present": bool(scene.get("music_present")) if isinstance(scene.get("music_present"), bool) else None,
        "speech_music_events": tuple(sorted(str(x) for x in (scene.get("speech_music_events") or []) if x is not None)) if isinstance(scene.get("speech_music_events"), list) else tuple(),
        "external_noise_type": tuple(sorted(str(x) for x in (scene.get("external_noise_type") or []) if x is not None)) if isinstance(scene.get("external_noise_type"), list) else tuple(),
    }


def update_vocab(vocab: Dict[str, int], raw: Mapping[str, Any]) -> None:
    for path, _axis in SET_PATHS:
        for value in raw.get(path, ()):
            vocab.setdefault(f"{path}={value}", len(vocab))


def _hash_feature(name: str, buckets: int = 32) -> int:
    return int.from_bytes(hashlib.blake2b(name.encode("utf-8"), digest_size=4).digest(), "little") % buckets


def vectorize(raw: Mapping[str, Any], centers: Mapping[str, float], spreads: Mapping[str, float], vocab: Mapping[str, int], hash_buckets: int = 32) -> List[float]:
    out: List[float] = []
    for path, _axis in NUMERIC_PATHS:
        value = raw.get(path)
        if value is None or spreads.get(path, 0.0) <= 1e-8:
            out.append(0.0)
        else:
            out.append(max(-6.0, min(6.0, (float(value) - centers[path]) / spreads[path])))
        out.append(1.0 if value is None else 0.0)
    for path, _axis in BINARY_PATHS:
        value = raw.get(path)
        out.extend([0.0 if value is None else float(value), 1.0 if value is None else 0.0])
    set_base = len(out)
    out.extend([0.0] * (len(SET_PATHS) * hash_buckets))
    for set_index, (path, _axis) in enumerate(SET_PATHS):
        for value in raw.get(path, ()):
            bucket = _hash_feature(f"{path}={value}", hash_buckets)
            out[set_base + set_index * hash_buckets + bucket] += 1.0
    return out


def source_audio(row: Mapping[str, Any]) -> str | None:
    source = row.get("source") if isinstance(row.get("source"), Mapping) else {}
    audio_source = row.get("audio_source") if isinstance(row.get("audio_source"), Mapping) else {}
    for key in ("audio_path", "path", "source_path"):
        value = source.get(key) or audio_source.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def row_id(row: Mapping[str, Any]) -> str:
    return str(row.get("sample_id") or row.get("key") or row.get("audio_sha256") or "")
