"""Bind selected training cuts to the original supervised source, never to RSI labels."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import re

FIELDS = ("dataset", "family", "pcm_float32_sha256", "start_sample_16k", "end_sample_16k",
          "audio_format", "audio_byte_offset", "duration_sec", "sample_rate", "channel_policy",
          "preprocessing_id", "source_audio", "audio_container")


def train_split(split):
    """Mirror pipeline/rsi_data.py locally so the validator hash covers the split policy."""
    value = str(split or '').strip().lower()
    return value in {'train', 'training', 'ihm/train', 'en/train', 'l/train',
                     'train-clean-100', 'train-clean-360', 'train-other-500',
                     'train-xl', 'train-l', 'train-m', 'train-s', 'train-xs',
                     'train (split_resampled recording ids)'} or bool(re.fullmatch(r'(?:xl|l|m|s|xs)/train', value))


def mounted(s):
    return s[7:] if isinstance(s, str) and s.startswith("/aistor/hpc_stor") else s


def _verify(row, ref, source_sha):
    sid = row["sample_id"]
    if row["source_manifest_sha256"] != source_sha:
        raise ValueError(f"official source digest mismatch: {sid}")
    if (ref["id"] != sid or row["split"] != "train" or not train_split(ref["split"])
            or (row.get("official_split") is not None and row["official_split"] != ref["split"])):
        raise ValueError(f"source split/ID mismatch: {sid}")
    for k in FIELDS:
        if k not in row or k not in ref or mounted(row[k]) != mounted(ref[k]):
            raise ValueError(f"supervised source {k} mismatch: {sid}")
    if mounted(row["audio"]) != mounted(ref["source_audio"]):
        raise ValueError(f"supervised source audio mismatch: {sid}")
    gt = ref["text"]
    if not isinstance(gt, str) or not gt.strip():
        raise ValueError(f"empty official training GT: {sid}")
    if hashlib.sha256(gt.encode()).hexdigest() != ref["text_sha256"]:
        raise ValueError(f"corrupt training GT: {sid}")
    if (("official_gt" in row and row["official_gt"] != gt)
            or ("official_gt_sha256" in row and row["official_gt_sha256"] != ref["text_sha256"])):
        raise ValueError(f"existing GT mismatches original source: {sid}")
    return dict(official_gt=gt, official_gt_sha256=ref["text_sha256"])


def _fetch(group):
    path, requests = group
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            sha.update(block)
    stop = max(requests)
    found = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        for i, raw in enumerate(f, 1):
            if i in requests:
                pos, row = requests[i]
                try:
                    found[pos] = _verify(row, json.loads(raw), sha.hexdigest())
                except (ValueError, KeyError, TypeError) as e:
                    found[pos] = dict(official_error=str(e))
            if i == stop:
                break
    for i, (pos, row) in requests.items():
        if pos not in found:
            found[pos] = dict(official_error=f"official source line missing: {row['sample_id']} at {i}")
    return found


def attach_official(rows, workers=8, *, quarantine=False):
    """Quarantine individual cut mismatches on request. I/O failures still stop the stage."""
    rows = list(rows)
    groups = defaultdict(dict)
    seen_ids = set()
    locators = {}
    checked = {}
    for pos, row in enumerate(rows):
        sid = row["sample_id"]
        if sid in seen_ids:
            raise ValueError(f"duplicate preselected sample ID: {sid}")
        seen_ids.add(sid)
        try:
            p, i = mounted(row["source_manifest"]), int(row["merged_line"])
            if not p or i <= 0 or mounted(row["merged_shard"]) != p:
                raise ValueError(f"invalid source locator: {sid}")
            key = (p, i)
            if key in locators:
                other = locators[key]
                checked[other] = dict(official_error=f"repeated source locator: {rows[other]['sample_id']}")
                groups[p].pop(i, None)
                raise ValueError(f"repeated source locator: {sid}")
            locators[key] = pos
            groups[p][i] = pos, row
        except (ValueError, KeyError, TypeError) as e:
            checked[pos] = dict(official_error=str(e))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for block in pool.map(_fetch, ((p, req) for p, req in groups.items() if req)):
            checked.update(block)
    bound = []
    for pos, row in enumerate(rows):
        fields = checked[pos]
        if "official_error" in fields and not quarantine:
            raise ValueError(fields["official_error"])
        bound.append(dict(row, **fields))
    return bound
