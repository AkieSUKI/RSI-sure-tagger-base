"""Streaming RSI manifest identity/provenance utilities (stdlib only).

No function in this module changes an audio segment or reads labels as a
training target. Audio spans are on the already decoded 16 kHz timeline.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Iterator

FAMILIES = ('ami', 'earnings22', 'gigaspeech', 'librispeech', 'spgispeech', 'voxpopuli')
GT_KEYS = frozenset(('text', 'reference', 'transcript', 'transcription', 'gt', 'label', 'rover_proxy', 'rover_transcript', 'original_text'))
HASH_KEYS = ('pcm_float32_sha256', 'pcm_sha256', 'pcm16_sha256', 'verified_pcm16_sha256')


def canonical(value: Any) -> str:
    result = str(value or '')
    return result[len('/aistor'):] if result.startswith('/aistor/') else result


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def iter_rows(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f'{path}:{number}: JSON row must be an object')
                yield row


def json_line(row: Any) -> str:
    return json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n'


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def family_of(row: dict[str, Any]) -> str:
    names = ' '.join(str(row.get(k) or '') for k in ('family', 'dataset', 'sample_id', 'id', 'uttid')).lower()
    for family in FAMILIES:
        if family in names:
            return family
    return str(row.get('family') or row.get('dataset') or 'unknown')


def train_split(value: Any) -> bool:
    value = str(value or '').strip().lower()
    # These are the actual supervised receipt's official split forms. Reject
    # arbitrary strings merely containing 'train', e.g. 'train+test'.
    return value in {'train', 'training', 'ihm/train', 'en/train', 'l/train',
                     'train-clean-100', 'train-clean-360', 'train-other-500',
                     'train-xl', 'train-l', 'train-m', 'train-s', 'train-xs',
                     'train (split_resampled recording ids)'} or bool(re.fullmatch(r'(?:xl|l|m|s|xs)/train', value))


def source_paths(row: dict[str, Any]) -> set[str]:
    source = row.get('source') if isinstance(row.get('source'), dict) else {}
    other = row.get('audio_source') if isinstance(row.get('audio_source'), dict) else {}
    values = [row.get(k) for k in ('raw_path', 'source_audio', 'audio', 'audio_path', 'ark_path')]
    values += [source.get(k) for k in ('audio_path', 'path')]
    values += [other.get('source_path')]
    if isinstance(row.get('source'), str):
        values.append(row['source'])
    return {canonical(v) for v in values if isinstance(v, str) and v}


def sample_ids(row: dict[str, Any]) -> set[str]:
    source = row.get('source') if isinstance(row.get('source'), dict) else {}
    ids = {str(row[k]) for k in ('sample_id', 'id') if row.get(k)}
    ids.update(str(source[k]) for k in ('sample_id', 'segment_id') if source.get(k))
    ids.update(value.removeprefix('rover__') for value in list(ids))
    if row.get('uttid'):
        ids.add(f'{family_of(row)}|uttid|{row["uttid"]}')
    return ids


def groups(row: dict[str, Any]) -> set[str]:
    family = family_of(row)
    source = row.get('source') if isinstance(row.get('source'), dict) else {}
    metadata = row.get('source_metadata') if isinstance(row.get('source_metadata'), dict) else {}
    result = {str(value) for value in row.get('groups', []) if value}
    if row.get('group'):
        # Historical manifests sometimes insert 'chapter|' in LibriSpeech.
        value = canonical(row['group']).replace('librispeech|chapter|', 'librispeech|')
        result.add(value)
    for data in (row, source, metadata):
        for key in ('parent_id', 'recording_id', 'session', 'session_id', 'chapter', 'chapter_id'):
            if data.get(key):
                result.add(f'{family}|{key}|{data[key]}')
    hints = ' '.join(sorted(sample_ids(row) | source_paths(row)) + [str(row.get('uttid') or '')])
    if family == 'librispeech':
        match = re.search(r'(?<!\d)(\d+)[-_](\d+)[-_](\d+)(?!\d)', hints)
        if match:
            result.add(f'librispeech|{match[1]}-{match[2]}')
    elif family == 'ami':
        match = re.search(r'(?<![A-Z])([A-Z]{2}\d{4}[a-z])', hints)
        if match:
            result.add(f'ami|meeting|{match[1]}')
    elif family == 'earnings22':
        match = re.search(r'(?:Earnings22__|/)(\d{5,})(?:__|\.wav)', hints, re.I)
        if match:
            result.add(f'earnings22|recording|{match[1]}')
        for key in ('recording_id', 'parent_id', 'source_id'):
            value = row.get(key) or metadata.get(key)
            if value and str(value).isdigit():
                result.add(f'earnings22|recording|{value}')
    elif family == 'voxpopuli':
        # Delivered IDs include a language token before the segment suffix,
        # e.g. 20181210-0900-PLENARY-en_... .
        match = re.search(r'(\d{8}-\d{4}-[A-Za-z]+(?:-[A-Za-z]+)?)', hints)
        if match:
            result.add(f'voxpopuli|session|{match[1]}')
    elif family == 'spgispeech':
        # The flattened leaderboard ID uses hash/index with a slash; source
        # paths use hash_index.  Accept both forms.
        match = re.search(r'([0-9a-f]{32})(?:[_/])\d+(?:\.wav)?', hints, re.I)
        if match:
            result.add(f'spgispeech|recording|{match[1].lower()}')
    elif family == 'gigaspeech':
        # OpenASR uses both AUD... and POD/YOU... recording prefixes.
        # Keep the recording prefix while ignoring the utterance number.
        match = re.search(r'([A-Z]+\d+)_S\d+', hints)
        if match:
            result.add(f'gigaspeech|recording|{match[1]}')
    elif family.startswith('monsoon'):
        # Monsoon IDs are <recording>_<segment...>; the first two numeric
        # components identify the source recording in the delivered manifest.
        match = re.search(r'(?<!\d)(\d{8}_\d+)_', hints)
        if match:
            result.add(f'monsoon|recording|{match[1]}')
    elif family.startswith('urgent'):
        match = re.search(r'(fileid_\d+)', hints, re.I)
        if match:
            result.add(f'urgent|recording|{match[1].lower()}')
    # If identity cannot be derived from an official sample name, require
    # explicit source metadata instead of treating an ARK shard as a recording.
    return result


def identity_keys(row: dict[str, Any], include_groups: bool = True) -> Iterator[tuple[str, str]]:
    for value in sorted(sample_ids(row)):
        yield 'sample_id', value
    for value in sorted(source_paths(row)):
        # ARK keys retain byte offsets: a container is not a recording.
        yield 'raw_path', value
    for data in (row, row.get('source') if isinstance(row.get('source'), dict) else {}):
        for key in HASH_KEYS:
            if data.get(key):
                # Equal digests are conservatively excluded even when the
                # upstream field uses an ambiguous historical PCM name.
                yield 'pcm', str(data[key])
    if include_groups:
        for value in sorted(groups(row)):
            yield 'group', value


class IdentityIndex:
    """Disk-backed overlap index; bounded RAM for a ten-million-row pool."""
    def __init__(self, path: Path, commit_interval: int = 10000):
        self.commit_interval = commit_interval
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA cache_size=-32768')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS banned(kind TEXT, key BLOB, origin TEXT, PRIMARY KEY(kind,key)) WITHOUT ROWID')
        self.db.execute('CREATE TABLE IF NOT EXISTS seen(kind TEXT, key BLOB, PRIMARY KEY(kind,key)) WITHOUT ROWID')
        self.count = 0
        self.seen_cache = None
        self.pending_seen = []
        self.db.execute('CREATE TABLE IF NOT EXISTS seen_batches(kind TEXT NOT NULL, keys BLOB NOT NULL)')
        if self.db.execute('SELECT 1 FROM seen_batches LIMIT 1').fetchone():
            try:
                self.enable_seen_cache()
            except BaseException:
                self.db.close()
                raise

    @staticmethod
    def key(value: str) -> bytes:
        return hashlib.sha256(value.encode()).digest()

    def add_manifest(self, path: Path, origin: str, include_groups: bool = True) -> int:
        count = 0
        for row in iter_rows(path):
            self.db.executemany('INSERT OR IGNORE INTO banned VALUES(?,?,?)',
                                [(kind, self.key(value), origin) for kind, value in identity_keys(row, include_groups)])
            count += 1
            if count % 10000 == 0:
                self.db.commit()
        self.db.commit()
        return count

    def overlap(self, row: dict[str, Any]) -> tuple[str, str] | None:
        for kind, value in identity_keys(row):
            hit = self.db.execute('SELECT origin FROM banned WHERE kind=? AND key=?', (kind, self.key(value))).fetchone()
            if hit:
                return kind, hit[0]
        return None

    def remember(self, row: dict[str, Any]) -> str | None:
        keys = [('sample_id', str(row['sample_id']))]
        # A candidate's unique audio segment includes crop offsets; adjacent
        # segments of a training recording remain valid candidates.
        keys.append(('segment', json.dumps([sorted(source_paths(row)), row.get('start_sample_16k'), row.get('end_sample_16k')], separators=(',', ':'))))
        keys += [('pcm', str(row[key])) for key in HASH_KEYS if row.get(key)]
        return self.remember_keys([(kind, self.key(value)) for kind, value in keys])

    def enable_seen_cache(self):
        """Cache exact identities from legacy rows and committed batches."""
        if self.seen_cache is not None:
            return
        self.seen_cache = {}
        for kind, key in self.db.execute('SELECT kind,key FROM seen'):
            self.seen_cache.setdefault(kind, set()).add(key)
        for kind, payload in self.db.execute('SELECT kind,keys FROM seen_batches'):
            if len(payload) % 32:
                raise ValueError('invalid checkpoint identity batch')
            self.seen_cache.setdefault(kind, set()).update(payload[i:i+32] for i in range(0, len(payload), 32))

    def remember_keys(self, keys):
        """Preserve serial first-wins deduplication for prehashed worker rows."""
        if self.seen_cache is None:
            for kind, key in keys:
                if self.db.execute('SELECT 1 FROM seen WHERE kind=? AND key=?', (kind, key)).fetchone():
                    return kind
            self.db.executemany('INSERT INTO seen VALUES(?,?)', set(keys))
        else:
            for kind, key in keys:
                if key in self.seen_cache.get(kind, ()):
                    return kind
            # Rejecting a row must not reserve any of its other identities.
            unique = set(keys)
            for kind, key in unique:
                self.seen_cache.setdefault(kind, set()).add(key)
            self.pending_seen.extend(unique)
            if len(self.pending_seen) >= 10000:
                self.flush_seen()
        self.count += 1
        if self.commit_interval and self.count % self.commit_interval == 0:
            self.flush_seen()
            self.db.commit()
        return None

    def flush_seen(self):
        """Write pending keys inside the caller's current shard transaction."""
        if self.pending_seen:
            # Exact membership is already checked in seen_cache. Persist the
            # accepted hashes in sequential batches within the same shard
            # transaction instead of maintaining a second random-write index.
            batches = {}
            for kind, key in self.pending_seen:
                if len(key) != 32:
                    raise ValueError('identity key must be a SHA-256 digest')
                batches.setdefault(kind, bytearray()).extend(key)
            self.db.executemany('INSERT INTO seen_batches VALUES(?,?)',
                                [(kind, bytes(payload)) for kind, payload in batches.items()])
            self.pending_seen.clear()

    def close(self) -> None:
        self.flush_seen()
        self.db.commit()
        self.db.close()


def operational_candidate(row: dict[str, Any], source: Path, source_hash: str, receipt_hash: str, number: int) -> dict[str, Any]:
    """Construct a GT-free manifest with an explicit audio segment contract."""
    sid = str(row.get('sample_id') or row.get('id') or '')
    if not sid:
        raise ValueError('missing sample_id/id')
    family = family_of(row)
    if family not in FAMILIES:
        raise ValueError(f'unsupported official family {family}')
    if not train_split(row.get('split')):
        raise ValueError(f'not an official train split: {row.get("split")}')
    path = row.get('source_audio') or row.get('audio') or row.get('audio_path')
    if not isinstance(path, str) or not path:
        raise ValueError('missing source_audio/audio locator')
    path = canonical(path)
    container = canonical(row.get('audio_container') or path)
    offset = row.get('audio_byte_offset')
    m = re.match(r'^(.*\.ark):(\d+)$', path)
    if m:
        if offset is not None and int(offset) != int(m[2]):
            raise ValueError('ARK locator and byte offset disagree')
        container, offset = m[1], int(m[2])
    if offset is not None:
        offset = int(offset)
        if offset < 0:
            raise ValueError('negative ARK byte offset')
        path = f'{container}:{offset}'
    start = int(row.get('start_sample_16k', row.get('start', 0)))
    end = row.get('end_sample_16k', row.get('end'))
    duration = float(row.get('duration_sec') or 0)
    if end is None:
        raise ValueError('missing end_sample_16k; audio crop cannot be inferred')
    end = int(end)
    if start < 0 or end <= start or not math.isfinite(duration) or abs((end-start)/16000-duration) > .025:
        raise ValueError('invalid or inconsistent 16 kHz audio span')
    if int(row.get('sample_rate') or 16000) != 16000:
        raise ValueError('source span is not on a 16 kHz decoded timeline')
    if not row.get('preprocessing_id') or not row.get('channel_policy'):
        raise ValueError('missing preprocessing/channel identity')
    if not any(row.get(key) for key in HASH_KEYS):
        raise ValueError('missing PCM identity')
    item = {key: row[key] for key in ('dataset', 'source_id', 'parent_id', 'speaker_id', 'session', 'session_id', 'chapter', 'chapter_id', 'recording_id', *HASH_KEYS, 'preprocessing_id', 'channel_policy') if key in row}
    # Keep optional links to an acoustic-tag shard when the official source
    # row already carries them.  The OpenASR supervised receipt does not
    # require these fields, but build_openasr_reference can use them to join
    # the frozen sure-tagger tags without re-reading a separate index.
    for key in ('merged_shard', 'merged_line'):
        if key in row:
            item[key] = row[key]
    # Acoustic tags are label-free and may be supplied by a receipt-bound
    # preprocessing stage.  Preserve them so the reference builder does not
    # need an out-of-band join in that case.
    if isinstance(row.get('tags'), dict):
        item['tags'] = row['tags']
    item.update({
        'sample_id': sid, 'family': family, 'split': 'train', 'official_split': str(row['split']),
        'audio': path, 'source_audio': path, 'audio_container': container,
        'audio_byte_offset': offset, 'audio_format': 'kaldi_ark' if offset is not None else 'file',
        'start_sample_16k': start, 'end_sample_16k': end, 'sample_rate': 16000,
        'duration_sec': duration, 'audio_contract': 'decode_using_preprocessing_id_then_crop_16k_timeline',
        'source_manifest': canonical(source), 'source_manifest_sha256': source_hash,
        'source_receipt_sha256': receipt_hash, 'source_revision': f'sha256:{receipt_hash}',
        'source_record_index': number, 'train_target_type': 'not_yet_labeled',
        'groups': sorted(groups(row)),
        # Preserve the immutable source position so the acoustic-tag adapter
        # can join the GT-free candidate back to the corresponding sure-tagger
        # row without copying recognition text into the operational manifest.
        'merged_shard': canonical(source),
        'merged_line': number,
    })
    # Existing acoustic artifacts, if available, are copied only through a
    # whitelist. Absence is recorded by the builder, never filled with zeros.
    for key in ('cluster', 'distances', 'support', 'margin', 'embedding', 'audio_embedding', 'embedding_model_sha256', 'feature_contract_sha256'):
        if key in row:
            item[key] = row[key]
    return item
