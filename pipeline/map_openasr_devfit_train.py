#!/usr/bin/env python3
"""Map the complete Train candidate pool using receipt-bound acoustic reuse."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sqlite3
import zlib
from pathlib import Path

from openasr_acoustic import FrozenMapper, waveform_hash
from rsi_data import digest


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train-manifest', type=Path, required=True)
    p.add_argument('--reference-dir', type=Path, required=True)
    p.add_argument('--reuse-index', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--preload-index', action='store_true',
                   help='sequentially load the acoustic index to avoid millions of random SQLite lookups')
    p.add_argument('--relevant-preload', action='store_true',
                   help='load this manifest shard first, then retain only matching evidence keys')
    args = p.parse_args()
    mapper = FrozenMapper(args.reference_dir)
    db = sqlite3.connect(args.reuse_index.resolve().as_uri() + '?mode=ro', uri=True)
    evidence_cache = None
    buffered_rows = None
    if args.relevant_preload:
        wanted = set()
        opener = gzip.open if args.train_manifest.suffix == '.gz' else open
        with opener(args.train_manifest, 'rt', encoding='utf-8') as source:
            for line in source:
                if line.strip():
                    checksum = waveform_hash(json.loads(line))
                    if checksum:
                        wanted.add(checksum)
        wanted.discard(None)
        evidence_cache = {}
        for key, value in db.execute('SELECT key, value FROM evidence'):
            key_bytes = bytes(key)
            if key_bytes.hex() in wanted:
                evidence_cache[key_bytes] = value
        print(json.dumps({'event': 'relevant_index_preload', 'candidate_hashes': len(wanted),
                          'evidence_rows': len(evidence_cache)}), flush=True)
    elif args.preload_index:
        evidence_cache = {}
        db.execute('PRAGMA cache_size=-1048576')
        for key, value in db.execute('SELECT key, value FROM evidence'):
            evidence_cache[bytes(key)] = value
            if len(evidence_cache) % 1000000 == 0:
                print(json.dumps({'event': 'acoustic_index_preload', 'rows': len(evidence_cache)}), flush=True)
    seen = set(); rows = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + '.tmp')
    opener = gzip.open if args.train_manifest.suffix == '.gz' else open
    try:
        source_iter = opener(args.train_manifest, 'rt', encoding='utf-8')
        with gzip.open(temp, 'wt', encoding='utf-8', compresslevel=1) as out:
            for line_no, raw_line in enumerate(source_iter, 1):
                line = raw_line
                if not line.strip():
                    continue
                row = json.loads(line); sid = str(row.get('sample_id') or row.get('id') or '')
                if not sid or sid in seen:
                    raise ValueError(f'missing/duplicate Train ID at line {line_no}: {sid}')
                seen.add(sid); checksum = waveform_hash(row)
                if checksum is None:
                    raise ValueError(f'Train row lacks exact pcm_float32_sha256: {sid}')
                raw_value = evidence_cache.get(bytes.fromhex(checksum)) if evidence_cache is not None else None
                value = (raw_value,) if raw_value is not None else db.execute('SELECT value FROM evidence WHERE key=?', (bytes.fromhex(checksum),)).fetchone()
                if value is None:
                    raise ValueError(f'missing complete acoustic reuse evidence: {sid}')
                acoustic = json.loads(zlib.decompress(value[0]))
                assignment = mapper.assign(row, acoustic)
                out.write(json.dumps(assignment, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
                rows += 1
                if rows % 250000 == 0:
                    print(json.dumps({'event': 'train_assignment_progress', 'rows': rows}), flush=True)
        temp.replace(args.output)
    finally:
        db.close(); temp.unlink(missing_ok=True)
    print(json.dumps({'rows': rows, 'output': str(args.output), 'sha256': digest(args.output),
                      'reference_contract_sha256': digest(args.reference_dir / 'cluster_contract.json'),
                      'mapper': mapper.binding}, ensure_ascii=False))


if __name__ == '__main__':
    main()
