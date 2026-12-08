#!/usr/bin/env python3
"""Recover missing train recording groups from the original corpus metadata.

The output is a sparse, sample-ID keyed sidecar. It never rewrites the frozen
candidate manifest or copies transcription fields. Completed candidate shard
byte ranges let this stage inspect the AMI/Earnings22 candidates without
rescanning the 17 GB pool; the recovered count must equal the full builder's
missing-group count, otherwise the stage refuses to certify completion.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import uuid

from rsi_data import canonical, digest, family_of, groups, iter_rows, json_line, source_paths

ROOT = Path(__file__).resolve().parents[1]
POOL = Path('/hpc_stor08/ds/aispeech/g001/store002/ds_pool')
DEFAULT_METADATA = {
    'ami': POOL / 'aispeech_phy_amicorpus/sample_files/v1.0.1/sample.jsonl',
    'earnings22': POOL / 'aispeech_phy_Earnings22/sample_files/v1.0.1/sample.jsonl',
}


def metadata_identity(family, row):
    """Use corpus-level recording names; an ARK container is never a group."""
    sid = str(row.get('sample_id') or '')
    path = canonical((row.get('attribute') or {}).get('path'))
    if not path or Path(path).suffix.lower() != '.wav':
        raise ValueError('original metadata must identify an individual WAV recording')
    if family == 'ami':
        match = re.fullmatch(r'amicorpus_AMI_([A-Z]{2}\d{4}[a-z]?)_H(\d+)', sid)
        if not match:
            raise ValueError(f'unrecognized official AMI recording ID: {sid}')
        recording, channel = match.group(1), int(match.group(2))
        if Path(path).name != f'{recording}.Headset-{channel}.wav':
            raise ValueError(f'AMI metadata path/recording mismatch: {sid}')
        group = f'ami|meeting|{recording}'
    elif family == 'earnings22':
        if not sid.startswith('Earnings22__'):
            raise ValueError(f'unrecognized official Earnings22 recording ID: {sid}')
        recording = sid.removeprefix('Earnings22__')
        if not recording or Path(path).stem != recording:
            raise ValueError(f'Earnings22 metadata path/recording mismatch: {sid}')
        # Non-numeric source IDs are real recording IDs too. Keep their exact
        # names, including MP3-A and complete named conference calls.
        group = f'earnings22|recording|{recording}'
    else:
        raise ValueError(f'unsupported group metadata family: {family}')
    return path, {'family': family, 'recording_id': recording, 'group': group,
                  'source_sample_id': sid}


def load_metadata(specifications):
    index, receipts = {}, []
    for family, path in sorted(specifications.items()):
        checksum = hashlib.sha256()
        count = 0
        with Path(path).open('rb') as stream:
            for number, line in enumerate(stream, 1):
                checksum.update(line)
                if not line.strip():
                    continue
                row = json.loads(line)
                key, identity = metadata_identity(family, row)
                identity.update(source_metadata=canonical(Path(path).resolve()),
                                source_metadata_line=number)
                if key in index and index[key] != identity:
                    raise ValueError(f'ambiguous original recording metadata: {key}')
                index[key] = identity
                count += 1
        receipts.append({'family': family, 'path': canonical(Path(path).resolve()),
                         'sha256': checksum.hexdigest(), 'recordings': count})
    for item in index.values():
        item['source_metadata_sha256'] = next(r['sha256'] for r in receipts
                                                if r['path'] == item['source_metadata'])
    return index, receipts


def complete_group(row, metadata):
    path = canonical(row.get('source_audio') or row.get('audio'))
    identity = metadata.get(path)
    if identity is None:
        raise ValueError(f'no authoritative recording metadata for {row.get("sample_id")}')
    if identity['family'] != family_of(row):
        raise ValueError('candidate family disagrees with source recording metadata')
    sid = str(row.get('sample_id') or '')
    delimiter = '_ann' if identity['family'] == 'ami' else '__ann'
    if identity['source_sample_id'] + delimiter not in sid:
        raise ValueError(f'candidate sample ID disagrees with recording metadata: {sid}')
    derived = set(groups(row))
    derived.add(identity['group'])
    item = {'sample_id': sid, 'family': identity['family'],
            'group': identity['group'], 'groups': sorted(derived),
            'recording_id': identity['recording_id'],
            'group_source': 'original_corpus_recording_metadata_v1',
            'source_audio': path,
            'source_manifest': row['source_manifest'],
            'source_manifest_sha256': row['source_manifest_sha256'],
            'source_record_index': row['source_record_index']}
    for field in ('source_metadata', 'source_metadata_line', 'source_metadata_sha256', 'source_sample_id'):
        item[field] = identity[field]
    return item


def holdout_groups(paths, metadata):
    held = collections.defaultdict(set)
    receipts = []
    recordings = {item['recording_id'] for item in metadata.values() if item['family'] == 'earnings22'}
    for path, origin in paths:
        checksum = hashlib.sha256()
        count = 0
        # All configured holdouts are plain JSONL in the production pipeline.
        # iter_rows also supports compressed manifests supplied explicitly.
        for row in iter_rows(path):
            derived = set(groups(row))
            for candidate_path in source_paths(row):
                if candidate_path in metadata:
                    derived.add(metadata[candidate_path]['group'])
            if family_of(row) == 'earnings22':
                # The test parent suffix explicitly denotes a trimmed version
                # of a named original recording; recognize it only if that
                # original is present in the authoritative recording registry.
                for field in ('parent_id', 'recording_id', 'source_id'):
                    value = str(row.get(field) or '')
                    base = value.removesuffix('_trimmed')
                    if base in recordings:
                        derived.add('earnings22|recording|' + base)
            for group in derived:
                held[group].add(origin)
            count += 1
        receipts.append({'path': canonical(path.resolve()), 'sha256': digest(path),
                         'origin': origin, 'rows': count})
    return held, receipts


def read_checkpoint(candidate, receipt_path, checkpoint):
    receipt = json.loads(receipt_path.read_text())
    connection = sqlite3.connect(checkpoint.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        binding = json.loads(connection.execute("SELECT value FROM checkpoint WHERE key='binding'").fetchone()[0])
        state = json.loads(connection.execute("SELECT value FROM checkpoint WHERE key='state'").fetchone()[0])
    finally:
        connection.close()
    if (state.get('phase') != 'complete' or state.get('report') != receipt
            or state['next_shard'] != len(binding['source_shards'])
            or len(state['chunks']) != len(binding['source_shards'])):
        raise ValueError('candidate checkpoint and completed receipt disagree')
    if (not receipt.get('full_pool') or receipt.get('sampling') is not None
            or canonical(candidate.resolve()) != receipt['output']
            or candidate.stat().st_size != state['chunks'][-1][0]['end']):
        raise ValueError('candidate path/size/full-pool contract mismatch')
    return receipt, binding, state


def candidate_ranges(candidate, binding, state, shard_prefixes, inspected):
    with candidate.open('rb') as stream:
        start = 0
        for source, chunk in zip(binding['source_shards'], state['chunks']):
            end = chunk[0]['end']
            if not any(Path(source['path']).name.startswith(prefix) for prefix in shard_prefixes):
                start = end
                continue
            stream.seek(start)
            checksum = hashlib.sha256()
            rows = 0
            while stream.tell() < end:
                line = stream.readline()
                if not line or stream.tell() > end:
                    raise ValueError('candidate checkpoint does not end on a complete JSONL row')
                checksum.update(line)
                row = json.loads(line)
                if (canonical(row.get('source_manifest')) != source['path']
                        or row.get('source_manifest_sha256') != source['sha256']):
                    raise ValueError('candidate range source-shard identity mismatch')
                rows += 1
                yield row
            if checksum.hexdigest() != chunk[0]['sha256']:
                raise ValueError('candidate range hash differs from completed checkpoint')
            inspected.append({'source_manifest': source['path'], 'start': start, 'end': end,
                              'sha256': checksum.hexdigest(), 'rows': rows})
            start = end


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f'refusing to replace differing metadata artifact: {path}')
    finally:
        temporary.unlink(missing_ok=True)


def build(args):
    from build_openasr_train_candidates import artifact_locks, prior_paths
    output = args.output.resolve()
    report_path = output.with_suffix(output.suffix + '.report.json')
    overlap_path = output.with_suffix(output.suffix + '.overlaps.jsonl')
    with artifact_locks([output.with_name(output.name + '.lock')]):
        receipt, binding, state = read_checkpoint(args.candidates, args.candidate_receipt, args.checkpoint)
        metadata, metadata_receipts = load_metadata({'ami': args.ami_metadata, 'earnings22': args.earnings_metadata})
        exclusions = [(args.test_manifest, 'test'), *[(p, 'test_metadata') for p in args.test_metadata],
                      *[(p, 'prior_train') for p in prior_paths(args.exclude_train)]]
        held, exclusion_receipts = holdout_groups(exclusions, metadata)
        rows, overlaps, inspected = [], [], []
        families = collections.Counter()
        seen = set()
        scanned = 0
        for row in candidate_ranges(args.candidates, binding, state,
                                    args.shard_prefix, inspected):
            scanned += 1
            if groups(row):
                continue
            item = complete_group(row, metadata)
            if item['sample_id'] in seen:
                raise ValueError('duplicate metadata sidecar sample ID')
            seen.add(item['sample_id'])
            families[item['family']] += 1
            rows.append(item)
            for group in groups(item):
                for origin in sorted(held.get(group, ())):
                    overlaps.append({'sample_id': item['sample_id'], 'group': group, 'origin': origin})
        expected = receipt['missing_artifacts']['semantic_group_rows']
        if len(rows) != expected:
            raise ValueError(f'recovered {len(rows)} missing groups, but full candidate receipt requires {expected}; inspect additional shard prefixes')
        for source in metadata_receipts + exclusion_receipts:
            if digest(Path(source['path'])) != source['sha256']:
                raise ValueError('group provenance or exclusion metadata changed during preparation')
        payload = ''.join(json_line(row) for row in rows).encode()
        report = {'status': 'train_group_metadata_complete' if not overlaps else 'train_group_overlap_found',
                  'sidecar_kind': 'sparse_sample_id_join_for_missing_groups',
                  'candidate_manifest': canonical(args.candidates.resolve()),
                  'candidate_manifest_sha256': receipt['output_sha256'],
                  'candidate_receipt_sha256': digest(args.candidate_receipt),
                  'candidate_rows': receipt['candidate_rows'],
                  'candidate_missing_group_rows_before': expected,
                  'candidate_missing_group_rows_after': expected - len(rows),
                  'sidecar_rows': len(rows), 'families': dict(families),
                  'recording_groups': len({row['group'] for row in rows}),
                  'inspected_candidate_rows': scanned, 'inspected_ranges': inspected,
                  'validation': 'each inspected candidate byte range hash matches the completed full-pool checkpoint; repaired count equals full-pool missing count',
                  'full_candidate_manifest_rehashed': False,
                  'metadata_sources': metadata_receipts, 'exclusions': exclusion_receipts,
                  'new_overlap_events': len(overlaps),
                  'new_overlap_samples': len({row['sample_id'] for row in overlaps}),
                  'overlap_output': canonical(overlap_path),
                  'gt_fields_copied': False, 'candidate_manifest_modified': False,
                  'output': canonical(output), 'output_sha256': hashlib.sha256(payload).hexdigest(),
                  'code_sha256': digest(Path(__file__)),
                  'ready_for_group_checks': not overlaps}
        publish(output, payload)
        publish(overlap_path, ''.join(json_line(row) for row in overlaps).encode())
        publish(report_path, (json.dumps(report, ensure_ascii=False, indent=2) + '\n').encode())
        print(json.dumps({key: report[key] for key in ('status', 'sidecar_rows', 'families', 'recording_groups',
                                                       'candidate_missing_group_rows_after', 'new_overlap_samples', 'output')}, ensure_ascii=False))
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run = ROOT / 'runs/openasr_rsi_v2'
    parser.add_argument('--candidates', type=Path, default=run / 'input/train_candidates.jsonl')
    parser.add_argument('--candidate-receipt', type=Path, default=run / 'input/train_candidates.jsonl.receipt.json')
    parser.add_argument('--checkpoint', type=Path, default=run / 'input/candidate-build-state/identity.sqlite3')
    parser.add_argument('--ami-metadata', type=Path, default=DEFAULT_METADATA['ami'])
    parser.add_argument('--earnings-metadata', type=Path, default=DEFAULT_METADATA['earnings22'])
    parser.add_argument('--test-manifest', type=Path, default=ROOT / 'runs/openasr_rsi_v1/data/test_all.jsonl')
    parser.add_argument('--test-metadata', type=Path, action='append', default=[run / 'input/test_metadata.jsonl'])
    parser.add_argument('--exclude-train', type=Path, action='append', default=[])
    parser.add_argument('--shard-prefix', action='append', default=['original_ami_', 'original_earnings22_'])
    parser.add_argument('--output', type=Path, default=run / 'input/train_metadata.jsonl')
    report = build(parser.parse_args())
    if report['new_overlap_samples']:
        raise SystemExit('new recording overlaps found; recorded without removing or relabeling candidates')


if __name__ == '__main__':
    main()
