#!/usr/bin/env python3
"""Validate and freeze new OpenASR views without rewriting the old v1 run.

Inputs are a byte-frozen official test manifest, the existing acoustic K=12
contract, and the GT-free operational full candidate pool produced by
build_openasr_train_candidates.py. The ten-million-row pool is checked in a
stream with a disk-backed identity index. Human Train annotation provenance
is never copied into the training run.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Iterable

from rsi_metadata import load_train_metadata, enrich_train
from rsi_data import (GT_KEYS, HASH_KEYS, IdentityIndex, atomic_json, canonical,
                      digest, groups, iter_rows, source_paths, train_split)

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_DATASETS = {
    'ami_cleaned', 'earnings22_cleaned_aa_chunked', 'gigaspeech_cleaned',
    'librispeech_test_clean', 'librispeech_test_other', 'monsoon_en_in',
    'spgispeech', 'urgent2024', 'voxpopuli_cleaned_aa',
}


def validate_test(rows: Iterable[dict], expected: int = 75443, expected_datasets: set[str] | None = None) -> dict:
    ids, audio, pcm = set(), set(), set()
    count = 0
    hours = 0.0
    datasets = collections.Counter()
    missing_groups = collections.Counter()
    for row in rows:
        sid = str(row.get('sample_id') or row.get('id') or '')
        if not sid or sid in ids:
            raise ValueError(f'missing/duplicate test sample ID: {sid}')
        ids.add(sid)
        ref = row.get('reference', row.get('text'))
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError(f'official test GT is missing: {sid}')
        if row.get('reference_type') in {'rover_transcript', 'proxy', 'rover_proxy'}:
            raise ValueError(f'proxy GT is not official test GT: {sid}')
        source_path = row.get('source') if isinstance(row.get('source'), str) else ''
        path = canonical(row.get('audio') or source_path)
        if not path or path in audio:
            raise ValueError(f'missing/duplicate test audio path: {sid}')
        audio.add(path)
        value = next((str(row[key]) for key in HASH_KEYS if row.get(key)), '')
        if not value or value in pcm:
            raise ValueError(f'missing/duplicate test PCM identity: {sid}')
        pcm.add(value)
        duration = float(row.get('duration_sec') or 0)
        if duration <= 0 or not math.isfinite(duration):
            raise ValueError(f'invalid test duration: {sid}')
        hours += duration / 3600
        dataset = str(row.get('dataset') or '')
        datasets[dataset] += 1
        missing_groups[dataset] += int(not groups(row))
        count += 1
    if expected and count != expected:
        raise ValueError(f'expected {expected} test rows, found {count}')
    required = EXPECTED_DATASETS if expected_datasets is None else expected_datasets
    if set(datasets) != required:
        raise ValueError(f'test dataset contract mismatch: expected={sorted(required)}, found={sorted(datasets)}')
    return {'rows': count, 'hours': hours, 'datasets': dict(datasets),
            'missing_recording_group_rows': dict(missing_groups)}


def validate_assignment(row: dict, assignment: dict, k: int) -> None:
    if str(assignment.get('sample_id')) != str(row.get('sample_id')):
        raise ValueError(f'cluster assignment row order/identity mismatch: {row.get("sample_id")}')
    distances = assignment.get('distances')
    if not isinstance(distances, list) or len(distances) != k:
        raise ValueError(f'{row["sample_id"]} lacks {k} frozen distances')
    if any(not math.isfinite(float(value)) or float(value) < 0 for value in distances):
        raise ValueError(f'invalid cluster distance: {row["sample_id"]}')
    cluster = int(assignment.get('cluster', -1))
    if not 0 <= cluster < k:
        raise ValueError(f'invalid cluster ID: {row["sample_id"]}')


def validate_train(path: Path, index: IdentityIndex, assignments: Path | None = None, k: int = 12, metadata: dict | None = None, embeddings: Path | None = None) -> dict:
    counts = collections.Counter()
    family = collections.Counter()
    clusters = collections.Counter()
    assignment_rows = iter(iter_rows(assignments)) if assignments else None
    metadata = metadata or {}
    matched_metadata = set()
    if embeddings:
        from rsi_embeddings import iter_embedding_rows
        embedding_rows = iter(iter_embedding_rows(embeddings))
    else:
        embedding_rows = None
    for row in iter_rows(path):
        sid = str(row.get('sample_id'))
        if sid in metadata: matched_metadata.add(sid)
        row = enrich_train(row, metadata)
        sid = row.get('sample_id')
        if not sid:
            raise ValueError('candidate sample_id missing')
        leaked = GT_KEYS.intersection(row)
        if leaked:
            raise ValueError(f'operational Train contains GT/labels: {sid}: {sorted(leaked)}')
        if not train_split(row.get('split')):
            raise ValueError(f'candidate is not split=train: {sid}')
        for field in ('source_manifest', 'source_manifest_sha256', 'source_receipt_sha256', 'source_revision',
                      'audio_contract', 'channel_policy', 'preprocessing_id'):
            if not row.get(field):
                raise ValueError(f'{sid} lacks {field}')
        if row['source_revision'] != 'sha256:' + row['source_receipt_sha256']:
            raise ValueError(f'{sid} source revision must bind the actual local source receipt')
        if not source_paths(row) or not any(row.get(key) for key in HASH_KEYS):
            raise ValueError(f'{sid} lacks audio/PCM identity')
        start, end = int(row.get('start_sample_16k', -1)), int(row.get('end_sample_16k', -1))
        duration = float(row.get('duration_sec') or 0)
        if start < 0 or end <= start or not math.isfinite(duration) or abs((end-start)/16000-duration) > .025:
            raise ValueError(f'{sid} audio span is invalid')
        overlap = index.overlap(row)
        if overlap:
            raise ValueError(f'{sid} overlaps {overlap[1]} via {overlap[0]}')
        duplicate = index.remember(row)
        if duplicate:
            raise ValueError(f'duplicate candidate {duplicate}: {sid}')
        if assignment_rows is not None:
            assignment = next(assignment_rows, None)
            if assignment is None:
                raise ValueError('candidate assignments end before the full candidate pool')
            validate_assignment(row, assignment, k)
            clusters[int(assignment['cluster'])] += 1
        elif 'cluster' in row and 'distances' in row:
            validate_assignment(row, row, k)
            clusters[int(row['cluster'])] += 1
        else:
            counts['missing_cluster_assignment_rows'] += 1
        if embedding_rows is not None:
            embedding = next(embedding_rows, None)
            if embedding is None or embedding.get('sample_id') != row['sample_id']:
                raise ValueError('candidate embeddings end early or IDs/order differ')
        else:
            counts['missing_audio_embedding_rows'] += int('embedding' not in row and 'audio_embedding' not in row)
        counts['missing_recording_group_rows'] += int(not groups(row))
        counts['rows'] += 1
        family[str(row.get('family') or row.get('dataset'))] += 1
        if counts['rows'] % 250000 == 0:
            print(json.dumps({'event':'validated_train_candidates','rows':counts['rows']}),flush=True)
    if matched_metadata != set(metadata):
        raise ValueError('train metadata contains IDs outside the candidate pool')
    if embedding_rows is not None and next(embedding_rows, None) is not None:
        raise ValueError('candidate embedding file has extra rows')
    if assignment_rows is not None and next(assignment_rows, None) is not None:
        raise ValueError('candidate assignment file has extra rows')
    if not counts['rows']:
        raise ValueError('empty Train candidate pool')
    missing_non_embedding = any(value for key, value in counts.items()
                                if key.startswith('missing_') and key != 'missing_audio_embedding_rows')
    return {'counts': dict(counts), 'families': dict(family), 'clusters': dict(clusters),
            'overlaps': {'sample_id': 0, 'pcm': 0, 'raw_path': 0, 'group': 0},
            'ready_for_lambda1': not missing_non_embedding,
            'ready_for_lambda07': not any(value for key, value in counts.items() if key.startswith('missing_'))}


def freeze_file(source: Path, destination: Path, hardlink: bool = False) -> dict:
    checksum = digest(source)
    if destination.exists():
        if digest(destination) != checksum:
            raise ValueError(f'cannot modify a frozen artifact: {destination}')
        return {'path': canonical(destination), 'sha256': checksum, 'reused': True}
    destination.parent.mkdir(parents=True, exist_ok=True)
    if hardlink:
        try:
            os.link(source, destination)
        except OSError:
            shutil.copyfile(source, destination)
    else:
        shutil.copyfile(source, destination)
    if digest(destination) != checksum:
        raise ValueError(f'copy changed manifest bytes: {destination}')
    return {'path': canonical(destination), 'sha256': checksum}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-manifest', type=Path, default=ROOT / 'runs/openasr_rsi_v1/data/test_all.jsonl',
                        help='complete immutable Test/Audit manifest')
    parser.add_argument('--dev-manifest', type=Path,
                        help='quality-filtered Dev manifest; when omitted, reuse output-dir/data/dev.jsonl if present')
    parser.add_argument('--train-candidates', type=Path, default=ROOT / 'runs/openasr_rsi_v2/input/train_candidates.jsonl')
    parser.add_argument('--candidate-receipt', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'runs/openasr_rsi_v2')
    parser.add_argument('--reference-dir', type=Path, default=ROOT / 'runs/openasr_rsi_v1/reference')
    parser.add_argument('--train-assignments', type=Path)
    parser.add_argument('--train-metadata', type=Path)
    parser.add_argument('--embeddings', type=Path)
    parser.add_argument('--test-metadata', type=Path, action='append', default=[])
    parser.add_argument('--exclude-train', type=Path, action='append', default=[])
    parser.add_argument('--expected-test-rows', type=int, default=75443)
    parser.add_argument('--validation-work-dir', type=Path,
                        help='local scratch directory for the temporary identity index')
    args = parser.parse_args()
    run = args.output_dir
    if run.resolve().is_relative_to((ROOT / 'runs/openasr_rsi_v1').resolve()):
        parser.error('the existing v1 run is frozen; choose a new output directory')
    from build_openasr_train_candidates import prior_paths
    receipt_path = args.candidate_receipt or args.train_candidates.with_suffix(args.train_candidates.suffix + '.receipt.json')
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    if not receipt.get('full_pool') or receipt.get('sampling') is not None or receipt.get('operational_manifest_contains_gt') is not False:
        raise ValueError('candidate receipt must certify a complete, unsampled, GT-free operational pool')
    candidate_hash = digest(args.train_candidates)
    if receipt.get('output_sha256') != candidate_hash:
        raise ValueError('candidate manifest differs from its builder receipt')
    train_metadata = load_train_metadata(args.train_metadata, candidate_hash)
    if args.embeddings:
        from rsi_embeddings import load_catalog
        _, catalog = load_catalog(str(args.embeddings.resolve()))
        if catalog['binding']['manifest_sha256'] != candidate_hash or catalog['rows'] != receipt['candidate_rows']:
            raise ValueError('embedding catalog does not bind the complete candidate pool')
    test_hash = digest(args.test_manifest)
    # Keep a previously filtered Dev view when re-running preparation.  A
    # fresh output directory may still use the complete Test manifest as its
    # initial Dev view, but an existing quality-filtered file is never
    # silently replaced by the full Test set.
    dev_source = args.dev_manifest
    if dev_source is None:
        existing_dev = args.output_dir / 'data' / 'dev.jsonl'
        dev_source = existing_dev if existing_dev.is_file() and digest(existing_dev) != test_hash else args.test_manifest
    if not dev_source.is_file():
        raise FileNotFoundError(dev_source)
    # Validate group/session provenance after applying the non-GT metadata
    # sidecar.  The canonical test manifest remains byte-frozen; enrichment is
    # only an in-memory view used for overlap checks and the report.
    test_view = list(iter_rows(args.test_manifest))
    for metadata_path in args.test_metadata:
        metadata_rows = list(iter_rows(metadata_path))
        metadata = {str(row.get('sample_id')): row for row in metadata_rows}
        if len(metadata) != len(metadata_rows):
            raise ValueError(f'test metadata contains duplicate sample IDs: {metadata_path}')
        test_ids = {str(row.get('sample_id')) for row in test_view}
        if set(metadata) != test_ids:
            raise ValueError(f'test metadata IDs differ from frozen test manifest: {metadata_path}')
        for row in test_view:
            extra = metadata[str(row['sample_id'])]
            for key in ('group', 'groups', 'source_id', 'recording_id', 'session_id',
                        'speaker_id', 'parent_id', 'chunk_index'):
                if key in extra:
                    row[key] = extra[key]
    test_summary = validate_test(test_view, args.expected_test_rows)
    dev_view = list(iter_rows(dev_source))
    dev_datasets = {str(row.get('dataset') or '') for row in dev_view}
    dev_summary = validate_test(dev_view, expected=0, expected_datasets=dev_datasets)
    test_ids = {str(row.get('sample_id')) for row in test_view}
    dev_ids = {str(row.get('sample_id')) for row in dev_view}
    if not dev_ids < test_ids:
        raise ValueError('Dev must be a strict subset of the complete Test/Audit manifest')
    reference = json.loads((args.reference_dir / 'cluster_contract.json').read_text(encoding='utf-8'))
    if reference.get('test_manifest_sha256') != test_hash or reference.get('k') != 12:
        raise ValueError('frozen cluster contract does not match this full test manifest/K=12')
    test_iterator = iter(iter_rows(args.reference_dir / 'test_assignments.jsonl'))
    for row in iter_rows(args.test_manifest):
        assignment = next(test_iterator, None)
        if assignment is None:
            raise ValueError('test assignment manifest is incomplete')
        validate_assignment(row, assignment, 12)
    if next(test_iterator, None) is not None:
        raise ValueError('test assignment manifest has extra rows')
    run.mkdir(parents=True, exist_ok=True)
    validation_work = args.validation_work_dir or run
    validation_work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='freeze-validation-', dir=validation_work) as temporary:
        index = IdentityIndex(Path(temporary) / 'identities.sqlite3')
        index.add_manifest(args.test_manifest, 'test')
        for path in args.test_metadata:
            index.add_manifest(path, 'test_metadata')
        for path in prior_paths(args.exclude_train):
            index.add_manifest(path, 'prior_train', include_groups=True)
        try:
            index.enable_seen_cache()
            train_summary = validate_train(args.train_candidates, index, args.train_assignments, metadata=train_metadata, embeddings=args.embeddings)
        finally:
            index.close()
    group_check_complete = (train_summary['counts'].get('missing_recording_group_rows', 0) == 0
                            and sum(test_summary['missing_recording_group_rows'].values()) == 0)
    train_summary['overlaps']['group_check_complete'] = group_check_complete
    train_summary['ready_for_lambda1'] = train_summary['ready_for_lambda1'] and group_check_complete
    train_summary['ready_for_lambda07'] = train_summary['ready_for_lambda07'] and group_check_complete
    # Keep the historical field conservative: a full diversity route needs
    # embeddings, while the lambda=1 route can run without them.
    train_summary['ready_for_training'] = train_summary['ready_for_lambda07']
    if train_summary['counts']['rows'] != receipt.get('candidate_rows'):
        raise ValueError('candidate receipt row count differs')
    files = {}
    files['data/test_all.jsonl'] = freeze_file(args.test_manifest, run / 'data/test_all.jsonl')
    files['data/dev.jsonl'] = freeze_file(dev_source, run / 'data/dev.jsonl')
    files['evaluator/audit_manifest.jsonl'] = freeze_file(args.test_manifest, run / 'evaluator/audit_manifest.jsonl')
    train_relative = 'data/train_candidates.jsonl' + ('.gz' if args.train_candidates.suffix == '.gz' else '')
    files[train_relative] = freeze_file(args.train_candidates, run / train_relative, hardlink=True)
    for name in ('cluster_contract.json', 'medoids.jsonl', 'test_assignments.jsonl'):
        files['reference/' + name] = freeze_file(args.reference_dir / name, run / 'reference' / name)
    if args.test_metadata:
        if len(args.test_metadata) != 1:
            raise ValueError('the formal OpenASR contract requires one canonical test_metadata sidecar')
        # Keep the sidecar inside the frozen run.  The external input remains
        # the source of truth for preparation, while subsequent evaluators can
        # resolve all parent/group provenance from the run directory alone.
        files['data/test_metadata.jsonl'] = freeze_file(
            args.test_metadata[0], run / 'data' / 'test_metadata.jsonl')
    if args.train_metadata:
        files['data/train_metadata.jsonl'] = freeze_file(args.train_metadata, run / 'data/train_metadata.jsonl')
    if args.embeddings:
        files['embeddings/catalog'] = {'path': canonical(args.embeddings), 'sha256': digest(args.embeddings)}
    if args.train_assignments:
        assignment_relative = 'reference/train_assignments.jsonl' + ('.gz' if args.train_assignments.suffix == '.gz' else '')
        files[assignment_relative] = freeze_file(args.train_assignments, run / assignment_relative, hardlink=True)
    files['receipts/candidate_pool.json'] = freeze_file(receipt_path, run / 'receipts/candidate_pool.json')
    report = {
        'protocol': 'openasr_rsi_v2', 'test': test_summary, 'train': train_summary,
        'dev_equals_audit': False, 'test_manifest_sha256': test_hash,
        'dev_manifest_sha256': digest(dev_source), 'audit_manifest_sha256': test_hash,
        'dev': dev_summary,
        'cluster_contract_sha256': digest(args.reference_dir / 'cluster_contract.json'),
        'artifacts': files, 'train_gt_copied': False,
        'candidate_pool_full': True, 'sampling': None,
        'ready_for_training': train_summary['ready_for_training'],
        'gt_policy': 'filtered Dev calibrates reliability; full public Audit/Test is used for evaluation and ROVER selection',
    }
    atomic_json(run / 'receipts/input_contract.json', report)
    atomic_json(run / 'receipts/split_receipt.json', {
                'same_manifest': False, 'dev_rows': dev_summary['rows'], 'audit_rows': test_summary['rows'],
                'dev_manifest_sha256': digest(dev_source), 'audit_manifest_sha256': test_hash,
                'test_manifest_sha256': test_hash, 'dev_source': canonical(dev_source)})
    atomic_json(run / 'receipts/overlap_report.json', train_summary['overlaps'])
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
