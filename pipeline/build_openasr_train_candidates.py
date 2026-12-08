#!/usr/bin/env python3
"""Stream the complete receipt-bound official OpenASR supervised pool.

The operational manifest is GT-free. Human annotations go to a separate
provenance JSONL.GZ and are never a target for RSI training. No sampling or
max-row option exists: all receipt shards are scanned. Run this preparation
job on a CPU worker; --preflight-only inspects schemas without scanning the pool.
--resume-dir durably commits complete shards and recovers after interruption.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import fcntl
import hashlib
import gzip
import json
import os
import tempfile
import uuid
from pathlib import Path

from candidate_workers import parallel_shards, read_spool

from rsi_data import (FAMILIES, IdentityIndex, atomic_json, canonical, digest,
                      groups, iter_rows, json_line, operational_candidate)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path('/hpc_stor01/home/jiaqi.guo/src/hf_openasr/exp10/data/supervised')
DEFAULT_TEST = ROOT / 'runs/openasr_rsi_v1/data/test_all.jsonl'
DEFAULT_OUTPUT = ROOT / 'runs/openasr_rsi_v2/input/train_candidates.jsonl'
PRIOR_TRAIN = (
    ROOT / 'runs/rsi_large_v2/data/train_full_v2/train.jsonl',
    ROOT / 'runs/openasr_rsi_v1/data/train.jsonl',
    ROOT / 'runs/rsi5_v3/data/train.jsonl',
)


def shard_key(path: Path) -> str:
    return path.name.removesuffix('.gz').removesuffix('.jsonl')


def source_contract(source_root: Path, receipt_path: Path) -> tuple[dict, list[Path]]:
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    hashes = receipt.get('shard_sha256')
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError('official source receipt must bind every shard through shard_sha256')
    manifest_dir = source_root / receipt.get('manifest', 'manifest')
    paths = sorted(manifest_dir.glob('*.jsonl.gz')) + sorted(manifest_dir.glob('*.jsonl'))
    names = [shard_key(path) for path in paths]
    if len(names) != len(set(names)) or set(names) != set(hashes):
        raise ValueError('source manifest directory and receipt shard set differ; refusing a partial or expanded pool')
    if int(receipt.get('records') or 0) <= 0:
        raise ValueError('source receipt must give the full pool record count')
    return receipt, sorted(paths)


def prior_paths(extra: list[Path]) -> list[Path]:
    historical_labels = list((ROOT / 'runs').glob('*/rounds/**/train_rsi.jsonl'))
    rsi5_data = list((ROOT / 'runs').glob('rsi5*/data/train.jsonl'))
    return sorted({path.resolve() for path in (*PRIOR_TRAIN, *historical_labels, *rsi5_data, *extra) if path.exists()})


def preflight(args: argparse.Namespace, receipt: dict, paths: list[Path]) -> dict:
    schema_errors = []
    missing = collections.Counter()
    receipt_hash = digest(args.source_receipt)
    for path in paths:
        try:
            first = next(iter_rows(path))
            row = operational_candidate(first, path, receipt['shard_sha256'][shard_key(path)], receipt_hash, 1)
            missing['assignment_shards'] += int('cluster' not in row or 'distances' not in row)
            missing['embedding_shards'] += int('embedding' not in row and 'audio_embedding' not in row)
            missing['group_shards'] += int(not groups(row))
        except (StopIteration, ValueError, KeyError, TypeError) as exc:
            schema_errors.append({'shard': canonical(path), 'error': str(exc)})
    return {
        'status': 'schema_preflight', 'source_receipt': canonical(args.source_receipt),
        'source_receipt_sha256': receipt_hash, 'source_records': receipt['records'],
        'source_shards': len(paths), 'sampled_for_schema_only': 'first row of every shard; no candidate subset created',
        'source_columns': receipt.get('columns'), 'schema_errors': schema_errors,
        'missing_artifacts_in_schema_sample': dict(missing),
        'prior_train_manifests': [canonical(path) for path in prior_paths(args.exclude_train)],
        'full_shard_hashes_verified': False,
        'ready_for_training': False,
        'pending': ['stream and verify every source shard', 'map every eligible candidate to the frozen test contract',
                    'compute or join genuine audio embeddings', 'decode all five experts on the eligible full pool'],
    }


def _build_once(args: argparse.Namespace) -> dict:
    receipt, paths = source_contract(args.source_root, args.source_receipt)
    if args.preflight_only:
        report = preflight(args, receipt, paths)
        if args.report:
            atomic_json(args.report, report)
        return report
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    provenance = args.provenance_output or output.with_name('train_annotation_provenance.jsonl.gz')
    report_path = args.report or output.with_suffix(output.suffix + '.receipt.json')
    protected = (ROOT / 'runs/openasr_rsi_v1').resolve()
    if output.resolve().is_relative_to(protected):
        raise ValueError('the old v1 run is frozen; choose a new output directory')
    for path in (output, provenance, report_path):
        if path.exists():
            raise FileExistsError(f'refusing to overwrite existing artifact: {path}')
    if output.resolve() == provenance.resolve():
        raise ValueError('operational manifest and human annotation provenance must be separate files')
    if not args.test_manifest.is_file():
        raise FileNotFoundError(args.test_manifest)
    source_hash = digest(args.source_receipt)
    exclusions = prior_paths(args.exclude_train)
    # Containerized queue tasks commonly reuse the same PID (often PID 1 or
    # 8).  A PID-only temporary name lets a canceled duplicate task unlink the
    # live task's files during its cleanup.  Include a per-run random token so
    # atomic output preparation is isolated even across containers.
    run_token = f'{os.getpid()}-{uuid.uuid4().hex}'
    temporary = output.with_name(output.name + f'.{run_token}.tmp')
    provenance_temp = provenance.with_name(provenance.name + f'.{run_token}.tmp')
    counts = collections.Counter()
    families = collections.Counter()
    missing = collections.Counter()
    exclusion_receipts = []
    provenance.parent.mkdir(parents=True, exist_ok=True)
    # SQLite bounds RAM for identities of the complete 10.2m source pool.
    with tempfile.TemporaryDirectory(prefix='candidate-index-', dir=output.parent) as work:
        index = IdentityIndex(Path(work) / 'identity.sqlite3')
        for path, kind in [(args.test_manifest, 'test'), *[(path, 'test_metadata') for path in args.test_metadata], *[(path, 'prior_train') for path in exclusions]]:
            # Historical training audio is excluded at recording/session/
            # chapter level as well as by exact IDs, paths and PCM hashes.
            count = index.add_manifest(path, kind, include_groups=True)
            exclusion_receipts.append({'path': canonical(path), 'sha256': digest(path), 'rows': count, 'role': kind})
        try:
            with temporary.open('w', encoding='utf-8') as out, gzip.open(provenance_temp, 'wt', encoding='utf-8') as human:
                for path in paths:
                    expected_hash = str(receipt['shard_sha256'][shard_key(path)])
                    actual_hash = digest(path)
                    if actual_hash != expected_hash:
                        raise ValueError(f'official source shard changed: {path}')
                    for number, source in enumerate(iter_rows(path), 1):
                        counts['source_rows_scanned'] += 1
                        text = source.get('text')
                        if not isinstance(text, str) or not text.strip():
                            counts['excluded_empty_official_text'] += 1
                            continue
                        # Geometry/provenance errors are hard failures, not an
                        # excuse to silently create a smaller candidate pool.
                        row = operational_candidate(source, path, actual_hash, source_hash, number)
                        if row['duration_sec'] > args.max_duration:
                            counts['excluded_over_max_duration'] += 1
                            continue
                        overlap = index.overlap(source)
                        if overlap:
                            counts[f'excluded_{overlap[1]}_{overlap[0]}'] += 1
                            continue
                        duplicate = index.remember(row)
                        if duplicate:
                            counts[f'excluded_duplicate_{duplicate}'] += 1
                            continue
                        out.write(json_line(row))
                        human.write(json_line({
                            'sample_id': row['sample_id'], 'text': text,
                            'text_sha256': source.get('text_sha256'),
                            'source_manifest': row['source_manifest'],
                            'source_manifest_sha256': actual_hash,
                            'source_receipt_sha256': source_hash,
                            'source_record_index': number,
                            'official_split': row['official_split'],
                            'role': 'provenance_only_never_RSI_training_target',
                        }))
                        counts['candidate_rows'] += 1
                        families[row['family']] += 1
                        missing['cluster_assignment_rows'] += int('cluster' not in row or 'distances' not in row)
                        missing['audio_embedding_rows'] += int('embedding' not in row and 'audio_embedding' not in row)
                        missing['semantic_group_rows'] += int(not groups(row))
                    print(json.dumps({'event': 'source_shard_complete', 'shard': path.name, 'scanned': counts['source_rows_scanned'], 'eligible': counts['candidate_rows']}), flush=True)
            if counts['source_rows_scanned'] != int(receipt['records']):
                raise ValueError(f'scanned {counts["source_rows_scanned"]} source rows, expected receipt records={receipt["records"]}')
            if not counts['candidate_rows']:
                raise ValueError('no official candidates survived mandatory exclusions')
            if set(families) != set(FAMILIES):
                raise ValueError(f'full source candidate pool lacks official families: {sorted(set(FAMILIES)-set(families))}')
            if digest(args.source_receipt) != source_hash:
                raise ValueError('source receipt changed during preparation')
            temporary.replace(output)
            provenance_temp.replace(provenance)
        except BaseException:
            temporary.unlink(missing_ok=True)
            provenance_temp.unlink(missing_ok=True)
            raise
        finally:
            index.close()
    report = candidate_report(args, receipt, paths, source_hash, counts, families, missing, exclusion_receipts)
    atomic_json(report_path, report)
    return report


def candidate_report(args, receipt, paths, source_hash, counts, families, missing,
                     exclusion_receipts, manifest_file=None, provenance_file=None):
    output, provenance, _ = output_paths(args)
    return {
        'status': 'candidate_pool_prepared', 'protocol': 'openasr_rsi_v2',
        'source_receipt': canonical(args.source_receipt), 'source_receipt_sha256': source_hash,
        'source_revision_kind': 'local frozen official-split receipt SHA256; not an invented HF revision',
        'source_shards': len(paths), 'source_shard_hashes_verified': True,
        'full_pool': True, 'sampling': None, 'counts': dict(counts), 'candidate_rows': counts['candidate_rows'],
        'families': dict(families), 'exclusions': exclusion_receipts,
        'output': canonical(output), 'output_sha256': digest(manifest_file or output),
        'annotation_provenance': canonical(provenance), 'annotation_provenance_sha256': digest(provenance_file or provenance),
        'operational_manifest_contains_gt': False,
        'audio': 'unchanged source locator + ARK offset + decoded 16k crop + channel policy + PCM hash',
        'audio_pcm_reverified': False,
        'missing_artifacts': dict(missing),
        'ready_for_training': False,
        'pending': ['audio loader must verify each decoded segment PCM hash',
                    'fixed cluster assignments for all candidates', 'frozen audio embeddings for lambda=0.7',
                    'recording/session/chapter metadata for any unknown semantic groups',
                    'complete current five-expert candidate predictions'],
    }



def output_paths(args):
    output = Path(args.output)
    return (output, args.provenance_output or output.with_name('train_annotation_provenance.jsonl.gz'),
            args.report or output.with_suffix(output.suffix + '.receipt.json'))


@contextlib.contextmanager
def artifact_locks(paths):
    # Resolve aliases before locking, and keep lock inodes permanently: unlinking
    # an active lock would allow a second process to acquire a different inode.
    with contextlib.ExitStack() as stack:
        for path in sorted({Path(p).resolve() for p in paths}):
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(path.open('a+b'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f'candidate build already running (lock: {path})') from exc
        yield


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def range_digest(stream, start, end):
    stream.seek(start)
    checksum = hashlib.sha256()
    remaining = end - start
    while remaining:
        block = stream.read(min(8 << 20, remaining))
        if not block:
            raise ValueError('checkpoint artifact is shorter than committed size')
        checksum.update(block)
        remaining -= len(block)
    return checksum.hexdigest()


def resume_binding(args, receipt, paths):
    exclusions = [(args.test_manifest, 'test'),
                  *[(p, 'test_metadata') for p in args.test_metadata],
                  *[(p, 'prior_train') for p in prior_paths(args.exclude_train)]]
    return {
        'version': 1,
        'source_receipt': canonical(args.source_receipt.resolve()),
        'source_receipt_sha256': digest(args.source_receipt),
        'source_shards': [{'path': canonical(p.resolve()), 'sha256': receipt['shard_sha256'][shard_key(p)]}
                          for p in paths],
        'exclusions': [{'path': canonical(p.resolve()), 'sha256': digest(p), 'role': kind}
                       for p, kind in exclusions],
        'outputs': [canonical(p.resolve()) for p in output_paths(args)],
        'max_duration': args.max_duration,
        'code': {p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name('rsi_data.py'),
                                                       Path(__file__).with_name('candidate_workers.py'))},
    }


def save_checkpoint(db, state):
    db.execute("INSERT OR REPLACE INTO checkpoint VALUES('state', ?)", (json_line(state),))
    db.commit()


def publish_completed(args, state, manifest, human):
    report = state['report']
    output, provenance, report_path = output_paths(args)
    # Both files are complete before either public name appears. The receipt is
    # the commit marker. Hardlinks permit retry after a kill between publishes.
    for source, target, checksum in ((manifest, output, report['output_sha256']),
                                      (human, provenance, report['annotation_provenance_sha256'])):
        if digest(source) != checksum:
            raise ValueError(f'completed checkpoint artifact changed: {source}')
        if target.exists():
            if digest(target) != checksum:
                raise ValueError(f'published artifact changed: {target}')
        else:
            os.link(source, target)
            sync_directory(target.parent)
    if report_path.exists():
        if json.loads(report_path.read_text()) != report:
            raise ValueError(f'published receipt changed: {report_path}')
    else:
        # The publisher holds the receipt/output locks, so replacing this
        # private temporary file cannot interfere with another build.
        temp = report_path.with_name(report_path.name + f'.{uuid.uuid4().hex}.tmp')
        with temp.open('w', encoding='utf-8') as stream:
            stream.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, report_path)
        temp.unlink()
        sync_directory(report_path.parent)
    return report


@contextlib.contextmanager
def prepared_shards(args, paths, binding, start, work):
    workers = int(getattr(args, 'workers', 1))
    if workers == 1:
        yield ((i, None) for i in range(start, len(paths)))
    else:
        with parallel_shards(paths, [s['sha256'] for s in binding['source_shards']], start,
                             binding['source_receipt_sha256'], args.max_duration, workers,
                             work / 'identity.sqlite3', work) as results:
            yield results


def build_resumable(args):
    receipt, paths = source_contract(args.source_root, args.source_receipt)
    output, provenance, report_path = output_paths(args)
    work = args.resume_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    # Publishing uses hardlinks, retaining exactly one copy of these large
    # files. Reject another filesystem up front instead of failing at the end.
    if any(p.parent.stat().st_dev != work.stat().st_dev for p in output_paths(args)):
        raise ValueError('--resume-dir and outputs must be on the same filesystem')
    binding = resume_binding(args, receipt, paths)
    manifest, human_path = work / 'candidates.part', work / 'annotations.part.gz'
    index = IdentityIndex(work / 'identity.sqlite3', commit_interval=0)
    db = index.db
    try:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE IF NOT EXISTS checkpoint(key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        saved = db.execute("SELECT value FROM checkpoint WHERE key='binding'").fetchone()
        if saved is not None and json.loads(saved[0]) != binding:
            raise ValueError('resume input, output, code, or filtering contract changed')
        if saved is None:
            if any(p.exists() for p in output_paths(args)):
                raise FileExistsError('refusing to adopt existing outputs without a resume checkpoint')
            db.execute("INSERT INTO checkpoint VALUES('binding', ?)", (json_line(binding),))
            db.commit()
            sync_directory(work)
        state_row = db.execute("SELECT value FROM checkpoint WHERE key='state'").fetchone()
        if state_row is None:
            # Initialization may itself have been killed while loading bans.
            # No source shard has committed yet, so rebuilding is safe.
            db.execute('DELETE FROM banned')
            db.execute('DELETE FROM seen')
            exclusions = []
            for entry in binding['exclusions']:
                count = index.add_manifest(Path(entry['path']), entry['role'], include_groups=True)
                exclusions.append(dict(entry, rows=count))
            for p in (manifest, human_path):
                with p.open('wb') as stream:
                    stream.flush()
                    os.fsync(stream.fileno())
            sync_directory(work)
            state = {'next_shard': 0, 'counts': {}, 'families': {}, 'missing': {},
                     'exclusions': exclusions, 'chunks': [], 'phase': 'scanning'}
            save_checkpoint(db, state)
        else:
            state = json.loads(state_row[0])
        # Hash-check every committed prefix. Discard only the uncommitted tail
        # from a killed shard; SQLite rolls back its seen identities as well.
        with manifest.open('r+b') as out, human_path.open('r+b') as human:
            ends = [0, 0]
            for shard_index, chunk in enumerate(state['chunks']):
                if digest(paths[shard_index]) != binding['source_shards'][shard_index]['sha256']:
                    raise ValueError(f'official source shard changed: {paths[shard_index]}')
                for i, stream in enumerate((out, human)):
                    end, expected = chunk[i]['end'], chunk[i]['sha256']
                    if range_digest(stream, ends[i], end) != expected:
                        raise ValueError('committed checkpoint artifact changed')
                    ends[i] = end
            for stream, end in zip((out, human), ends):
                stream.truncate(end)
                stream.seek(end)
                stream.flush()
                os.fsync(stream.fileno())
            if state['phase'] == 'complete':
                return publish_completed(args, state, manifest, human_path)
            if any(p.exists() for p in output_paths(args)):
                raise FileExistsError('output exists before candidate checkpoint completion')
            counts, families, missing = (collections.Counter(state[key]) for key in ('counts', 'families', 'missing'))
            print(json.dumps({'event': 'resume_ready', 'completed_shards': state['next_shard'],
                              'scanned': counts['source_rows_scanned'],
                              'workers': int(getattr(args, 'workers', 1))}), flush=True)
            if int(getattr(args, 'workers', 1)) > 1:
                index.enable_seen_cache()
            with prepared_shards(args, paths, binding, state['next_shard'], work) as shard_results:
                for shard_index, prepared in shard_results:
                    path = paths[shard_index]
                    actual_hash = prepared['sha256'] if prepared is not None else digest(path)
                    if actual_hash != binding['source_shards'][shard_index]['sha256']:
                        raise ValueError(f'official source shard changed: {path}')
                    # One transaction covers the dedup index and both artifact
                    # offsets. IdentityIndex must not auto-commit inside a shard.
                    db.execute('BEGIN IMMEDIATE')
                    out_start, human_start = out.tell(), human.tell()
                    with gzip.GzipFile(fileobj=human, mode='wb', filename='', mtime=0) as compressed:
                        if prepared is not None:
                            counts.update(prepared['counts'])
                            for payload, annotation, keys, family, absent in read_spool(prepared):
                                duplicate = index.remember_keys(keys)
                                if duplicate:
                                    counts[f'excluded_duplicate_{duplicate}'] += 1
                                    continue
                                out.write(payload)
                                compressed.write(annotation)
                                counts['candidate_rows'] += 1
                                families[family] += 1
                                for field, value in zip(('cluster_assignment_rows', 'audio_embedding_rows',
                                                         'semantic_group_rows'), absent):
                                    missing[field] += value
                        else:
                            for number, source in enumerate(iter_rows(path), 1):
                                counts['source_rows_scanned'] += 1
                                text = source.get('text')
                                if not isinstance(text, str) or not text.strip():
                                    counts['excluded_empty_official_text'] += 1
                                    continue
                                row = operational_candidate(source, path, actual_hash, binding['source_receipt_sha256'], number)
                                if row['duration_sec'] > args.max_duration:
                                    counts['excluded_over_max_duration'] += 1
                                    continue
                                overlap = index.overlap(source)
                                if overlap:
                                    counts[f'excluded_{overlap[1]}_{overlap[0]}'] += 1
                                    continue
                                duplicate = index.remember(row)
                                if duplicate:
                                    counts[f'excluded_duplicate_{duplicate}'] += 1
                                    continue
                                out.write(json_line(row).encode())
                                compressed.write(json_line({
                                    'sample_id': row['sample_id'], 'text': text, 'text_sha256': source.get('text_sha256'),
                                    'source_manifest': row['source_manifest'], 'source_manifest_sha256': actual_hash,
                                    'source_receipt_sha256': binding['source_receipt_sha256'], 'source_record_index': number,
                                    'official_split': row['official_split'], 'role': 'provenance_only_never_RSI_training_target',
                                }).encode())
                                counts['candidate_rows'] += 1
                                families[row['family']] += 1
                                missing['cluster_assignment_rows'] += int('cluster' not in row or 'distances' not in row)
                                missing['audio_embedding_rows'] += int('embedding' not in row and 'audio_embedding' not in row)
                                missing['semantic_group_rows'] += int(not groups(row))
                    chunk = []
                    for stream, start in ((out, out_start), (human, human_start)):
                        stream.flush()
                        os.fsync(stream.fileno())
                        end = stream.tell()
                        chunk.append({'end': end, 'sha256': range_digest(stream, start, end)})
                        stream.seek(end)
                    state.update(next_shard=shard_index + 1, counts=dict(counts), families=dict(families), missing=dict(missing))
                    state['chunks'].append(chunk)
                    index.flush_seen()
                    save_checkpoint(db, state)
                    print(json.dumps({'event': 'source_shard_complete', 'shard': path.name,
                                      'scanned': counts['source_rows_scanned'], 'eligible': counts['candidate_rows']}), flush=True)
        if counts['source_rows_scanned'] != int(receipt['records']):
            raise ValueError('scanned source count differs from full receipt')
        if not counts['candidate_rows'] or set(families) != set(FAMILIES):
            raise ValueError('full candidate pool is empty or lacks official families')
        if resume_binding(args, receipt, paths) != binding:
            raise ValueError('resume inputs changed during preparation')
        state['report'] = candidate_report(args, receipt, paths, binding['source_receipt_sha256'],
                                           counts, families, missing, state['exclusions'], manifest, human_path)
        state['phase'] = 'complete'
        save_checkpoint(db, state)
        return publish_completed(args, state, manifest, human_path)
    finally:
        # Never call IdentityIndex.close() here: it commits pending writes.
        # A failed shard must roll back identities along with its offsets.
        db.rollback()
        db.close()


def build(args: argparse.Namespace) -> dict:
    workers = int(getattr(args, 'workers', 1))
    if workers < 1:
        raise ValueError('--workers must be positive')
    if workers > 1 and not getattr(args, 'resume_dir', None):
        raise ValueError('--workers > 1 requires --resume-dir')
    if args.preflight_only:
        return _build_once(args)
    destinations = output_paths(args)
    if len({p.resolve() for p in destinations}) != len(destinations):
        raise ValueError('manifest, provenance and receipt must be separate files')
    protected = (ROOT / 'runs/openasr_rsi_v1').resolve()
    protected_paths = [*destinations, *([args.resume_dir] if getattr(args, 'resume_dir', None) else [])]
    if any(p.resolve().is_relative_to(protected) for p in protected_paths):
        raise ValueError('the old v1 run is frozen; choose a new output directory')
    locks = [p.resolve().with_name(p.name + '.lock') for p in destinations]
    if getattr(args, 'resume_dir', None) is not None:
        locks.append(args.resume_dir.resolve() / 'build.lock')
    with artifact_locks(locks):
        return build_resumable(args) if getattr(args, 'resume_dir', None) else _build_once(args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--source-receipt', type=Path)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--provenance-output', type=Path)
    parser.add_argument('--test-manifest', type=Path, default=DEFAULT_TEST)
    parser.add_argument('--test-metadata', type=Path, action='append', default=[], help='Additional official recording/session/hash metadata used only for overlap checks')
    parser.add_argument('--exclude-train', type=Path, action='append', default=[], help='Additional previously used Train manifests; known old RSI inputs are included automatically')
    parser.add_argument('--max-duration', type=float, default=30.0)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--workers', type=int, default=1, help='CPU processes for bounded shard preparation; >1 requires --resume-dir')
    parser.add_argument('--resume-dir', type=Path, help='Persistent, exclusively locked shard checkpoints; rerun the same command to resume')
    args = parser.parse_args()
    args.source_receipt = args.source_receipt or args.source_root / 'receipt.json'
    if not 0 < args.max_duration <= 30:
        parser.error('--max-duration must be in (0,30] for the five-expert pool')
    print(json.dumps(build(args), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
