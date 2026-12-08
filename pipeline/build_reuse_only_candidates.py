#!/usr/bin/env python3
"""Keep every candidate with a complete, frozen upstream acoustic assignment.

No extraction outputs, transcripts, or annotation provenance are read. Original
candidate/assignment bytes and order are preserved. A little-endian uint64
sidecar gives the zero-based row in the parent manifest for every retained row.
Commits are atomic per parent block; incomplete append tails are truncated on
restart, and all committed output ranges are verified before continuing.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import datetime
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import uuid

from map_openasr_acoustic import candidate_blocks
from rsi_data import GT_KEYS, canonical, digest, groups

ROOT = Path(__file__).resolve().parents[1]
FILTER = 'retain_all_original_frozen_upstream_complete_acoustic_assignments'


def read(path):
    return json.loads(Path(path).read_text())


def durable_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def range_hash(stream, start, end):
    stream.seek(start)
    result = hashlib.sha256()
    remaining = end - start
    while remaining:
        data = stream.read(min(8 << 20, remaining))
        if not data:
            raise ValueError('committed output was truncated')
        result.update(data)
        remaining -= len(data)
    return result.hexdigest()


def source_contract(parent):
    manifest = parent / 'input/train_candidates.jsonl'
    receipt_path = manifest.with_suffix('.jsonl.receipt.json')
    receipt = read(receipt_path)
    if (receipt.get('full_pool') is not True or receipt.get('sampling') is not None
            or receipt.get('operational_manifest_contains_gt') is not False):
        raise ValueError('parent must certify a complete unsampled GT-free pool')
    blocks = list(candidate_blocks(parent))
    if not blocks or manifest.stat().st_size != blocks[-1][2]:
        raise ValueError('parent manifest size does not match its committed blocks')
    expected = {f'{block[0]:06d}' for block in blocks}
    actual = {p.name for p in (parent / 'acoustic/candidate_parts').glob('[0-9]' * 6)}
    if expected != actual:
        raise ValueError('parent acoustic block coverage differs')
    parts, totals, mapper = [], collections.Counter(), None
    for index, start, end, checksum in blocks:
        path = parent / 'acoustic/candidate_parts' / f'{index:06d}' / 'done.json'
        done = read(path)
        if done['block'] != index or done['binding']['candidate_block_sha256'] != checksum:
            raise ValueError('acoustic block does not bind the parent candidate block')
        counts = done['counts']
        if (any(not isinstance(value, int) or value < 0 for value in counts.values())
                or counts.get('assigned_rows', 0) + counts.get('missing_rows', 0) != counts['candidate_rows']):
            raise ValueError('invalid parent acoustic counts')
        if mapper is None:
            mapper = done['binding']['mapper']
        if mapper != done['binding']['mapper']:
            raise ValueError('parent acoustic blocks use different frozen mappers')
        totals.update(counts)
        parts.append(dict(block=index, start=start, end=end, candidate_block_sha256=checksum,
                          path=str(path), receipt_sha256=digest(path),
                          assignments_sha256=done['files']['assignments.jsonl.gz'],
                          counts=counts))
    if totals['candidate_rows'] != receipt['candidate_rows']:
        raise ValueError('parent receipt and block row counts differ')
    if totals['assigned_rows'] <= 0:
        raise ValueError('no upstream-complete candidates survive')
    binding = dict(parent_run=str(parent), parent_manifest=str(manifest),
                   parent_manifest_sha256=receipt['output_sha256'],
                   parent_receipt_sha256=digest(receipt_path), eligibility_filter=FILTER,
                   builder_sha256=digest(Path(__file__)), parts=parts, mapper=mapper)
    return receipt, binding, totals


def append_block(source, part, outputs, original_begin):
    if digest(part['path']) != part['receipt_sha256']:
        raise ValueError('parent acoustic receipt changed')
    assignments = Path(part['path']).with_name('assignments.jsonl.gz')
    if digest(assignments) != part['assignments_sha256']:
        raise ValueError('upstream assignment checksum differs')
    offsets = [stream.tell() for stream in outputs]
    hashes = [hashlib.sha256() for _ in outputs]
    counts, families, clusters = collections.Counter(), collections.Counter(), collections.Counter()
    source_hash = hashlib.sha256()
    source.seek(part['start'])

    def emit(index, data):
        outputs[index].write(data)
        hashes[index].update(data)

    with gzip.open(assignments, 'rb') as stream:
        assignment_bytes = next(stream, None)
        assignment = json.loads(assignment_bytes) if assignment_bytes else None
        previous_position = -1
        while source.tell() < part['end']:
            raw = source.readline()
            if not raw or source.tell() > part['end'] or not raw.endswith(b'\n'):
                raise ValueError('parent candidate block is not newline aligned')
            source_hash.update(raw)
            position = counts['parent_rows']
            counts['parent_rows'] += 1
            if assignment is None:
                continue
            assigned_position = assignment.get('candidate_position_in_block')
            if (not isinstance(assigned_position, int) or isinstance(assigned_position, bool)
                    or assigned_position <= previous_position or assigned_position < position):
                raise ValueError('upstream assignment positions are invalid or unordered')
            if assigned_position != position:
                continue
            candidate = json.loads(raw)
            if GT_KEYS.intersection(candidate):
                raise ValueError('candidate contains a forbidden GT field')
            if (candidate['sample_id'] != assignment['sample_id']
                    or candidate.get('pcm_float32_sha256') != assignment.get('pcm_float32_sha256')
                    or not candidate.get('pcm_float32_sha256')):
                raise ValueError('candidate and upstream assignment identity differ')
            if not assignment.get('acoustic_evidence_refs'):
                raise ValueError('upstream assignment lacks reusable evidence references')
            emit(0, raw)
            emit(1, assignment_bytes)
            emit(2, struct.pack('<Q', original_begin + position))
            counts['retained_rows'] += 1
            counts['missing_semantic_groups'] += int(not groups(candidate))
            families[candidate['family']] += 1
            clusters[str(assignment['cluster'])] += 1
            previous_position = assigned_position
            assignment_bytes = next(stream, None)
            assignment = json.loads(assignment_bytes) if assignment_bytes else None
        if assignment is not None:
            raise ValueError('upstream assignment points outside its parent block')
    if source_hash.hexdigest() != part['candidate_block_sha256']:
        raise ValueError('parent candidate block checksum differs')
    if (counts['parent_rows'] != part['counts']['candidate_rows']
            or counts['retained_rows'] != part['counts'].get('assigned_rows', 0)):
        raise ValueError('streamed row counts differ from the frozen acoustic receipt')
    spans = []
    for stream, start, checksum in zip(outputs, offsets, hashes):
        stream.flush()
        os.fsync(stream.fileno())
        spans.append(dict(start=start, end=stream.tell(), sha256=checksum.hexdigest()))
    return dict(block=part['block'], original_row_begin=original_begin, counts=dict(counts),
                families=dict(families), clusters=dict(clusters), artifacts=spans)


def build(parent, output):
    parent, output = Path(parent).resolve(), Path(output).resolve()
    if parent == output or output.is_relative_to(parent):
        raise ValueError('reuse-only output must be a distinct run outside its parent')
    work = output / 'preparation/reuse_only_build'
    finals = [output / 'input/train_candidates.jsonl',
              output / 'reference/train_assignments.jsonl',
              output / 'input/parent_candidate_positions.u64le']
    for path in finals:
        path.parent.mkdir(parents=True, exist_ok=True)
    with locked(work / 'build.lock'):
        parent_receipt, binding, totals = source_contract(parent)
        state_path = work / 'state.json'
        if state_path.exists():
            state = read(state_path)
            if state['binding'] != binding:
                raise ValueError('reuse-only build contract changed')
        else:
            if any(path.exists() or path.with_name(path.name + '.partial').exists() for path in finals):
                raise FileExistsError('unowned existing output or partial artifact')
            state = dict(binding=binding, commits=[], phase='building')
            durable_json(state_path, state)
        temporary = [path.with_name(path.name + '.partial') for path in finals]
        with contextlib.ExitStack() as stack:
            streams = []
            for final, partial in zip(finals, temporary):
                if final.exists() and partial.exists():
                    raise ValueError('both final and partial artifacts exist')
                path = final if final.exists() else partial
                if final.exists() and len(state['commits']) != len(binding['parts']):
                    raise ValueError('final artifact appeared before all blocks committed')
                stream = stack.enter_context(path.open('r+b' if path.exists() else 'w+b'))
                streams.append(stream)
            for i, stream in enumerate(streams):
                end = 0
                for commit in state['commits']:
                    span = commit['artifacts'][i]
                    if span['start'] != end or range_hash(stream, span['start'], span['end']) != span['sha256']:
                        raise ValueError('committed output bytes differ')
                    end = span['end']
                stream.truncate(end)
                stream.seek(end)
            original_begin = sum(commit['counts']['parent_rows'] for commit in state['commits'])
            with (parent / 'input/train_candidates.jsonl').open('rb') as source:
                for part in binding['parts'][len(state['commits']):]:
                    commit = append_block(source, part, streams, original_begin)
                    state['commits'].append(commit)
                    original_begin += commit['counts']['parent_rows']
                    durable_json(state_path, state)
                    print(json.dumps(dict(event='reuse_only_block', block=part['block'],
                                          committed_blocks=len(state['commits']),
                                          parent_rows=original_begin,
                                          retained_rows=sum(c['counts'].get('retained_rows', 0) for c in state['commits']))), flush=True)
        if digest(parent / 'input/train_candidates.jsonl') != binding['parent_manifest_sha256']:
            raise ValueError('parent manifest does not match its frozen whole-file receipt')
        counts, families, clusters = collections.Counter(), collections.Counter(), collections.Counter()
        for commit in state['commits']:
            counts.update(commit['counts'])
            families.update(commit['families'])
            clusters.update(commit['clusters'])
        if counts['retained_rows'] != totals['assigned_rows'] or counts['parent_rows'] != totals['candidate_rows']:
            raise ValueError('final subset coverage differs from all original upstream assignments')
        for final, partial in zip(finals, temporary):
            if partial.exists():
                partial.replace(final)
        hashes = [digest(path) for path in finals]
        created = datetime.datetime.now(datetime.timezone.utc).isoformat()
        shared = dict(created_at=created, full_pool=True, full_pool_scope='all_candidates_surviving_the_declared_upstream_complete_eligibility_filter',
                      sampling=None, eligibility_filter=FILTER,
                      parent_manifest=canonical(parent / 'input/train_candidates.jsonl'),
                      parent_manifest_sha256=binding['parent_manifest_sha256'],
                      parent_receipt_sha256=binding['parent_receipt_sha256'],
                      parent_candidate_rows=totals['candidate_rows'], excluded_incomplete_upstream_rows=totals['missing_rows'],
                      local_extracted_acoustic_results_used=False, original_order_preserved=True,
                      builder_sha256=binding['builder_sha256'])
        positions_receipt = dict(shared, status='ordered_parent_positions_prepared', rows=counts['retained_rows'],
                                 dtype='<u8', index_base=0, bytes_per_row=8,
                                 output=canonical(finals[2]), output_sha256=hashes[2],
                                 candidate_sha256=hashes[0], candidate_rows=counts['retained_rows'])
        candidate_receipt = dict(shared, status='candidate_pool_prepared', protocol='openasr_rsi_reuse_only_v1',
                                 candidate_rows=counts['retained_rows'], families=dict(families),
                                 counts=dict(parent_candidate_rows_scanned=counts['parent_rows'],
                                             excluded_incomplete_upstream_acoustic=totals['missing_rows'], candidate_rows=counts['retained_rows']),
                                 operational_manifest_contains_gt=False, audio_pcm_reverified=False,
                                 output=canonical(finals[0]), output_sha256=hashes[0],
                                 parent_positions=canonical(finals[2]), parent_positions_sha256=hashes[2],
                                 missing_artifacts=dict(cluster_assignment_rows=0, audio_embedding_rows=counts['retained_rows'],
                                                        semantic_group_rows=counts['missing_semantic_groups']),
                                 ready_for_training=False,
                                 pending=['reuse frozen embeddings for exactly these ordered candidates',
                                          'prepare semantic group metadata', 'complete current five-expert candidate predictions'])
        for name in ('source_receipt', 'source_receipt_sha256', 'source_revision_kind', 'source_shards',
                     'source_shard_hashes_verified', 'exclusions', 'audio'):
            if name in parent_receipt:
                candidate_receipt[name] = parent_receipt[name]
        assignment_receipt = dict(shared, status='full_candidate_assignments_prepared', rows=counts['retained_rows'],
                                  candidate_sha256=hashes[0], mapper=binding['mapper'], clusters=dict(clusters),
                                  output=canonical(finals[1]), output_sha256=hashes[1], parts=binding['parts'],
                                  no_text_or_gt_features=True)
        for path, receipt in zip(finals, (candidate_receipt, assignment_receipt, positions_receipt)):
            durable_json(path.with_name(path.name + '.receipt.json'), receipt)
        complete = dict(shared, status='complete', rows=counts['retained_rows'], families=dict(families),
                        artifacts=[dict(path=canonical(path), sha256=checksum,
                                        receipt_sha256=digest(path.with_name(path.name + '.receipt.json')))
                                   for path, checksum in zip(finals, hashes)])
        durable_json(work / 'COMPLETE.json', complete)
        state['phase'] = 'complete'
        durable_json(state_path, state)
        return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-run', type=Path, default=ROOT / 'runs/openasr_rsi_v2')
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'runs/openasr_rsi_reuse_only_v1')
    args = parser.parse_args()
    print(json.dumps(build(args.parent_run, args.run_dir), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
