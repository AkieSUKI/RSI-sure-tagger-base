#!/usr/bin/env python3
"""Resume frozen train embeddings with independent GPU workers.

Run plan only after the target embeddings, PCA and prototypes are complete and
all original embedding processes have stopped. Workers hold a shared build lock,
claim independent ranges, and keep exactly the original encoder/batch/projection.
The finalizer publishes the standard ordered catalog after checking every ID.
"""
from __future__ import annotations
import argparse
import contextlib
import fcntl
import gzip
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

from prepare_rsi_embeddings import (AudioEncoder, atomic_bytes, persist_part,
                                    timestamp, unit_rows, validate_parts)
from rsi_data import digest

ROOT = Path(__file__).resolve().parents[1]
PINNED = ('prepare_rsi_embeddings.py', 'rsi_audio.py', 'rsi_embeddings.py',
          'rsi_audio_attention.py')


def read(path):
    return json.loads(path.read_text())


def durable_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2)+'\n').encode())


@contextlib.contextmanager
def lock(path, shared=False, skip_busy=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        acquired = False
        try:
            fcntl.flock(stream, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            acquired = True
        except BlockingIOError:
            if not skip_busy:
                raise RuntimeError('embedding process still owns lock: '+str(path))
        try:
            yield acquired
        finally:
            if acquired:
                fcntl.flock(stream, fcntl.LOCK_UN)


def part_ids(directory, part):
    with gzip.open(directory/part['ids'], 'rt') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def scan_plan(manifest, prefix, prefix_dir, expected_rows, expected_sha, range_rows):
    """One full pass verifies the frozen prefix and partitions the remaining bytes."""
    full_hash = hashlib.sha256()
    ranges = []
    row_count = 0
    with manifest.open('rb') as stream:
        for part in prefix:
            if part['start'] != row_count:
                raise ValueError('preserved prefix row gap')
            ids = part_ids(prefix_dir, part)
            if len(ids) != part['rows']:
                raise ValueError('preserved prefix ID count mismatch')
            segment = hashlib.sha256()
            for sid in ids:
                line = stream.readline()
                if not line or not line.strip():
                    raise ValueError('blank/missing candidate row in preserved prefix')
                row = json.loads(line)
                if str(row['sample_id']) != sid:
                    raise ValueError('preserved prefix ID mismatch')
                segment.update(line)
                full_hash.update(line)
                row_count += 1
            if stream.tell() != part['source_offset'] or segment.hexdigest() != part['source_slice_sha256']:
                raise ValueError('preserved prefix source checksum/offset mismatch')
        while True:
            start = stream.tell()
            initial = row_count
            segment = hashlib.sha256()
            for _ in range(range_rows):
                line = stream.readline()
                if not line:
                    break
                if not line.strip() or not str(json.loads(line).get('sample_id', '')):
                    raise ValueError('blank/unidentified candidate row')
                segment.update(line)
                full_hash.update(line)
                row_count += 1
            if row_count == initial:
                break
            ranges.append(dict(index=len(ranges), start=initial, rows=row_count-initial,
                               offset=start, end=stream.tell(), sha256=segment.hexdigest()))
    if row_count != expected_rows or full_hash.hexdigest() != expected_sha:
        raise ValueError('frozen candidate coverage/checksum mismatch')
    return ranges


def expected_train_binding(root):
    raw = read(root/'target_raw/catalog.json')
    if raw.get('status') != 'complete' or raw['rows'] != 75443 or raw['binding']['probe_rows']:
        raise ValueError('complete full target embeddings required')
    common = {key: value for key, value in raw['binding'].items()
              if key not in ('scope', 'expected_rows', 'manifest', 'manifest_sha256')}
    receipt_path = root.parent/'input/train_candidates.jsonl.receipt.json'
    receipt = read(receipt_path)
    if not receipt.get('full_pool'):
        raise ValueError('full candidate pool receipt required')
    return dict(common, scope='train', expected_rows=receipt['candidate_rows'],
                manifest=str((root.parent/'input/train_candidates.jsonl').resolve()),
                manifest_sha256=receipt['output_sha256'], projection_sha256=digest(root/'projection.npz'),
                candidate_receipt_sha256=digest(receipt_path))


def snapshot_targets(root):
    names = ('target_raw/catalog.json', 'target/catalog.json', 'projection.npz',
             'projection.receipt.json', 'target_prototypes.jsonl', 'target_prototypes.receipt.json',
             '../reference/test_assignments.jsonl')
    result = {name: digest(root/name) for name in names}
    projected = read(root/'target/catalog.json')
    prototype = read(root/'target_prototypes.receipt.json')
    projection = read(root/'projection.receipt.json')
    if (projected.get('status') != 'complete' or projected['rows'] != 75443 or
        projected['binding']['projection_sha256'] != result['projection.npz'] or
        projection['sha256'] != result['projection.npz'] or
        projection['identity']['raw_catalog_sha256'] != result['target_raw/catalog.json'] or
        prototype['target_catalog_sha256'] != result['target/catalog.json'] or
        prototype['output_sha256'] != result['target_prototypes.jsonl'] or
        prototype['assignments_sha256'] != result['../reference/test_assignments.jsonl'] or
        prototype['rows'] != 75443 or prototype['clusters'] != 12):
        raise ValueError('target/PCA/prototype receipts inconsistent')
    return result


def verify_plan(root, plan, check_prefix=True):
    if plan['implementation_sha256'] != digest(Path(__file__)):
        raise ValueError('parallel implementation changed')
    for name, checksum in plan['binding']['code'].items():
        if digest(ROOT/'pipeline'/name) != checksum:
            raise ValueError('frozen embedding implementation changed: '+name)
    for name, checksum in plan['targets'].items():
        if digest(root/name) != checksum:
            raise ValueError('frozen target artifact changed: '+name)
    if check_prefix:
        state = root/'train/state.json'
        checksum = digest(state) if state.exists() else None
        if checksum != plan['prefix_state_sha256']:
            raise ValueError('original train checkpoint changed after parallel planning')


def plan_run(root, range_rows, part_rows):
    if part_rows % 32 or range_rows % part_rows:
        raise ValueError('part rows must be a multiple of 32; range rows must be a multiple of part rows to preserve encoder batch boundaries')
    path = root/'parallel/plan.json'
    with lock(root/'build.lock'):
        if path.exists():
            plan = read(path)
            verify_plan(root, plan)
            if plan['range_rows'] != range_rows or plan['part_rows'] != part_rows:
                raise ValueError('existing range/part size cannot change')
            return plan
        binding = expected_train_binding(root)
        targets = snapshot_targets(root)
        train = root/'train'
        train.mkdir(exist_ok=True)
        state_path = train/'state.json'
        state = read(state_path) if state_path.exists() else dict(binding=binding, rows=0, offset=0, parts=[])
        if state['binding'] != binding:
            raise ValueError('original train binding differs from frozen targets')
        dimension = read(root/'target/catalog.json')['dimension']
        validate_parts(train, state, dimension)
        ranges = scan_plan(Path(binding['manifest']), state['parts'], train,
                           binding['expected_rows'], binding['manifest_sha256'], range_rows)
        prefix_end = state['parts'][-1]['source_offset'] if state['parts'] else 0
        if state['offset'] != prefix_end:
            raise ValueError('original train checkpoint offset mismatch')
        plan = dict(format='rsi_parallel_embeddings_v1', binding=binding,
                    dimension=dimension, targets=targets, ranges=ranges,
                    prefix=state, prefix_state_sha256=digest(state_path) if state_path.exists() else None,
                    range_rows=range_rows, part_rows=part_rows,
                    implementation_sha256=digest(Path(__file__)), created_at=timestamp())
        durable_json(path, plan)
        return plan


def range_hash(manifest, spec):
    checksum = hashlib.sha256()
    with manifest.open('rb') as stream:
        stream.seek(spec['offset'])
        remaining = spec['end']-spec['offset']
        while remaining:
            data = stream.read(min(8*1024*1024, remaining))
            if not data:
                raise ValueError('candidate range truncated')
            checksum.update(data)
            remaining -= len(data)
    if checksum.hexdigest() != spec['sha256']:
        raise ValueError('candidate range checksum changed')


def encode_range(manifest, directory, spec, contract, encoder, projection, part_rows):
    """Commit bounded source ranges without copying the 17 GB manifest."""
    import numpy as np
    directory.mkdir(parents=True, exist_ok=True)
    range_hash(manifest, spec)
    state_path = directory/'state.json'
    if state_path.exists():
        state = read(state_path)
        if state['binding'] != contract:
            raise ValueError('range resume contract changed')
        validate_parts(directory, state, len(projection['components']))
    else:
        state = dict(binding=contract, rows=0, offset=spec['offset'], parts=[])
        durable_json(state_path, state)
    expected_offset = state['parts'][-1]['source_offset'] if state['parts'] else spec['offset']
    if state['offset'] != expected_offset or not spec['offset'] <= state['offset'] <= spec['end'] or state['rows'] > spec['rows']:
        raise ValueError('range checkpoint offset/row bounds mismatch')
    if (directory/'done.json').exists():
        done = read(directory/'done.json')
        if done != dict(contract=contract, state_sha256=digest(state_path), rows=spec['rows']):
            raise ValueError('completed range receipt changed')
        return state
    with manifest.open('rb') as source:
        source.seek(state['offset'])
        while state['rows'] < spec['rows']:
            ids = []
            vectors = []
            checksum = hashlib.sha256()
            count = min(part_rows, spec['rows']-state['rows'])
            while len(ids) < count:
                batch = []
                for _ in range(min(32, count-len(ids))):
                    line = source.readline()
                    if not line or not line.strip() or source.tell() > spec['end']:
                        raise ValueError('range rows exceeded planned source bounds')
                    checksum.update(line)
                    batch.append(json.loads(line))
                raw = encoder.encode(batch)
                vectors.append(unit_rows((raw-projection['mean'])@projection['components'].T))
                ids.extend(str(row['sample_id']) for row in batch)
            part = persist_part(directory, len(state['parts']), state['rows'], ids,
                                np.concatenate(vectors), source.tell(), checksum.hexdigest())
            state['parts'].append(part)
            state['rows'] += len(ids)
            state['offset'] = source.tell()
            durable_json(state_path, state)
            print(json.dumps(dict(event='parallel_embedding_part_complete', range=spec['index'],
                                  range_rows=state['rows'], global_start=spec['start'], at=timestamp())), flush=True)
    if state['offset'] != spec['end']:
        raise ValueError('range did not consume exactly its planned bytes')
    durable_json(directory/'done.json', dict(contract=contract, state_sha256=digest(state_path), rows=spec['rows']))
    return state


def check_runtime(binding, model):
    import torch
    import transformers
    from transformers.models.qwen3_asr import modeling_qwen3_asr, feature_extraction_qwen3_asr
    actual = dict(torch=torch.__version__, hip=torch.version.hip, transformers=transformers.__version__,
                  modeling_sha256=digest(Path(inspect.getfile(modeling_qwen3_asr))),
                  feature_extraction_sha256=digest(Path(inspect.getfile(feature_extraction_qwen3_asr))))
    if actual != binding['runtime']:
        raise ValueError('worker runtime differs from frozen target encoder')
    for name, checksum in binding['model'].items():
        if digest(model/name) != checksum:
            raise ValueError('worker audio model differs from frozen target encoder')


def worker(root, model, cpu_workers):
    import numpy as np
    # Shared lock permits peer workers and prevents the legacy single process.
    with lock(root/'build.lock', shared=True):
        path = root/'parallel/plan.json'
        plan = read(path)
        verify_plan(root, plan)
        check_runtime(plan['binding'], model)
        with np.load(root/'projection.npz', allow_pickle=False) as values:
            projection = {key: values[key].copy() for key in ('mean', 'components')}
        encoder = None
        try:
            for spec in plan['ranges']:
                directory = root/'parallel/blocks'/f'{spec["index"]:06d}'
                with lock(directory/'worker.lock', skip_busy=True) as owned:
                    if not owned:
                        continue
                    contract = dict(plan_sha256=digest(path), range=spec)
                    if (directory/'done.json').exists():
                        state = read(directory/'state.json')
                        done = read(directory/'done.json')
                        if state['binding'] != contract or done != dict(contract=contract, state_sha256=digest(directory/'state.json'), rows=spec['rows']):
                            raise ValueError('committed range receipt changed')
                        continue
                    if encoder is None:
                        encoder = AudioEncoder(model, plan['binding']['batch_size'], cpu_workers)
                    encode_range(Path(plan['binding']['manifest']), directory, spec, contract,
                                 encoder, projection, plan['part_rows'])
        finally:
            if encoder is not None:
                encoder.close()


def final_parts(root, plan):
    parts = [dict(p) for p in plan['prefix']['parts']]
    for spec in plan['ranges']:
        directory = root/'parallel/blocks'/f'{spec["index"]:06d}'
        state_path = directory/'state.json'
        state = read(state_path)
        done = read(directory/'done.json')
        contract = dict(plan_sha256=digest(root/'parallel/plan.json'), range=spec)
        if (state['binding'] != contract or state['rows'] != spec['rows'] or state['offset'] != spec['end'] or
            done != dict(contract=contract, state_sha256=digest(state_path), rows=spec['rows'])):
            raise ValueError('incomplete/inconsistent range: '+str(spec['index']))
        validate_parts(directory, state, plan['dimension'])
        for part in state['parts']:
            merged = dict(part, start=part['start']+spec['start'])
            for key in ('vectors', 'ids'):
                merged[key] = os.path.relpath(directory/part[key], root/'train')
            parts.append(merged)
    return parts


def finalize(root):
    with lock(root/'build.lock'):
        plan = read(root/'parallel/plan.json')
        verify_plan(root, plan, check_prefix=False)
        published = root/'parallel/COMPLETE.json'
        if published.exists():
            done = read(published)
            for name, checksum in done['files'].items():
                if digest(root/name) != checksum:
                    raise ValueError('published parallel embedding artifact changed')
            return done
        # A previous finalizer may have committed state before its publication
        # receipt; permit precisely the deterministic state it would produce.
        parts = final_parts(root, plan)
        binding = plan['binding']
        state = dict(binding=binding, rows=binding['expected_rows'],
                     offset=Path(binding['manifest']).stat().st_size, parts=parts)
        current_path = root/'train/state.json'
        current_sha = digest(current_path) if current_path.exists() else None
        if current_sha != plan['prefix_state_sha256'] and (not current_path.exists() or read(current_path) != state):
            raise ValueError('original train checkpoint changed after planning')
        validate_parts(root/'train', state, plan['dimension'])
        # Validate every output ID and every committed source slice in final order.
        remaining = scan_plan(Path(binding['manifest']), parts, root/'train',
                              binding['expected_rows'], binding['manifest_sha256'], plan['range_rows'])
        if remaining:
            raise ValueError('merged embedding catalog does not cover the complete pool')
        catalog = dict(format='rsi_audio_embeddings_v1', status='complete', scope='train',
                       rows=state['rows'], dimension=plan['dimension'], dtype='<f2', parts=parts,
                       binding=binding, parallel_plan_sha256=digest(root/'parallel/plan.json'),
                       finished_at=timestamp())
        durable_json(current_path, state)
        durable_json(root/'train/catalog.json', catalog)
        complete = dict(status='complete', target_catalog_sha256=digest(root/'target/catalog.json'),
                        train_catalog_sha256=digest(root/'train/catalog.json'), target_rows=75443,
                        train_rows=state['rows'], dimension=plan['dimension'], completed_at=timestamp())
        durable_json(root/'COMPLETE.json', complete)
        done = dict(status='complete', files={name: digest(root/name) for name in
                    ('train/state.json', 'train/catalog.json', 'COMPLETE.json')}, completed_at=timestamp())
        durable_json(published, done)
        return done


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('plan', 'worker', 'finalize'))
    p.add_argument('--run-dir', type=Path, default=ROOT/'runs/openasr_rsi_v2')
    p.add_argument('--model', type=Path, default=Path('/hpc_stor01/home/tao.liu01/english_curation/models/Qwen3-ASR-1.7B-hf'))
    p.add_argument('--range-rows', type=int, default=32768)
    p.add_argument('--part-rows', type=int, default=2048)
    p.add_argument('--cpu-workers', type=int, default=10)
    a = p.parse_args()
    if min(a.range_rows, a.part_rows, a.cpu_workers) < 1 or a.cpu_workers > 12:
        p.error('range/part sizes must be positive; CPU workers must be 1..12')
    root = a.run_dir.resolve()/'embeddings'
    if a.command == 'plan':
        plan = plan_run(root, a.range_rows, a.part_rows)
        print(json.dumps(dict(preserved_rows=plan['prefix']['rows'], remaining_ranges=len(plan['ranges']))), flush=True)
    elif a.command == 'worker':
        worker(root, a.model.resolve(), a.cpu_workers)
    else:
        print(json.dumps(finalize(root)), flush=True)


if __name__ == '__main__':
    main()
