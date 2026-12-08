#!/usr/bin/env python3
"""Inventory and export hash-bound acoustic evidence for the full RSI pool.

All upstream trees are read-only. The inventory selects original dataset ranges
inside published archives, then reads only the overlapping sealed base chunks.
It never adopts upstream ASR text, semantic/text embeddings or admission labels.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import contextlib
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tarfile
import time
import uuid

from openasr_acoustic import MODELS, compact_labels
from rsi_data import digest

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/hpc_stor01/home/tao.liu01/codes/asr/sure-tagger/workspace/runs')
DATASETS = ('ds2025052215089RMP', 'ds202505221508TRBF', 'ds202610101924J1HG',
            'dslocal67470BEE70A', 'ds202506041408M15U', 'ds202509051659J3SV',
            'ds2026100811560U4W', 'ds2025052214344J8A')
LEGACY_SOURCES = ('aispeech_phy_en_librispeech_train_other_500',
                  'aispeech_phy_en_librispeech_train_clean_360',
                  'aispeech_phy_en_librispeech_train_clean_100',
                  'aispeech_phy_spgispeech_train', 'aispeech_phy_gigaspeech_train_hotword',
                  'aispeech_phy_voxpopuli_en', 'aispeech_phy_amicorpus', 'aispeech_phy_Earnings22')


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)


@contextlib.contextmanager
def lock(path):
    import fcntl
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def source_ranges(task, target_members, target_legacy):
    """Translate archive members into exact base-row ranges in physical order."""
    offset = 0; ranges = []
    if task['kind'] == 'tar':
        if not set(task['members']).intersection(target_members):
            return []
        path = Path(task['path']); stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (task['bytes'], task['mtime_ns']):
            raise ValueError('source archive stat differs from frozen catalog: ' + str(path))
        seen = set()
        with tarfile.open(path, 'r:') as archive:
            for member in archive:
                if not (member.name.startswith('merged/') and member.name.endswith('.jsonl.gz')):
                    continue
                if member.name not in task['members'] or member.name in seen:
                    raise ValueError('unrecognized/duplicate source archive member')
                seen.add(member.name)
                count = task['members'][member.name]
                if member.name in target_members:
                    ranges.append((offset, offset + count))
                offset += count
        if seen != set(task['members']):
            raise ValueError('missing source archive members')
    elif task['kind'] == 'reuse':
        for item in task['files']:
            count = item['records']
            if Path(item['path']).resolve() in target_legacy:
                ranges.append((offset, offset + count))
            offset += count
    else:
        raise ValueError('unsupported source task kind')
    if offset != task['records']:
        raise ValueError('source task row count differs from its member inventory')
    return ranges


def overlap_ranges(ranges, start, end):
    return [(max(a, start)-start, min(b, end)-start) for a, b in ranges if max(a, start) < min(b, end)]


def inventory(args):
    source = args.base_run.resolve(); labels = args.label_run.resolve(); legacy = args.legacy_run.resolve()
    output = args.work_dir.resolve(); output.mkdir(parents=True, exist_ok=True)
    paths = [source/'source_tasks.json', source/'TRAINING_INPUT_CATALOG.json', labels/'shards.json',
             legacy/'frozen_inventory.json', legacy/'shards.json', args.candidate_receipt]
    binding = {str(p.resolve()): digest(p) for p in paths}
    binding['code'] = digest(Path(__file__))
    with lock(output/'inventory.lock'):
        if (output/'reuse_plan.json').exists():
            saved = read(output/'reuse_plan.json')
            if saved['binding'] != binding:
                raise ValueError('acoustic inventory source/code contract changed')
            return saved
        wanted = {int(s['index']) for s in read(labels/'shards.json')
                  if s['source_shard'].split('__')[0] in set(args.datasets)}
        members = {'merged/%06d.jsonl.gz' % i for i in wanted}
        legacy_ids = {d['ds_id'] for d in read(legacy/'frozen_inventory.json')['datasets_details']
                      if d.get('source') in LEGACY_SOURCES}
        legacy_files = {(legacy/'merged'/('%06d.jsonl.gz' % s['index'])).resolve()
                        for s in read(legacy/'shards.json') if s['dataset_id'] in legacy_ids}
        tasks = read(source/'source_tasks.json')
        catalog = read(source/'TRAINING_INPUT_CATALOG.json')
        by_task = {x['task']: x for x in catalog['source_tasks']}
        selected = []
        def inspect(task):
            ranges = source_ranges(task, members, legacy_files)
            if not ranges:
                return []
            task_id = task['index']; cat = by_task[task_id]; base_path = source/'base/done'/('%06d.json' % task_id)
            if digest(base_path) != cat['input_manifest_sha256']:
                raise ValueError('base task manifest hash changed')
            base = read(base_path)
            if base['records'] != task['records'] or base['source_task_sha256'] != task['task_sha256']:
                raise ValueError('base/source task contract differs')
            chunks = []; start = 0
            for chunk in base['chunks']:
                end = start + chunk['records']; selected_ranges = overlap_ranges(ranges, start, end)
                if selected_ranges:
                    chunks.append(dict(chunk, source_task_sha256=base['source_task_sha256'],
                                       base_manifest_sha256=cat['input_manifest_sha256'],
                                       source_row_start=start, selected_ranges=selected_ranges))
                start = end
            if start != base['records']:
                raise ValueError('base chunk coverage differs')
            return chunks
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.inventory_workers) as executor:
            for i, chunks in enumerate(executor.map(inspect, tasks)):
                selected.extend(chunks)
                if i % 100 == 0:
                    print(json.dumps({'event':'reuse_inventory','tasks_checked':i+1,'selected_chunks':len(selected)}), flush=True)
        receipt = read(args.candidate_receipt)
        if receipt.get('full_pool') is not True or receipt.get('status') != 'candidate_pool_prepared':
            raise ValueError('expected completed full candidate receipt')
        result = {'version':1, 'binding':binding, 'base_run':str(source), 'datasets':args.datasets,
                  'candidate_receipt':str(args.candidate_receipt.resolve()),
                  'candidate_rows':receipt['candidate_rows'], 'candidate_sha256':receipt['output_sha256'],
                  'selected_chunks':selected, 'selected_source_rows':sum(sum(b-a for a,b in x['selected_ranges']) for x in selected),
                  'base_rows_to_read':sum(x['records'] for x in selected),
                  'scope':'Potential acoustic reuse; candidate coverage requires exact decoded float32 hash joins',
                  'created_at':time.time()}
        atomic(output/'reuse_plan.json', result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('binding','selected_chunks')}), flush=True)
        return result


def read_result(base_run, root, done):
    name = done.get('output_file', 'results.jsonl.gz')
    if name not in ('results.jsonl.gz', 'results.jsonl.zst'):
        raise ValueError('unrecognized upstream result filename')
    raw = (root/name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != done['output_sha256']:
        raise ValueError('upstream model output checksum mismatch')
    encoding = done.get('output_encoding', 'gzip')
    if encoding == 'gzip':
        payload = gzip.decompress(raw)
    elif encoding == 'zstd':
        tool = base_run/'compression_tool'; proof = read(tool/'MANIFEST.json')
        for filename, entry in proof['files'].items():
            if digest(tool/filename) != entry['sha256']:
                raise ValueError('unverified upstream decompressor')
        env = dict(os.environ); env['LD_LIBRARY_PATH'] = str(tool/'lib') + ':' + env.get('LD_LIBRARY_PATH', '')
        payload = subprocess.run([str(tool/'zstd'), '-q', '-c', '-d'], input=raw,
                                 capture_output=True, check=True, env=env).stdout
    else:
        raise ValueError('unrecognized result encoding')
    if 'uncompressed_sha256' in done and (len(payload) != done['uncompressed_bytes'] or
                                         hashlib.sha256(payload).hexdigest() != done['uncompressed_sha256']):
        raise ValueError('decompressed upstream result checksum mismatch')
    return [json.loads(line) for line in payload.splitlines()]


def load_added(base_run, chunk, model):
    key = '%06d_%06d' % (chunk['task'], chunk['part']); root = base_run/'results'/model/key
    manifest = root/'done.json'
    if not manifest.exists():
        return None, {'status':'pending'}
    manifest_bytes = manifest.read_bytes(); done = json.loads(manifest_bytes)
    if done.get('input_sha256') != chunk['sha256'] or done['records'] != chunk['records']:
        raise ValueError('model result belongs to another input chunk')
    rows = read_result(base_run, root, done)
    if [r['index'] for r in rows] != list(range(chunk['records'])):
        raise ValueError('model result row order differs')
    proof = {'manifest':str(manifest), 'manifest_sha256':hashlib.sha256(manifest_bytes).hexdigest(),
             'output_sha256':done['output_sha256'], 'model_config':done.get('model_config')}
    repair = base_run/'repairs'/model/key
    if (repair/'done.json').exists():
        repaired = read(repair/'done.json')
        if repaired['input_sha256'] != chunk['sha256'] or repaired['original_sha256'] != done['output_sha256']:
            raise ValueError('model repair belongs to another input/output')
        data = (repair/'repaired.json').read_bytes()
        if hashlib.sha256(data).hexdigest() != repaired['repair_sha256']:
            raise ValueError('model repair checksum mismatch')
        seen = set()
        for row in json.loads(data):
            i = row['index']
            if type(i) is not int or not 0 <= i < len(rows) or i in seen:
                raise ValueError('invalid duplicate repair row')
            seen.add(i); rows[i] = row
        proof['repair_sha256'] = repaired['repair_sha256']
    return rows, proof


def export_chunk(base_run, chunk, path, plan_hash, code_hash):
    done_path = path.with_suffix('.done.json')
    with lock(path.with_suffix('.lock')):
        if done_path.exists():
            done = read(done_path)
            if (done['plan_sha256'], done['code_sha256']) != (plan_hash, code_hash) or digest(path) != done['output_sha256']:
                raise ValueError('existing acoustic reuse chunk changed')
            return done
        raw = Path(chunk['path']).read_bytes()
        if len(raw) != chunk['bytes'] or hashlib.sha256(raw).hexdigest() != chunk['sha256']:
            raise ValueError('base acoustic chunk checksum differs')
        rows = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
        if len(rows) != chunk['records']:
            raise ValueError('base acoustic chunk row count differs')
        added = {}; evidence = {}
        for model in ('dass', 'recrir'):
            added[model], evidence[model] = load_added(base_run, chunk, model)
        selected = {i for a,b in chunk['selected_ranges'] for i in range(a,b)}
        temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
        counts = {'rows':0, 'complete_acoustic_rows':0, 'missing_float32_hash_rows':0}
        model_missing = {m:0 for m in MODELS}
        with temp.open('wb') as stream:
            with gzip.GzipFile(fileobj=stream, mode='wb', filename='', mtime=0, compresslevel=1) as packed:
                for i, row in enumerate(rows):
                    if i not in selected:
                        continue
                    locator = row['source_locator']
                    if locator != {'task':chunk['task'], 'row':chunk['source_row_start']+i,
                                   'source_task_sha256':chunk['source_task_sha256']}:
                        raise ValueError('base acoustic source row locator mismatch')
                    item = compact_labels(row, {m:values[i] for m,values in added.items() if values is not None})
                    item['source_row'] = locator['row']
                    counts['rows'] += 1
                    counts['missing_float32_hash_rows'] += int(item['pcm_float32_sha256'] is None)
                    counts['complete_acoustic_rows'] += int(not item['missing_models'] and not item['missing_cpu_fields'] and item['pcm_float32_sha256'] is not None)
                    for model in item['missing_models']:
                        model_missing[model] += 1
                    packed.write((json.dumps(item,separators=(',',':'),allow_nan=False)+'\n').encode())
            stream.flush(); os.fsync(stream.fileno())
        temp.replace(path)
        done = dict(counts, missing_models=model_missing, source=chunk, added_model_evidence=evidence,
                    plan_sha256=plan_hash, code_sha256=code_hash, output=str(path), output_sha256=digest(path))
        atomic(done_path, done)
        return done


def export(args):
    work = args.work_dir.resolve(); plan_path = work/'reuse_plan.json'; plan = read(plan_path)
    plan_hash = digest(plan_path); base_run = Path(plan['base_run'])
    code_hash = {p.name:digest(p) for p in (Path(__file__), Path(__file__).with_name('openasr_acoustic.py'))}
    parts = work/'reuse_parts'; parts.mkdir(exist_ok=True)
    totals = {'rows':0,'complete_acoustic_rows':0,'missing_float32_hash_rows':0,'chunks':0}
    selected = [(i,c) for i,c in enumerate(plan['selected_chunks']) if i % args.worker_count == args.worker_index]
    def one(value):
        i, chunk = value
        return export_chunk(base_run, chunk, parts/('%06d.jsonl.gz' % i), plan_hash, code_hash)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.io_workers) as executor:
        for done in executor.map(one, selected):
            for key in ('rows','complete_acoustic_rows','missing_float32_hash_rows'):
                totals[key] += done[key]
            totals['chunks'] += 1
            if totals['chunks'] % 100 == 0:
                print(json.dumps(dict(event='acoustic_reuse_export',worker=args.worker_index,**totals)), flush=True)
    atomic(work/('export_worker_%03d.json'%args.worker_index),dict(totals,plan_sha256=plan_hash,worker_count=args.worker_count))
    print(json.dumps(totals),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=('inventory','export'))
    p.add_argument('--work-dir',type=Path,default=ROOT/'runs/openasr_rsi_v2/acoustic')
    p.add_argument('--base-run',type=Path,default=RUNS/'rover_full_training_20261031')
    p.add_argument('--label-run',type=Path,default=RUNS/'english_rover_selection4_20261030')
    p.add_argument('--legacy-run',type=Path,default=RUNS/'english_acoustic_full_20261017')
    p.add_argument('--candidate-receipt',type=Path,default=ROOT/'runs/openasr_rsi_v2/input/train_candidates.jsonl.receipt.json')
    p.add_argument('--datasets',nargs='+',default=list(DATASETS));p.add_argument('--inventory-workers',type=int,default=4)
    p.add_argument('--worker-index',type=int,default=0);p.add_argument('--worker-count',type=int,default=1);p.add_argument('--io-workers',type=int,default=2)
    a=p.parse_args()
    if not 0 <= a.worker_index < a.worker_count or a.inventory_workers < 1 or a.io_workers < 1:p.error('invalid worker count/index')
    inventory(a) if a.action=='inventory' else export(a)

if __name__=='__main__':main()
