#!/usr/bin/env python3
"""Join exact acoustic identities and map every candidate to frozen medoids.

The SQLite index contains acoustic evidence only. Incomplete candidates are
written to a genuine extraction worklist; they never receive dummy assignments.
Every candidate block is independently resumable and retains original ordering.
"""
from __future__ import annotations
import argparse
import collections
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import uuid
import zlib

from openasr_acoustic import (CPU_FIELDS, MODELS, MODEL_FIELDS, FrozenMapper,
                              field, missing_models, put, valid_field, waveform_hash)
from prepare_openasr_acoustic_reuse import atomic, lock, read
from rsi_data import digest

ROOT = Path(__file__).resolve().parents[1]


def payload(data):
    return zlib.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),level=1)


def equivalent(left, right):
    if isinstance(left,(int,float)) and not isinstance(left,bool) and isinstance(right,(int,float)):
        return abs(float(left)-float(right)) <= 1e-5 * max(1,abs(left),abs(right))
    if isinstance(left,list) and isinstance(right,list):
        return len(left)==len(right) and all(equivalent(a,b) for a,b in zip(left,right))
    if isinstance(left,dict) and isinstance(right,dict):
        return left.keys()==right.keys() and all(equivalent(left[k],right[k]) for k in left)
    return left==right


def merge_evidence(old, new):
    if abs(old['duration_sec']-new['duration_sec'])>0.001:
        raise ValueError('same decoded audio hash has contradictory durations')
    merged=copy.deepcopy(old);conflicts=set(old.get('conflicting_models',[]))
    for model in MODELS:
        old_good=model not in missing_models(old['tags'],old['model_status'])
        new_good=model not in missing_models(new['tags'],new['model_status'])
        if old_good and new_good:
            if any(not equivalent(field(old['tags'],p),field(new['tags'],p)) for p in MODEL_FIELDS[model]):
                conflicts.add(model)
        elif new_good:
            for path in MODEL_FIELDS[model]:put(merged['tags'],path,field(new['tags'],path))
            merged['model_status'][model]=new['model_status'][model]
    for path in CPU_FIELDS:
        if not valid_field(path,field(merged['tags'],path)) and valid_field(path,field(new['tags'],path)):
            put(merged['tags'],path,field(new['tags'],path))
    for model in conflicts:merged['model_status'][model]='conflicting_reuse_requires_recompute'
    merged['conflicting_models']=sorted(conflicts)
    merged['evidence_refs']=list(dict.fromkeys([*old['evidence_refs'],*new['evidence_refs']]))
    merged['missing_models']=missing_models(merged['tags'],merged['model_status'])
    merged['missing_cpu_fields']=[p for p in CPU_FIELDS if not valid_field(p,field(merged['tags'],p))]
    return merged


def connect(path, readonly=False):
    path=Path(path).resolve()
    if readonly:return sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
    db=sqlite3.connect(path);db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
    db.execute('PRAGMA cache_size=-524288')
    db.execute('CREATE TABLE IF NOT EXISTS evidence(key BLOB PRIMARY KEY, value BLOB NOT NULL) WITHOUT ROWID')
    db.execute('CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    return db


def index(args):
    work=args.work_dir.resolve();plan=read(work/'reuse_plan.json');sha=digest(work/'reuse_plan.json')
    binding={'plan_sha256':sha,'code_sha256':digest(Path(__file__))}
    with lock(work/'reuse_index.lock'):
        db=connect(work/'reuse_index.sqlite3')
        try:
            old=db.execute("SELECT value FROM state WHERE key='binding'").fetchone()
            if old and json.loads(old[0])!=binding:raise ValueError('reuse index contract changed')
            if not old:db.execute("INSERT INTO state VALUES('binding',?)",(json.dumps(binding),));db.commit()
            prior=db.execute("SELECT value FROM state WHERE key='progress'").fetchone()
            state=json.loads(prior[0]) if prior else {'next_part':0,'records_indexed':0,'missing_hash':0,'duplicates':0}
            for i in range(state['next_part'],len(plan['selected_chunks'])):
                path=work/'reuse_parts'/('%06d.jsonl.gz'%i);done=read(path.with_suffix('.done.json'))
                if done['plan_sha256']!=sha or digest(path)!=done['output_sha256']:raise ValueError('reuse export checksum/plan differs')
                rows=[json.loads(line) for line in gzip.open(path,'rt')]
                if len(rows)!=done['rows']:raise ValueError('reuse export count differs')
                db.execute('BEGIN IMMEDIATE')
                for row in sorted(rows,key=lambda x:x.get('pcm_float32_sha256') or ''):
                    checksum=row.get('pcm_float32_sha256')
                    if not checksum:state['missing_hash']+=1;continue
                    key=bytes.fromhex(checksum);row['evidence_refs']=[f'{i}:{row.pop("source_row")}']
                    previous=db.execute('SELECT value FROM evidence WHERE key=?',(key,)).fetchone()
                    if previous:row=merge_evidence(json.loads(zlib.decompress(previous[0])),row);state['duplicates']+=1
                    db.execute('INSERT OR REPLACE INTO evidence VALUES(?,?)',(key,payload(row)))
                    state['records_indexed']+=1
                state['next_part']=i+1
                db.execute("INSERT OR REPLACE INTO state VALUES('progress',?)",(json.dumps(state),));db.commit()
                if i%100==0:print(json.dumps(dict(event='acoustic_index',**state)),flush=True)
            state['complete']=True
            db.execute("INSERT OR REPLACE INTO state VALUES('progress',?)",(json.dumps(state),));db.commit()
            atomic(work/'reuse_index.done.json',dict(binding,**state))
        finally:db.close()


def candidate_blocks(run):
    work=run/'input/candidate-build-state'
    db=connect(work/'identity.sqlite3',readonly=True)
    try:state=json.loads(db.execute("SELECT value FROM checkpoint WHERE key='state'").fetchone()[0])
    finally:db.close()
    if state['phase']!='complete':raise ValueError('candidate pool is not complete')
    begin=0
    for i,chunk in enumerate(state['chunks']):
        end=chunk[0]['end'];yield i,begin,end,chunk[0]['sha256'];begin=end


def read_block(path,start,end,expected):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as stream:
        stream.seek(start)
        while stream.tell()<end:
            data=stream.readline()
            if not data or stream.tell()>end:raise ValueError('candidate checkpoint span is not newline-aligned')
            checksum.update(data);yield json.loads(data)
    if checksum.hexdigest()!=expected:raise ValueError('candidate block differs from committed checksum')


def map_block(args, value):
    run=args.run_dir.resolve();work=args.work_dir.resolve();i,start,end,checksum=value
    dest=work/'candidate_parts'/('%06d'%i);dest.mkdir(parents=True,exist_ok=True)
    mapper=FrozenMapper(args.reference_dir)
    binding=dict(candidate_block_sha256=checksum,index_receipt_sha256=digest(work/'reuse_index.done.json'),
                 mapper=mapper.binding,code_sha256={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name('openasr_acoustic.py'))})
    with lock(dest/'part.lock'):
        if (dest/'done.json').exists():
            done=read(dest/'done.json')
            if done['binding']!=binding:raise ValueError('candidate acoustic block binding changed')
            for name,sha in done['files'].items():
                if digest(dest/name)!=sha:raise ValueError('candidate acoustic block output changed')
            return done
        db=connect(work/'reuse_index.sqlite3',readonly=True)
        counts=collections.Counter();missing=collections.Counter();clusters=collections.Counter()
        names=('assignments.jsonl.gz','missing.jsonl.gz')
        temps={name:dest/(name+'.'+uuid.uuid4().hex+'.tmp') for name in names}
        try:
            with gzip.open(temps[names[0]],'wt',compresslevel=1) as assigned,gzip.open(temps[names[1]],'wt',compresslevel=1) as absent:
                for pos,row in enumerate(read_block(run/'input/train_candidates.jsonl',start,end,checksum)):
                    counts['candidate_rows']+=1;key=waveform_hash(row)
                    found=db.execute('SELECT value FROM evidence WHERE key=?',(bytes.fromhex(key),)).fetchone() if key else None
                    evidence=json.loads(zlib.decompress(found[0])) if found else None
                    if evidence:
                        needed=missing_models(evidence['tags'],evidence['model_status'])
                        missing_cpu=[p for p in CPU_FIELDS if not valid_field(p,field(evidence['tags'],p))]
                    else:needed=list(MODELS);missing_cpu=list(CPU_FIELDS)
                    if not needed and not missing_cpu:
                        result=mapper.assign(row,evidence);result['candidate_position_in_block']=pos
                        result['acoustic_evidence_refs']=evidence['evidence_refs']
                        assigned.write(json.dumps(result,separators=(',',':'))+'\n');counts['assigned_rows']+=1;clusters[result['cluster']]+=1
                    else:
                        record={'candidate':row,'candidate_position_in_block':pos,'needed_models':needed,
                                'missing_cpu_fields':missing_cpu,'reused_acoustic':evidence}
                        absent.write(json.dumps(record,separators=(',',':'))+'\n');counts['missing_rows']+=1
                        for model in needed:missing[model]+=1
            for name,temp in temps.items():
                with temp.open('rb') as stream:os.fsync(stream.fileno())
                temp.replace(dest/name)
            done={'block':i,'binding':binding,'counts':dict(counts),'missing_models':dict(missing),
                  'clusters':dict(clusters),'files':{name:digest(dest/name) for name in names}}
            atomic(dest/'done.json',done)
            return done
        finally:
            db.close()
            for temp in temps.values():temp.unlink(missing_ok=True)


def map_candidates(args):
    work=args.work_dir.resolve()
    if not read(work/'reuse_index.done.json')['complete']:raise ValueError('reuse index incomplete')
    totals=collections.Counter();missing=collections.Counter()
    for value in candidate_blocks(args.run_dir):
        if value[0]%args.worker_count!=args.worker_index:continue
        done=map_block(args,value);totals.update(done['counts']);missing.update(done['missing_models'])
        print(json.dumps(dict(event='acoustic_candidate_block',block=value[0],**dict(totals),missing_models=dict(missing))),flush=True)
    atomic(work/('map_worker_%03d.json'%args.worker_index),{'counts':dict(totals),'missing_models':dict(missing),'worker_count':args.worker_count})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('index','map'))
    p.add_argument('--run-dir',type=Path,default=ROOT/'runs/openasr_rsi_v2');p.add_argument('--work-dir',type=Path,default=ROOT/'runs/openasr_rsi_v2/acoustic')
    p.add_argument('--reference-dir',type=Path,default=ROOT/'runs/openasr_rsi_v2/reference');p.add_argument('--worker-index',type=int,default=0);p.add_argument('--worker-count',type=int,default=1)
    a=p.parse_args()
    if not 0<=a.worker_index<a.worker_count:p.error('invalid worker count/index')
    index(a) if a.action=='index' else map_candidates(a)

if __name__=='__main__':main()
