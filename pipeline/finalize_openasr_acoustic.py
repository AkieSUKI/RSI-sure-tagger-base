#!/usr/bin/env python3
"""Publish ordered full-pool assignments only after every required real tag exists."""
from __future__ import annotations
import argparse
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import uuid

from map_openasr_acoustic import candidate_blocks, read_block
from openasr_acoustic import CPU_FIELDS, MODELS, FrozenMapper, compact_labels, field, put, valid_field
from prepare_openasr_acoustic_reuse import atomic, lock, read
from rsi_data import digest

ROOT=Path(__file__).resolve().parents[1]


def rows(path):
    with gzip.open(path,'rt') as stream:
        for line in stream:
            yield json.loads(line)


def model_results(work,part,model):
    directory=work/'extracted'/model/part.name
    if not (directory/'done.json').exists():return {},None
    done=read(directory/'done.json');path=directory/'results.jsonl.gz'
    if done['contract']['input_sha256']!=read(part/'done.json')['files']['missing.jsonl.gz']:
        raise ValueError('model extraction belongs to a different missing worklist')
    if digest(path)!=done['output_sha256']:raise ValueError('model extraction output checksum differs')
    result={}
    for row in rows(path):
        pos=row['candidate_position_in_block']
        if pos in result:raise ValueError('duplicate model extraction position')
        if row['status']!='ok' or row['model']!=model or not row['pcm_reverified']:
            raise ValueError('unverified/failed acoustic extraction')
        result[pos]=row
    if len(result)!=done['rows']:raise ValueError('model extraction count differs')
    return result,digest(directory/'done.json')


def finalize_part(args,part,mapper,block):
    parent=read(part/'done.json');target=part/'final_assignments.jsonl.gz';done_path=part/'final.done.json'
    if done_path.exists():
        done=read(done_path)
        if done['mapper']!=mapper.binding or done['parent_sha256']!=digest(part/'done.json') or done['finalizer_code_sha256']!=digest(Path(__file__)) or digest(target)!=done['output_sha256']:
            raise ValueError('completed assignment part changed')
        return done
    for name,expected in parent['files'].items():
        if digest(part/name)!=expected:raise ValueError('candidate acoustic worklist changed')
    ready={row['candidate_position_in_block']:row for row in rows(part/'assignments.jsonl.gz')}
    missing={row['candidate_position_in_block']:row for row in rows(part/'missing.jsonl.gz')}
    if len(ready)!=parent['counts'].get('assigned_rows',0) or len(missing)!=parent['counts'].get('missing_rows',0) or set(ready)&set(missing):
        raise ValueError('candidate acoustic positions overlap or duplicate')
    extracted={};proofs={}
    for model in (*MODELS,'cpu'):
        extracted[model],proofs[model]=model_results(args.work_dir,part,model)
    counts=collections.Counter();temp=target.with_name(target.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with gzip.open(temp,'wt',compresslevel=1) as stream:
            _,start,end,checksum=block
            for pos,candidate in enumerate(read_block(args.run_dir/'input/train_candidates.jsonl',start,end,checksum)):
                if pos in ready:
                    result=ready[pos]
                    if result['sample_id']!=candidate['sample_id'] or result['pcm_float32_sha256']!=candidate['pcm_float32_sha256']:
                        raise ValueError('reused assignment candidate identity differs')
                elif pos in missing:
                    entry=missing[pos]
                    if entry['candidate']!=candidate:raise ValueError('missing worklist candidate differs')
                    evidence=entry['reused_acoustic'] or {'pcm_float32_sha256':candidate['pcm_float32_sha256'],'duration_sec':candidate['duration_sec'],'tags':{},'model_status':{}}
                    for model in (*entry['needed_models'],'cpu'):
                        value=extracted[model].get(pos)
                        if value is None:
                            if model=='cpu':continue
                            raise ValueError(f'{candidate["sample_id"]} still lacks real {model} extraction')
                        if value['sample_id']!=candidate['sample_id'] or value['pcm_float32_sha256']!=candidate['pcm_float32_sha256']:
                            raise ValueError('model extraction waveform identity differs')
                        for key,item in value['features'].items():put(evidence['tags'],key,item)
                        for key,item in value['cpu_features'].items():put(evidence['tags'],key,item)
                        evidence['model_status'][model]='ok'
                    result=mapper.assign(candidate,evidence)
                else:raise ValueError('candidate lacks both assignment and extraction worklist')
                result.pop('candidate_position_in_block',None)
                # Detailed waveform/model provenance remains in the bound part receipts.
                result.pop('acoustic_evidence_refs',None)
                stream.write(json.dumps(result,separators=(',',':'))+'\n');counts[str(result['cluster'])]+=1
        total=sum(counts.values())
        if total!=parent['counts']['candidate_rows']:raise ValueError('final assignment block count differs')
        with temp.open('rb') as stream:os.fsync(stream.fileno())
        temp.replace(target)
        done={'rows':total,'clusters':dict(counts),'mapper':mapper.binding,'parent_sha256':digest(part/'done.json'),
              'extraction_receipts':proofs,'output_sha256':digest(target),'finalizer_code_sha256':digest(Path(__file__))}
        atomic(done_path,done);return done
    finally:temp.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=ROOT/'runs/openasr_rsi_v2');p.add_argument('--work-dir',type=Path,default=ROOT/'runs/openasr_rsi_v2/acoustic')
    p.add_argument('--reference-dir',type=Path,default=ROOT/'runs/openasr_rsi_v2/reference');p.add_argument('--output',type=Path,default=ROOT/'runs/openasr_rsi_v2/reference/train_assignments.jsonl')
    a=p.parse_args();a.run_dir=a.run_dir.resolve();a.work_dir=a.work_dir.resolve();a.reference_dir=a.reference_dir.resolve();a.output=a.output.resolve();a.output.parent.mkdir(parents=True,exist_ok=True)
    with lock(a.work_dir/'finalize.lock'):
        mapper=FrozenMapper(a.reference_dir);parts=[];counts=collections.Counter();total=0
        for block in candidate_blocks(a.run_dir):
            part=a.work_dir/'candidate_parts'/('%06d'%block[0]);done=finalize_part(a,part,mapper,block)
            parts.append({'path':str(part/'final_assignments.jsonl.gz'),'receipt_sha256':digest(part/'final.done.json'),'sha256':done['output_sha256']});counts.update(done['clusters']);total+=done['rows']
        candidate=read(a.run_dir/'input/train_candidates.jsonl.receipt.json')
        if total!=candidate['candidate_rows']:raise ValueError('full assignment count differs from candidate pool')
        temp=a.output.with_name(a.output.name+'.'+uuid.uuid4().hex+'.tmp');checksum=hashlib.sha256()
        try:
            with temp.open('wb') as out:
                for part in parts:
                    with gzip.open(part['path'],'rb') as source:
                        for data in iter(lambda:source.read(8<<20),b''):out.write(data);checksum.update(data)
                out.flush();os.fsync(out.fileno())
            receipt={'status':'full_candidate_assignments_prepared','rows':total,'full_pool':True,'sampling':None,
                     'candidate_sha256':candidate['output_sha256'],'mapper':mapper.binding,'clusters':dict(counts),
                     'output':str(a.output),'output_sha256':checksum.hexdigest(),'parts':parts,
                     'acoustic_reuse_plan_sha256':digest(a.work_dir/'reuse_plan.json'),'no_text_or_gt_features':True}
            if a.output.exists():
                if digest(a.output)!=checksum.hexdigest():raise FileExistsError('existing assignment output differs')
            else:temp.replace(a.output)
            atomic(a.output.with_suffix(a.output.suffix+'.receipt.json'),receipt)
            print(json.dumps({k:v for k,v in receipt.items() if k!='parts'}),flush=True)
        finally:temp.unlink(missing_ok=True)

if __name__=='__main__':main()
