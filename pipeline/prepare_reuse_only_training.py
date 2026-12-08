#!/usr/bin/env python3
"""Publish lossless compressed training inputs and reuse existing audio vectors.

The staging subset is produced exclusively from upstream-complete assignments.
This step performs no model inference and never reads local acoustic extraction.
"""
from __future__ import annotations
import argparse, collections, gzip, hashlib, json, os, shutil
from pathlib import Path
import numpy as np
from rsi_data import digest, iter_rows
from prepare_openasr_acoustic_reuse import atomic, lock
from rsi_embeddings import load_catalog, load_part

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    return json.loads(Path(path).read_text())

def pack(source, destination, expected):
    destination.parent.mkdir(parents=True, exist_ok=True)
    proof = destination.with_name(destination.name+'.packing.json')
    if proof.exists():
        saved=read(proof)
        if saved['uncompressed_sha256']!=expected or digest(destination)!=saved['sha256']:
            raise ValueError('packed artifact changed')
        return saved
    temporary=destination.with_name(destination.name+'.tmp')
    checksum=hashlib.sha256()
    with source.open('rb') as incoming, temporary.open('wb') as output:
        with gzip.GzipFile(fileobj=output, mode='wb', filename='', mtime=0, compresslevel=1) as zipped:
            for data in iter(lambda: incoming.read(8<<20), b''):
                checksum.update(data); zipped.write(data)
        output.flush(); os.fsync(output.fileno())
    if checksum.hexdigest()!=expected:
        raise ValueError('staging artifact checksum differs')
    check=hashlib.sha256()
    with gzip.open(temporary,'rb') as stream:
        for data in iter(lambda:stream.read(8<<20),b''):check.update(data)
    if check.hexdigest()!=expected:raise ValueError('lossless compression verification failed')
    temporary.replace(destination)
    saved=dict(source=str(source),path=str(destination),uncompressed_sha256=expected,
               sha256=digest(destination),verified_lossless=True)
    atomic(proof,saved)
    return saved

def subset_parts(parent_catalog, positions, output, manifest, manifest_sha):
    """Share whole source parts; copy only parts intersecting the exclusion set."""
    _, parent=load_catalog(str(parent_catalog.resolve()))
    output.mkdir(parents=True,exist_ok=True)
    parts=[]; total=0
    source_rows=iter(iter_rows(manifest))
    for number,part in enumerate(parent['parts']):
        low=int(np.searchsorted(positions,part['start']))
        high=int(np.searchsorted(positions,part['start']+part['rows']))
        if low==high:continue
        offsets=np.asarray(positions[low:high]-part['start'], dtype=np.int64)
        values,ids=load_part(str(parent_catalog.resolve()),number)
        keep_ids=[ids[int(i)] for i in offsets]
        for sid in keep_ids:
            row=next(source_rows,None)
            if row is None or row['sample_id']!=sid:raise ValueError('subset embedding IDs/order differ')
        if len(offsets)==part['rows']:
            entry={key:part[key] for key in ('rows','vectors_sha256','ids_sha256')}
            for key in ('vectors','ids'):entry[key]=str((parent_catalog.parent/part[key]).resolve())
        else:
            stem=f'part-{number:06d}'
            vectors=output/(stem+'.f16'); names=output/(stem+'.ids.jsonl.gz')
            payload=values[offsets].astype('<f2').tobytes()
            ids_payload=gzip.compress((''.join(json.dumps(sid)+'\n' for sid in keep_ids)).encode(),compresslevel=1,mtime=0)
            for path,content in ((vectors,payload),(names,ids_payload)):
                expected=hashlib.sha256(content).hexdigest()
                if path.exists():
                    if digest(path)!=expected:raise ValueError('existing filtered embedding part changed')
                else:
                    temp=path.with_name(path.name+'.tmp');temp.write_bytes(content);temp.replace(path)
            entry=dict(rows=len(offsets),vectors=vectors.name,ids=names.name,
                       vectors_sha256=digest(vectors),ids_sha256=digest(names))
        entry['start']=total;entry['parent_part']=number
        parts.append(entry);total+=len(offsets)
        if number%100==0:print(json.dumps(dict(event='subset_embeddings',parent_part=number,rows=total)),flush=True)
    if total!=len(positions) or next(source_rows,None) is not None:raise ValueError('subset embedding coverage differs')
    binding=dict(parent['binding'],manifest=str(manifest),manifest_sha256=manifest_sha,expected_rows=total)
    catalog=dict(format='rsi_audio_embeddings_v1',status='complete',scope='train',rows=total,
                 dtype=parent['dtype'],dimension=parent['dimension'],parts=parts,binding=binding,
                 parent_catalog_sha256=digest(parent_catalog),model_inference_performed=False)
    atomic(output/'catalog.json',catalog)
    return catalog

def prepare(parent, staging, run):
    parent,staging,run=map(lambda p:Path(p).resolve(),(parent,staging,run))
    (run/'preparation').mkdir(parents=True,exist_ok=True)
    with lock(run/'preparation/prepare.lock'):
        stage_done=read(staging/'preparation/reuse_only_build/COMPLETE.json')
        candidate=read(staging/'input/train_candidates.jsonl.receipt.json')
        assignment=read(staging/'reference/train_assignments.jsonl.receipt.json')
        if candidate.get('local_extracted_acoustic_results_used') is not False:
            raise ValueError('subset must use upstream acoustic labels only')
        if candidate['missing_artifacts']['semantic_group_rows']:
            raise ValueError('retained candidates still require group metadata')
        positions_path=staging/'input/parent_candidate_positions.u64le'
        if digest(positions_path)!=candidate['parent_positions_sha256']:raise ValueError('subset row positions changed')
        positions=np.memmap(positions_path,dtype='<u8',mode='r')
        if len(positions)!=candidate['candidate_rows'] or np.any(positions[1:]<=positions[:-1]):
            raise ValueError('invalid subset position order')
        train=run/'input/train_candidates.jsonl.gz'; assigned=run/'reference/train_assignments.jsonl.gz'
        for source,destination,receipt in ((staging/'input/train_candidates.jsonl',train,candidate),
                                          (staging/'reference/train_assignments.jsonl',assigned,assignment)):
            packed=pack(source,destination,receipt['output_sha256'])
            updated=dict(receipt,output=str(destination),output_sha256=packed['sha256'],
                         uncompressed_sha256=packed['uncompressed_sha256'],storage_encoding='gzip',
                         staging_completion_sha256=digest(staging/'preparation/reuse_only_build/COMPLETE.json'))
            if destination==train:
                candidate=updated
            else:updated['candidate_sha256']=candidate['output_sha256']
            atomic(destination.with_name(destination.name+'.receipt.json'),updated)
            print(json.dumps(dict(event='packed_training_input',path=str(destination),bytes=destination.stat().st_size)),flush=True)
        catalog=subset_parts(parent/'embeddings/train/catalog.json',positions,run/'embeddings/train',train,candidate['output_sha256'])
        for name in ('target','target_raw'):
            destination=run/'embeddings'/name
            if not destination.exists():destination.symlink_to(parent/'embeddings'/name,target_is_directory=True)
        for name in ('projection.npz','projection.receipt.json','target_prototypes.jsonl','target_prototypes.receipt.json'):
            destination=run/'embeddings'/name
            if not destination.exists():os.link(parent/'embeddings'/name,destination)
        atomic(run/'embeddings/COMPLETE.json',dict(status='complete',train_rows=catalog['rows'],target_rows=75443,
               dimension=catalog['dimension'],model_inference_performed=False,
               train_catalog_sha256=digest(run/'embeddings/train/catalog.json'),
               target_catalog_sha256=digest(run/'embeddings/target/catalog.json')))
        metadata=run/'input/train_metadata.jsonl';metadata.write_text('')
        atomic(metadata.with_name(metadata.name+'.report.json'),dict(candidate_manifest_sha256=candidate['output_sha256'],
               output_sha256=digest(metadata),sidecar_rows=0,basis='all_retained_rows_have_parent_verified_groups'))
        atomic(run/'preparation/INPUTS_READY.json',dict(status='prepared_for_validation',rows=catalog['rows'],
               local_extracted_acoustic_results_used=False,staging_receipt_sha256=digest(staging/'preparation/reuse_only_build/COMPLETE.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent-run',type=Path,default=ROOT/'runs/openasr_rsi_v2')
    p.add_argument('--staging-run',type=Path,default=ROOT/'runs/openasr_rsi_reuse_only_v1')
    p.add_argument('--run-dir',type=Path,default=ROOT/'runs/openasr_rsi_upstream_train_v1')
    a=p.parse_args();prepare(a.parent_run,a.staging_run,a.run_dir)
