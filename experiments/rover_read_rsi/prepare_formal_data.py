"""Prepare two frozen Q-MMR memberships with base expert hypotheses and verified 16 kHz audio."""
import argparse
import collections
import fcntl
import gzip
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from prepare_data import EXPERTS, PARTS, POOL, ROOT, SEED, SMALL, digest, expert_vote_weights, identity, rank, read_wave, records, stage
from rsi_rounds import dump, write_rows

PILOT = ROOT/'runs/rover_read_rsi_20261202'
LEGACY = SMALL/'routes/lambda07_1m_low_recovery_20261128/rounds'
ORIGINAL_SHA = ('3c0a11db3afc66385e0caa04d1239988bee4556896a3ab6a8b3b7ce9f4760080',
                '092df85e33a4bea5ac7d17d6faa1a4199cc01d605b901d13b633c8019dba0791')
IDENTITY = ('sample_id','cluster','family','dataset','split','duration_sec','pcm_float32_sha256','audio','source_audio',
            'channel_policy','preprocessing_id','start_sample_16k','end_sample_16k','source_manifest_sha256','source_receipt_sha256')
RAW_ID = re.compile(rb'"sample_id"\s*:\s*"([^"\\]+)"')


def load(path):
    return json.loads(path.read_bytes())


def copy_verified(source, target, expected):
    if digest(source)!=expected:
        raise ValueError(f'source digest mismatch: {source}')
    if target.exists():
        if digest(target)!=expected:
            raise ValueError(f'different existing destination: {target}')
        return
    temp=target.with_suffix(target.suffix+f'.{os.getpid()}.tmp')
    shutil.copyfile(source,temp)
    if digest(temp)!=expected:
        raise ValueError(f'copy digest mismatch: {target}')
    temp.replace(target)


def memberships(out):
    selected, contracts = {}, []
    for number, expected in enumerate(ORIGINAL_SHA,1):
        folder=LEGACY/f'iteration_{number:02d}'
        path=folder/'train_rsi.jsonl'
        rc=load(folder/'iteration_receipt.json')
        if rc['train_label_sha256']!=expected or digest(path)!=expected:
            raise ValueError(f'unbound legacy round {number}')
        quotas=collections.Counter()
        ids=set()
        membership=[]
        for row in records(path):
            item={k:row[k] for k in IDENTITY}
            sid=item['sample_id']
            if sid in ids or sid in selected and selected[sid]['identity']!=item:
                raise ValueError(f'duplicate or inconsistent legacy identity {sid}')
            ids.add(sid)
            selected.setdefault(sid,dict(identity=item,rounds=[]))['rounds'].append(number)
            membership.append(dict(sample_id=sid,cluster=item['cluster']))
            quotas[item['cluster']]+=1
        if quotas!={k:300 for k in range(12)}:
            raise ValueError(f'wrong selection quota {quotas}')
        frozen=out/f'formal_round{number}_ids.jsonl'
        write_rows(frozen,membership)
        contracts.append(dict(round=number,source=str(path),source_sha256=expected,rows=len(ids),
                              membership=str(frozen),membership_sha256=digest(frozen),clusters=dict(quotas)))
    if len(selected)!=5280 or sum(len(v['rounds'])==2 for v in selected.values())!=1920:
        raise ValueError('legacy round union/overlap changed')
    return selected,contracts


def collect_sources(selected,work):
    path=POOL/'train_predictions_1m.jsonl.gz'
    actual=digest(path)
    if actual!=load(POOL/'subset_receipt.json')['artifacts']['predictions']['sha256']:
        raise ValueError('million training predictions are not receipt-bound')
    expected={s.encode():s for s in selected}
    hits={}
    line_count=0
    projected=work/'source_predictions.jsonl'
    marker=work/'source_predictions.receipt.json'
    if marker.is_file():
        receipt=load(marker)
        if receipt['source_sha256']!=actual or digest(projected)!=receipt['output_sha256']:
            raise ValueError('saved projection changed')
        return {r['sample_id']:r for r in records(projected)},receipt
    with gzip.open(path,'rb') as stream:
        for line_count,line in enumerate(stream,1):
            match=RAW_ID.search(line)
            if not match:
                raise ValueError(f'invalid sample ID in prediction record {line_count}')
            sid=expected.get(match[1])
            if sid is None:
                continue
            row=json.loads(line)
            if sid in hits or {k:row[k] for k in IDENTITY}!=selected[sid]['identity'] or row['split']!='train':
                raise ValueError(f'legacy/source locator or identity mismatch {sid}')
            if set(row['experts'])!=set(EXPERTS) or any(row['expert_status'][e] not in ('ok','empty') or not isinstance(row['experts'][e],str) for e in EXPERTS):
                raise ValueError(f'incomplete five-expert decode {sid}')
            hits[sid]={**{k:row[k] for k in IDENTITY},'groups':row['groups'],'texts':row['experts'],
                       'expert_status':row['expert_status'],'selected_rounds':selected[sid]['rounds']}
    if line_count!=1000000 or hits.keys()!=selected.keys():
        raise ValueError(f'missing source IDs: {len(selected.keys()-hits.keys())}')
    write_rows(projected,hits.values())
    receipt=dict(source=str(path),source_sha256=actual,source_rows=line_count,output_sha256=digest(projected),
                 rows=len(hits),expert_names=list(EXPERTS),binding_fields=list(IDENTITY))
    dump(marker,receipt)
    return hits,receipt


def public_splits(out):
    before=PILOT/'data'
    frozen=load(before/'split_receipt.json')
    public={}
    for name in PARTS:
        path=before/f'{name}.jsonl'
        copy_verified(path,out/path.name,frozen['splits'][name]['sha256'])
        public[name]=list(records(path))
    source=before/'base_weights.json'
    copy_verified(source,out/source.name,digest(source))
    return frozen,public,load(source)


def verify_baseline(run):
    from reward_router import add, norm, score_counts, summarize
    from rsi_fusion import fuse

    source = PILOT/'validation_oracle.json'
    frozen = load(source)
    validation = run/'data/router_validation.jsonl'
    totals = {}
    count = 0
    for row in records(validation):
        texts = {e:t for e,t in row['texts'].items() if isinstance(t,str)}
        weights = norm({e:row['base_weights'][e] for e in texts})
        transcript = fuse(texts,weights)['label']
        add(totals,row['dataset'],score_counts(row['reference'],transcript))
        count += 1
    base = summarize(totals)
    if count != frozen['recordings'] or base != frozen['metrics']['base']:
        raise ValueError('base ROVER validation metrics differ from the original frozen report')
    copy_verified(source,run/'validation_oracle.json',digest(source))
    dump(run/'data_preparation/validation_baseline.json',dict(rows=count,split_sha256=digest(validation),
         original=str(source),original_sha256=digest(source),base=base))


def groups_and_bounds(sources, public):
    ids,pcm,aliases=set(),set(),set()
    for rows in public.values():
        for row in rows:
            ids.add(row['sample_id'])
            pcm.add(row['pcm_float32_sha256'])
            aliases.update(identity(row))
            aliases.add(row['group_id'])
    rows=list(sources.values())
    hashes={r['pcm_float32_sha256'] for r in rows}
    if len(hashes)!=len(rows) or ids.intersection(sources) or pcm.intersection(hashes):
        raise ValueError('overlapping or duplicate IDs or PCM')
    parents={}
    def root(k):
        parents.setdefault(k,k)
        while k!=parents[k]:
            parents[k]=parents[parents[k]]
            k=parents[k]
        return k
    for row in rows:
        a=identity(row)
        if aliases.intersection(a):
            raise ValueError(f'train and public recording/speaker intersection: {row["sample_id"]}')
        if not 0<float(row['duration_sec'])<=30:
            raise ValueError(f'unsupported duration {row["sample_id"]}')
        for k in a[1:]:
            left,right=root(a[0]),root(k)
            parents[max(left,right)]=min(left,right)
    for row in rows:
        row['group_id']=root(identity(row)[0])


def prepare(run, workers):
    out=run/'data'
    work=run/'data_preparation'
    out.mkdir(parents=True,exist_ok=True)
    work.mkdir(parents=True,exist_ok=True)
    (out/'waves').mkdir(exist_ok=True)
    def progress(phase,**fields):
        message=dict(phase=phase,unix_time=time.time(),**fields)
        dump(work/'progress.json',message)
        print(json.dumps(message),flush=True)
    if (out/'split_receipt.json').exists():
        raise SystemExit('formal data already frozen')
    progress('verifying_memberships')
    selected,contracts=memberships(out)
    dump(work/'memberships.json',contracts)
    frozen,public,weights=public_splits(out)
    verify_baseline(run)
    progress('reading_base_decodes',selected_unique=len(selected))
    sources,decodes=collect_sources(selected,work)
    if sources.keys()!=selected.keys():
        raise ValueError('saved decode projection does not cover the selected IDs')
    groups_and_bounds(sources,public)
    progress('staging_waveforms',joined=len(sources))
    keys=weights['features']
    center,spread,centroids=(np.asarray(weights[k]) for k in ('center','spread','centroids'))
    def base_weights(acoustic):
        vector=(np.asarray([acoustic[k] for k in keys])-center)/spread
        distances=np.linalg.norm(vector[None,:]-centroids,axis=1)
        return expert_vote_weights(distances.tolist(),weights['calibration'])
    for row in public['reference']:
        if base_weights(row['acoustic'])!=row['base_weights']:
            raise ValueError('frozen base weights failed reference replay')
    def stage_one(row):
        clean=stage(row,out)
        read_wave(clean)
        clean.update(selected_rounds=row['selected_rounds'],frozen_qmmr_cluster=row['cluster'],base_weights=base_weights(clean['acoustic']))
        return clean
    training=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n,clean in enumerate(pool.map(stage_one,sorted(sources.values(),key=lambda r:rank(r['sample_id']))),1):
            training.append(clean)
            if n%250==0:
                progress('staging_waveforms',joined=len(sources),verified=n)
        for _ in pool.map(read_wave,(row for rows in public.values() for row in rows)):
            pass
    path=out/'unlabeled.jsonl'
    write_rows(path,training)
    stats={name:frozen['splits'][name] for name in PARTS}
    stats['unlabeled']=dict(rows=len(training),groups=len({r['group_id'] for r in training}),
                            domains=dict(collections.Counter(r['family'] for r in training)),sha256=digest(path))
    for n in (1,2):
        actual={r['sample_id']:r['frozen_qmmr_cluster'] for r in training if n in r['selected_rounds']}
        expected={r['sample_id']:r['cluster'] for r in records(out/f'formal_round{n}_ids.jsonl')}
        if actual!=expected:
            raise ValueError(f'final membership differs from round {n}')
    receipt=dict(seed=SEED,protocol='frozen_q_mmr_3600_per_round',splits=stats,rounds=contracts,
                 training_pool=decodes,unique_training_ids=len(training),overlap_between_rounds=1920,
                 verified_train_pcm=len(training),verified_public_pcm=sum(map(len,public.values())),public_train_alias_overlap=0,
                 base_decodes=frozen['base_decodes'],base_weights_sha256=digest(out/'base_weights.json'),
                 original_public_split_receipt=dict(path=str(PILOT/'data/split_receipt.json'),sha256=digest(PILOT/'data/split_receipt.json')),
                 train_targets='Produced in each RSI round from the five expert texts and frozen router')
    dump(out/'split_receipt.json',receipt)
    progress('complete',splits={name:stats[name]['rows'] for name in stats})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    run=args.run.absolute()
    if run.resolve()==PILOT.resolve() or run.resolve().is_relative_to(LEGACY):
        raise ValueError('requires an independent formal run directory')
    run.mkdir(parents=True,exist_ok=True)
    with (run/'prepare_formal_data.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare(run,args.workers)
