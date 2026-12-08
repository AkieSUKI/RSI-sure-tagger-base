"""Precompute independent CPU table models for an in-flight formal router fit.

The main fit's existing cache key is the only way it can consume these results.
Nothing here writes to the fitting process's output or changes its model order.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
from advanced_bridge import train_advanced, RUNTIME
from reward_router import active,feature_rows,reference_state,state,table
from rsi_rounds import dump,sha,source_for,split_rows


def compute(run,iteration,directory,modes):
    dest=run/f'round{iteration}/router'
    preflight=json.loads((directory/'base_request.json').read_bytes())
    seed=preflight['seed']
    if (not (run/'formal_protocol.json').is_file() or str(Path(preflight['prefix']).resolve().parent)!=str(dest.resolve())
            or not Path(preflight['prefix']).name.startswith('base_features_')
            or RUNTIME.resolve()!=(run/'runtime').resolve()):
        raise ValueError('Wrong formal run, cache, or router')
    with np.load(directory/'base.npz') as baseline:
        baseline={k:baseline[k] for k in baseline.files}
    with (dest/'training_rows.jsonl').open() as stream:
        train=[json.loads(line) for line in stream]
    def matrix(mode):
        return np.asarray([r['features'][mode] for r in train],dtype=np.float32)
    y=np.asarray([r['delta'] for r in train],dtype=np.float32)
    w=np.asarray([r['sample_weight'] for r in train])
    x=matrix('base_features')
    def same(a,b):
        return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    for key,val in (('x',x),('y',y),('w',w)):
        if not same(val,baseline[key]):
            raise ValueError(f'Training data differ from active fitting process: {key}')
    source=source_for(run,iteration)
    reference=split_rows(source,'reference',True)
    validation=split_rows(source,'router_validation',True)
    experts=sorted(set().union(*(set(active(r)) for r in reference)))
    ref=reference_state(reference,experts,12,seed)
    saved={r['expert']:r['qc'] for r in train}
    choices=[(tau,table(ref,alpha,beta)) for alpha,beta,tau in [(20.,3.,1.),(5.,1.,2.),(40.,5.,.6)]]
    matches=[(tau,t) for tau,t in choices if t==saved]
    if len(matches)!=1:
        raise ValueError('Reference table does not uniquely match the published training features')
    tau,t=matches[0]
    art=dict(reference=ref,tau=tau,table=t,base_table=table(ref,20,3))
    states=[state(r,art) for r in validation]
    def valid(mode):
        return np.asarray([features for r,st in zip(validation,states)
                    for features in feature_rows(r,art,st,mode).values()],dtype=np.float32)
    if not same(valid('base_features'),baseline['validation']):
        raise ValueError('Validation matrix differs from live fit; no warm model written')
    dump(directory/'verified_matrices.json',dict(base_sha256=sha(directory/'base.npz'),training_sha256=sha(dest/'training_rows.jsonl'),
         source=str(source),seed=seed,modes=modes,train_rows=len(x),validation_rows=len(baseline['validation'])))
    def fit(mode):
        local=directory/mode
        local.mkdir(exist_ok=True)
        if (dest/(mode+'_tabiclv2.log')).exists():
            return dict(mode=mode,skipped='both fits already started')
        start=time.monotonic()
        result=train_advanced(matrix(mode),y,w,valid(mode),mode,local,seed)
        rec=dict(mode=mode,models=[{'kind':m['kind'],'sha256':m['sha256']} for m in result],
                 seconds=time.monotonic()-start)
        dump(local/'precompute.json',rec)
        return rec
    with ThreadPoolExecutor(max_workers=len(modes)) as pool:
        results=list(pool.map(fit,modes))
    dump(directory/'results.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--round',type=int,choices=(1,2),required=True)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--modes',nargs='+',choices=('sonar','read','sonar_read'),required=True)
    a=p.parse_args()
    if not 1<=len(set(a.modes))==len(a.modes)<=3: p.error('distinct modes required')
    compute(a.run.absolute(),a.round,a.directory.resolve(),a.modes)
