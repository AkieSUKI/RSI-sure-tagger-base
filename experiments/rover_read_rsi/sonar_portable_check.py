"""Bind a small batch of unequal lengths to official CPU embeddings, then compare."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import numpy as np
from rsi_rounds import dump, sha


def make_anchors(run):
    root=run/'sonar_portable'
    dst=root/'anchors.sqlite'
    if dst.is_file(): return
    baseline=next((run/'sonar_assets').glob('vectors-*-fp32-v1.sqlite'))
    tmp=dst.with_suffix('.partial')
    with sqlite3.connect(root/'features.sqlite',timeout=60) as feat, sqlite3.connect(baseline,timeout=60) as ref, sqlite3.connect(tmp) as out:
        out.execute('create table if not exists anchors(k text primary key,n int,v blob,cpu blob)')
        feature_keys=list(feat.execute('select k,n from inputs where n>1'))
        for prefix,targets in [('a',[75,140,215]),('t',[5,15,30])]:
            available=set(k for k, in ref.execute('select k from vectors where k like ?',(prefix+'%',)))
            candidates=[(k,n) for k,n in feature_keys if k in available]
            for target in targets:
                k,n=min(candidates,key=lambda p:(abs(target-p[1]),p[0]))
                candidates=[p for p in candidates if p[1]!=n]
                v,=feat.execute('select v from inputs where k=?',(k,)).fetchone()
                gold,=ref.execute('select v from vectors where k=?',(k,)).fetchone()
                out.execute('insert or replace into anchors values(?,?,?,?)',(k,n,v,gold))
    tmp.replace(dst)


def compare(model,path):
    prefix='t' if model.kind=='text' else 'a'
    with sqlite3.connect(path) as db:
        records=list(db.execute('select n,v,cpu from anchors where k like ? order by n',(prefix+'%',)))
    if len(records)!=3 or len({r[0] for r in records})!=3: raise ValueError('incomplete anchors')
    vecs=model.encode([(n,v) for n,v,_ in records])
    gold=np.stack([np.frombuffer(v,'<f4') for _,_,v in records])
    metrics=dict(cosines=(vecs*gold).sum(1).tolist(),max_abs=np.abs(gold-vecs).max(1).tolist(),lengths=[r[0] for r in records])
    print('official SONAR parity',model.kind,metrics,flush=True)
    if not np.isfinite(vecs).all() or min(metrics['cosines'])<0.99999 or max(metrics['max_abs'])>0.0005:
        raise ValueError('portable encoder differs from the official FP32 SONAR model')
    return metrics


if __name__=='__main__':
    import torch
    from sonar_portable_encoder import Encoder
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    a=p.parse_args()
    run=a.run.resolve()
    torch.set_num_threads(4)
    make_anchors(run)
    root=run/'sonar_portable'
    results={}
    for kind in ('text','speech'):
        results[kind]=compare(Encoder(root,kind,'cpu'),root/'anchors.sqlite')
    dump(root/'cpu_parity.json',dict(metrics=results,encoder_sha256=sha(Path(__file__).with_name('sonar_portable_encoder.py')),
          anchors_sha256=sha(root/'anchors.sqlite'),models_sha256=sha(root/'models.json')))
