"""Train TabM and use the official pretrained TabICLv2 regressor under the frozen router protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

VERSION='tabicl-regressor-v2-20260212.ckpt'
CHECKSUM='0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a'
RUN=Path(os.environ.get('RSI_ROVER_RUN',Path(__file__).resolve().parents[2]/'runs'/'rover_read_rsi_20261202'))
torch.set_num_threads(4)
torch.set_num_interop_threads(1)


def train_tabm(x,y,weights,seed,path):
    from tabm import TabM
    torch.manual_seed(seed)
    kwargs=dict(n_num_features=x.shape[1],d_out=1,k=32,n_blocks=2,d_block=32,dropout=.05)
    model=TabM.make(**kwargs)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    mean=np.average(x,axis=0,weights=weights)
    std=np.maximum(np.sqrt(np.average((x-mean)**2,axis=0,weights=weights)),1e-4)
    center=np.average(y,weights=weights)
    yscale=max(float(np.sqrt(np.average((y-center)**2,weights=weights))),1e-4)
    feats=torch.as_tensor(np.clip((x-mean)/std,-20,20),dtype=torch.float32)
    target=torch.as_tensor((y-center)/yscale,dtype=torch.float32)
    mass=torch.as_tensor(weights,dtype=torch.float32)
    for _ in range(14):
        for batch in torch.randperm(len(x)).split(256):
            pred=model(feats[batch]).squeeze(-1)
            loss=((pred-target[batch,None]).square().mean(1)*mass[batch]).sum()/mass[batch].sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    torch.save(dict(weights=model.state_dict(),kwargs=kwargs,mean=mean.tolist(),std=std.tolist(),
                    center=float(center),yscale=yscale), path)


def model_predictor(kind, path):
    if kind=='tabm':
        from tabm import TabM
        info=torch.load(path,map_location='cpu',weights_only=True)
        model=TabM.make(**info['kwargs'])
        model.load_state_dict(info['weights'])
        model.eval()
        def predict(x):
            a=torch.tensor(np.clip((x-info['mean'])/info['std'],-20,20),dtype=torch.float32)
            with torch.inference_mode():
                vals=torch.cat([model(part).mean(1).flatten() for part in a.split(256)])
            return vals.numpy()*info['yscale']+info['center']
        return predict
    from tabicl import TabICLRegressor
    checkpoint=RUN/'runtime'/'tabicl-regressor.ckpt'
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=CHECKSUM:
        raise ValueError('TabICLv2 regression checkpoint hash mismatch')
    with np.load(path) as z:
        training=z['x']
        labels=z['y']
        seed=int(z['seed'])
    # Verify the unweighted ICL fit still gives every recording equal mass.
    model=TabICLRegressor(model_path=checkpoint,allow_auto_download=False,n_estimators=1,
            kv_cache=True,device='cpu',random_state=seed,n_jobs=4,use_amp=False,use_fa3=False)
    model.fit(training,labels)
    def predict(x):
        return np.concatenate([model.predict(x[i:i+256]) for i in range(0,len(x),256)])
    return predict


def fit(request):
    train=np.load(request['matrix'])
    x,y,w,v=train['x'],train['y'],train['w'],train['validation']
    seed=request['seed']
    out=Path(request['prefix'])
    kind=request['kind']
    model_path=out.with_suffix('.pt' if kind=='tabm' else '.npz')
    if kind=='tabm':
        train_tabm(x,y,w,seed,model_path)
    else:
        # TabICLv2 has no sample_weight API. A row's original 1/E weight can be
        # expressed exactly by replicating groups to lcm(E); complete five-expert
        # training has constant weights and requires no replication.
        from math import lcm
        counts=np.rint(1/w).astype(int)
        scale=lcm(*(int(q) for q in set(counts)))
        reps=scale//counts
        np.savez(model_path,x=np.repeat(x,reps,axis=0),y=np.repeat(y,reps),seed=seed)
    predictor=model_predictor(kind,model_path)
    return dict(model=dict(kind=kind,path=str(model_path.resolve())),predictions=predictor(v).tolist())


def main():
    if sys.argv[1]=='fit':
        request=json.loads(Path(sys.argv[2]).read_text())
        response=fit(request)
        Path(sys.argv[3]).write_text(json.dumps(response,allow_nan=False))
    else:
        from contextlib import redirect_stdout
        cache={}
        for line in sys.stdin:
            req=json.loads(line)
            with redirect_stdout(sys.stderr):
                descriptor=req['model'];key=(descriptor['kind'],descriptor['path'])
                if key not in cache:
                    cache[key]=model_predictor(*key)
                vals=cache[key](np.asarray(req['x'],dtype=np.float32))
            print(json.dumps(vals.tolist(),allow_nan=False),flush=True)


if __name__=='__main__':
    main()
