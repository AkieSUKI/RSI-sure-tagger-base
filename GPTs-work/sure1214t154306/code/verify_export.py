from common import *
from export import header
dst=W/'weights/Qwen3-ASR-1.7B-SURE';lock=load('LOCK.json');name=lock['winner']
bind=load('weights/'+name+'.json');base=Path(load('data/base_contract.json')['contract']['model'])
receipt=load(dst/'TRAINING_COMPLETE.json')
assert bind==receipt['binding'] and sha(bind['path'])==lock['models'][name]['sha']
assert load(base/'model.safetensors.index.json')==load(dst/'model.safetensors.index.json')
idx=load(dst/'model.safetensors.index.json')['weight_map']
def tensorfile(p):
 f=open(p,'rb');h,off=header(f)
 return f,h,off
def compare(a,b,k):
 left,right=a[1][k],b[1][k];assert left['shape']==right['shape'] and left['dtype']==right['dtype']
 p,q=left['data_offsets'];u,v=right['data_offsets'];n=q-p;assert v-u==n
 a[0].seek(a[2]+p);b[0].seek(b[2]+u)
 while n:
  m=min(n,2**22);x=a[0].read(m);assert len(x)==m and x==b[0].read(m),k;n-=m
 return q-p
patch=tensorfile(bind['path']);counts=collections.Counter();assert set(patch[1])<=idx.keys()
for fn in set(idx.values()):
 orig=tensorfile(base/fn);out=tensorfile(dst/fn);assert orig[1]==out[1]
 for k in sorted([k for k in idx if idx[k]==fn],key=lambda k:orig[1][k]['data_offsets'][0]):
  src=patch if k in patch[1] else orig
  counts['patched' if src==patch else 'base']+=1
  counts['bytes']+=compare(out,src,k)
assert counts['patched']==bind['tensors'] and counts['patched']+counts['base']==len(idx)
for fn in receipt['files']:
 if not fn.endswith('.safetensors'):assert sha(dst/fn)==sha(base/fn)
save('results/model_verification.json',dict(at=now(),model=name,sha=bind['sha'],mismatch=0,**counts))
print(counts,now())
