from common import *
from views import norm,slots,vote,render,risk,clean
from metrics import evaluate
from concurrent.futures import ProcessPoolExecutor
from guard import hard
pol=load('policy/BEST.json')['acoustic_gate']
def route(t,masked=False):
 if t['dataset'] in pol['scene_override']:return 'context'
 if masked:t={k:v for k,v in t.items() if k not in pol['fields']}
 if any(t.get(k) is None for k in pol['fields']):return 'consensus'
 return 'joint' if risk(t)==0 else 'consensus'
def decide(data):
 t,raw,mode=data;i=t['sample_id'];p=route(t)
 assert p==t['route']
 if mode=='mask':p=route(t,True)
 if mode=='always' and p!='context':p='joint'
 if p=='consensus':
  a=raw['R0'];base=norm(a).split()
  arrays=[slots(base,base)]+[slots(base,norm(raw[k]).split()) for k in ['pad','slow','fast']]
  txt=render(vote(list(zip(*arrays)),pol['consensus_weights']),a)
 else:txt=raw[p]
 return dict(sample_id=i,prediction=clean(txt,t,'always'),route=p)
def collect(tags,phase,small):
 raws={r['sample_id']:{'R0':r['prediction']} for r in read('data/base.jsonl') if r['sample_id'] in tags}
 for k in ('context','joint','pad','slow','fast'):
  for r in read('data/reuse_'+k+'.jsonl'):
   i=r['sample_id'];assert r['pcm']==tags[i]['pcm_sha256'];raws[i][k]=r['prediction']
 if small:return raws
 counts=collections.Counter()
 for j in range(32):
  expected={(g,i) for g,i in load(f'data/lane{j:02}.json') if int(g[0])<=phase}
  for p in sorted(Path('jobs').glob(f'c{j//2:02}*/lane{j%2}.jsonl')):
   for r in read(p):
    g=r['group']
    if int(g[0])>phase:break
    i=r['sample_id'];k=g[2:];assert r['pcm']==tags[i]['pcm_sha256'] and k not in raws[i]
    expected.remove((g,i));raws[i][k]=r['prediction'];counts[g]+=1
  assert not expected,(j,len(expected))
 save('data/verified_phase'+str(phase)+'.json',dict(counts=counts,at=now(),unique=len(raws)))
 return raws
def infer(tags,raws,version,mode,small):
 t=time.time();old=index(read(OLD/'results'/version/'predictions.jsonl'))
 with ProcessPoolExecutor(max_workers=8) as pool:
  preds=index(pool.map(decide,((v,raws[i],mode) for i,v in tags.items()),chunksize=100))
 assert all(preds[i]['prediction']==r['prediction'] for i,r in old.items())
 cfg=dict(elapsed=time.time()-t,mode=mode,routes=dict(collections.Counter(p['route'] for p in preds.values())),matched_5k=len(old))
 print(version,cfg,now(),flush=True)
 if not small:evaluate({'R10_mask':'masked','R11_always':'always'}.get(version,version),preds,cfg)
def main(phase,small=False):
 tags=index(read('data/tags.jsonl'))
 if small:
  ids=index(read(OLD/'data/tags.jsonl'));tags={i:tags[i] for i in ids}
 raws=collect(tags,phase,small)
 if phase==0 or small:infer(tags,raws,'R11','main',small)
 if phase==1 or small:
  infer(tags,raws,'R10_mask','mask',small)
  infer(tags,raws,'R11_always','always',small)
if __name__=='__main__':
 if 'small' in sys.argv:main(0,True)
 else:main(int(sys.argv[1]))
