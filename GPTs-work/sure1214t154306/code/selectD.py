from common import *
import random
from collections import Counter,defaultdict
source=load("data/selectionB.json")
assert sha("data/trainB.jsonl")==source['train_sha'] and not any(source['overlap'].values())
g=defaultdict(list)
for r in read('data/trainB.jsonl'):g[r['stratum']].append(r)
q=source['quota'].copy()
q.update(sp_edit=64,sp_repeat=0,giga_rep=384)
members=[]
for k,n in q.items():
 if not n:continue
 rows=sorted(g[k],key=lambda r:h(2703,r['sample_id']))[:n]
 avg=sum(r['raw_w'] for r in rows)/n
 for r in rows:r['sure']=round(r['raw_w']/avg,7)
 members.extend(rows)
assert len(members)==3072
rng=random.Random(121415);rng.shuffle(members);packs=[]
for j in range(0,len(members),256):
 win=sorted(members[j:j+256],key=lambda r:r['duration_sec'])
 packs.extend(win[l:l+16] for l in range(0,len(win),16))
rng.shuffle(packs);members=sum(packs,[])
meta=index(read(D/'data/test_metadata.jsonl'));pcm={r['pcm_sha256'] for r in meta.values()};groups={g for r in meta.values() for g in r['groups']}
assert len(index(members))==len({r['pcm_float32_sha256'] for r in members})==3072
ov=dict(sample_id=len(index(members).keys()&meta.keys()),pcm=len({r['pcm_float32_sha256'] for r in members}&pcm),parent=len({g for r in members for g in r['groups']}&groups))
assert not any(ov.values())
lines('data/trainD.jsonl',members)
lines('data/diffD.jsonl',({k:r[k] for k in ('sample_id','pcm_float32_sha256','stratum','cluster','margin','support','raw_w','sure','uniform')} for r in members if r['sure']!=1.))
info=dict(at=now(),overlap=ov,source='data/selectionB.json',parent_sha=source['train_sha'],quota=q,n=len(members),hours=sum(r['duration_sec'] for r in members)/3600,changed=sum(1 for r in read('data/diffD.jsonl')),missing=0,train_sha=sha('data/trainD.jsonl'))
save('data/selectionD.json',info)
cfg=load('data/C.json');cfg.update(file='data/trainD.jsonl',sha=info['train_sha'],steps=192,save=[192],lr=1.45e-6,warmup=12)
save('data/D.json',cfg)
save('jobs/trainD.json',[dict(name='train-d'+x,model='D'+x,config='data/D.json',type='train',weight=v) for x,v in [('s','sure'),('u','uniform')]])
print(info,cfg)
