from common import *
import random
from collections import Counter,defaultdict
assert sha('data/trainB.jsonl')==load('data/selectionB.json')['train_sha']
assert sha('data/train.jsonl')==load('data/selection.json')['train_sha']
b=index(read('data/trainB.jsonl'));a=index(read('data/train.jsonl'))
g=defaultdict(list);rng=random.Random(121415)
for r in b.values():g[r['stratum']].append(r)
q=dict(sp_edit=192,sp_keep=256,giga_know=384,giga_rep=384,giga_restore=416,vox_restore=416,libri_keep=192,giga_keep=160,vox_keep=160)
assert sum(q.values())==2560
singles=[]
for k,n in q.items():
 rows=sorted(g[k],key=lambda r:h(2704,r['sample_id']))[:n]
 assert len(rows)==n
 singles+=rows
extra=defaultdict(list)
for i,x in a.items():
 if i not in b and x['family']=='spgispeech' and 7.5<=x['duration_sec']<=14 and len(x['base'].split())<52:extra[x['stratum']].append(x)
pairs=[];sources=singles.copy()
for k,n in [('sp_edit',160),('sp_repeat',160)]:
 pool=sorted(extra[k],key=lambda r:h(2704,r['sample_id']))[:n]
 pairs+=pool
second=sorted(extra['sp_other'],key=lambda r:h(2704,r['sample_id']))[:320]
assert len(pairs)==len(second)==320
long=[]
for j,(r,t) in enumerate(zip(pairs,second)):
 if j%2:r,t=t,r
 sources.extend((r,t))
 long.append(dict(sample_id='pair-'+h(2704,(r['sample_id'],t['sample_id'])),stratum='long_keep',components=[r['sample_id'],t['sample_id']],target=r['base'].strip()+' '+t['base'].strip(),duration_sec=r['duration_sec']+t['duration_sec'],raw_w=(r['raw_w']+t['raw_w'])/2,uniform=1.))
assert len(index(sources))==len({r['pcm_float32_sha256'] for r in sources})==3200
meta=index(read(D/'data/test_metadata.jsonl'));dev={r['sample_id'] for r in read(D/'data/dev.jsonl')}
assert dev<=meta.keys() and len(meta)==75443 and len(dev)==74617
pcm={r['pcm_sha256'] for r in meta.values()};groups={g for r in meta.values() for g in r['groups']}
ov=dict(sample_id=len(index(sources).keys()&meta.keys()),pcm=len({r['pcm_float32_sha256'] for r in sources}&pcm),parent=len({g for r in sources for g in r['groups']}&groups))
assert not any(ov.values())
lines('data/sourcesE.jsonl',sources)
for k in list(q)+['long_keep']:
 rows=[r for r in singles+long if r['stratum']==k]
 avg=sum(r['raw_w'] for r in rows)/len(rows)
 for r in rows:r['sure']=round(r['raw_w']/avg,7)
packs=[]
for group in [singles,long]:
 rng.shuffle(group)
 for j in range(0,len(group),256):
  win=sorted(group[j:j+256],key=lambda r:r['duration_sec'])
  packs.extend(win[l:l+16] for l in range(0,len(win),16))
rng.shuffle(packs);members=sum(packs,[])
assert len(members)==2880 and all(len(p)==16 for p in packs)
lines('data/trainE.jsonl',members)
lines('data/diffE.jsonl',({k:r[k] for k in ('sample_id','components','pcm_float32_sha256','stratum','cluster','margin','support','raw_w','sure','uniform') if k in r} for r in members if r['sure']!=1.))
info=dict(at=now(),overlap=ov,sources_sha=sha('data/sourcesE.jsonl'),quota=dict(q,long_keep=320),n=len(members),hours=sum(r['duration_sec'] for r in members)/3600,changed=sum(1 for r in read('data/diffE.jsonl')),missing=0,train_sha=sha('data/trainE.jsonl'))
save('data/selectionE.json',info)
cfg=load('data/B.json');cfg.update(file='data/trainE.jsonl',sha=info['train_sha'],sources=info['sources_sha'],steps=180,save=[180],lr=1.15e-6,warmup=12)
save('data/E.json',cfg)
save('jobs/trainE.json',[dict(name='train-e'+x,model='E'+x,config='data/E.json',type='train',weight=v) for x,v in [('s','sure'),('u','uniform')]])
print(info,cfg)
