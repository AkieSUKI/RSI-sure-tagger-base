from common import *
import random,re
from collections import Counter,defaultdict
assert sha('data/trainB.jsonl')==load('data/selectionB.json')['train_sha']
g=defaultdict(list)
def words(s):return re.findall("[a-z0-9']+",s.lower().replace('’',"'"))
for r in read('data/trainB.jsonl'):
 k=r['stratum'];a=r['base'].strip();t=r['target'].strip()
 if k not in ('sp_edit','giga_know') or not re.search(r'\byou know\b',a,re.I):continue
 if k=='sp_edit':
  if ' '.join(words(a)).replace('you know','').split()!=words(t):continue
  if len(words(a))!=len(words(t))+2:continue
  alt=a
 else:
  alt=re.sub(r'\byou know\b[, ]*','',a,count=1,flags=re.I).strip()
 if not alt or alt==t:continue
 r['foil']=alt;g[k].append(r)
q=dict(sp_edit=208,giga_know=304)
members=[]
for k,n in q.items():
 rows=sorted(g[k],key=lambda r:h(2705,r['sample_id']))[:n]
 assert len(rows)==n,(k,len(rows))
 avg=sum(r['raw_w'] for r in rows)/n
 for r in rows:r['sure']=round(r['raw_w']/avg,7)
 members+=rows
rng=random.Random(121415);rng.shuffle(members);packs=[]
for j in range(0,len(members),256):
 win=sorted(members[j:j+256],key=lambda r:r['duration_sec'])
 packs.extend(win[l:l+16] for l in range(0,len(win),16))
rng.shuffle(packs);members=sum(packs,[])
meta=index(read(D/'data/test_metadata.jsonl'));pcm={r['pcm_sha256'] for r in meta.values()};groups={g for r in meta.values() for g in r['groups']}
assert len(index(members))==len({r['pcm_float32_sha256'] for r in members})==512
ov=dict(sample_id=len(index(members).keys()&meta.keys()),pcm=len({r['pcm_float32_sha256'] for r in members}&pcm),parent=len({g for r in members for g in r['groups']}&groups))
assert not any(ov.values())
lines('data/trainG.jsonl',members)
lines('data/diffG.jsonl',({k:r[k] for k in ('sample_id','pcm_float32_sha256','stratum','cluster','margin','support','raw_w','sure','uniform')} for r in members if r['sure']!=1.))
info=dict(at=now(),overlap=ov,source='data/selectionB.json',quota=q,n=len(members),hours=sum(r['duration_sec'] for r in members)/3600,changed=sum(1 for r in read('data/diffG.jsonl')),missing=0,train_sha=sha('data/trainG.jsonl'))
save('data/selectionG.json',info)
cfg=load('data/B.json');cfg.update(file='data/trainG.jsonl',sha=info['train_sha'],steps=32,save=[32],lr=2.4e-6,warmup=3,focus=3)
save('data/G.json',cfg)
save('jobs/trainG.json',[dict(name='train-g'+x,model='G'+x,config='data/G.json',type='train',weight=v) for x,v in [('s','sure'),('u','uniform')]])
print(info,cfg)
