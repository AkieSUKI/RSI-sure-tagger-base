from common import *
import re,random
from rapidfuzz.distance import Levenshtein as L
from collections import Counter,defaultdict
fit=D/'reference/dev_fit_k12_v2';contract=load(fit/'cluster_contract.json')
assert sha(fit/'dev_assignments.jsonl')==contract['assignment_sha256']['dev_assignments']
assert load(P/'subset_receipt.json')['parent_assignments_sha256']==contract['assignment_sha256']['train_assignments']
dev=index(read(D/'data/dev.jsonl'));dc=defaultdict(Counter)
for a in read(fit/'dev_assignments.jsonl'):
 r=dev.pop(a['sample_id']);assert r['pcm_sha256']==a['audio_sha256'] and r['feature_source']=='tags_test'
 dc[r['dataset']][a['cluster']]+=1
assert not dev
# No label-dependent filtering or ordering. GT edits selected by *external* Base discrepancies.
def words(x):return re.findall("[a-z0-9']+",x.lower().replace('’',"'"))
def choose(r):
 f=r['family'];gt=r['gt'].strip();b=r['base'].strip()
 if not (3<=r['duration_sec']<=15.5 and 5<=len(gt.split())<=57 and 5<=len(b.split())<=57):return
 x=words(b);y=words(gt)
 if not y or not x or max(len(x),len(y))/r['duration_sec']>4.6 or min(len(x),len(y))/r['duration_sec']<1.15:return
 dist=L.distance(x,y)
 if dist>max(2,min(7,len(y)*.28)):return
 if f=='spgispeech':
  if any(s in gt for s in ('[','<','(',']','--','...')):return
  if 'you know' in ' '.join(x) and 'you know' not in ' '.join(y):return 'sp_edit',gt
  if len(x)>len(y) and (any(x[j:j+t]==x[j+t:j+2*t] for t in (1,2,3) for j in range(len(x)-2*t+1)) or len(x)-len(y)>=2):return 'sp_repeat',gt
  if dist:return 'sp_other',gt
  return 'sp_keep',b
 if f=='librispeech':
  if dist==0:return 'libri_keep',b
  return
 name='vox' if f=='voxpopuli' else 'giga'
 if dist==0:return name+'_keep',b
 if re.search(r'\d',b) or len(y)<=len(x) or any(s in gt for s in ('<','[','(')):return
 # Keep casing and punctuation where Qwen agrees. Restore only GT insertions, so no wholesale shift to unpunctuated text.
 spans=list(re.finditer("[A-Za-z0-9'’]+",b))
 if len(spans)!=len(x):return
 adds=[(i,j,m,n) for op,i,j,m,n in L.opcodes(x,y) if op=='insert' and n-m<=4]
 if not adds:return
 text=b
 for i,j,m,n in reversed(adds):
  if i==0:text=' '.join(y[m:n]).capitalize()+' '+(text[0].lower()+text[1:] if x[0] not in ('i',"i'm","i've","i'll") else text)
  elif i==len(x):
   pos=spans[-1].end();text=text[:pos]+' '+' '.join(y[m:n])+text[pos:]
  else:
   pos=spans[i].start();text=text[:pos]+' '.join(y[m:n])+' '+text[pos:]
 return name+'_restore',text
# Insert before the common weighting and provenance block of select_train.py.
quota={'sp_edit':320,'sp_repeat':192,'sp_keep':384,'giga_know':400,'giga_rep':448,'giga_restore':480,'giga_keep':288,'vox_restore':448,'vox_keep':320,'libri_keep':304}
assert sum(quota.values())==3584,sum(quota.values())
original=choose
def rep(x):return any(x[j:j+t]==x[j+t:j+2*t] for t in (1,2,3) for j in range(len(x)-2*t+1))
def choose(r):
 f=r['family'];gt=r['gt'].strip();b=r['base'].strip()
 x=words(b);y=words(gt)
 if not x or not y or len(b.split())>55 or r['duration_sec']>15.5:return
 if f=='gigaspeech' and L.distance(x,y)<=max(1,len(x)*.15):
  if 'you know' in ' '.join(x) and 'you know' in ' '.join(y):return 'giga_know',b
  if rep(x) and rep(y):return 'giga_rep',b
 v=original(r)
 if not v:return
 k,t=v
 if k in ['sp_edit','sp_repeat']:
  # External GT must differ only by deleted words; keep the other tokens and case in the teacher style.
  if L.distance(x,y)!=len(x)-len(y):return
  spans=list(re.finditer("[A-Za-z0-9'’]+",b))
  if len(spans)!=len(x):return
  t=b
  for op,i,j,m,n in reversed(list(L.opcodes(x,y))):
   if op!='delete':continue
   start=spans[i].start();end=spans[j].start() if j<len(x) else spans[j-1].end()
   t=t[:start]+t[end:]
  t=t.strip(' ,');t=t[:1].upper()+t[1:]
  if words(t)!=y:return
 if k=='sp_other':return
 return k,t

buckets=defaultdict(list);total=0
for r in read('data/gt.jsonl'):
 total+=1;v=choose(r)
 if not v:continue
 k,t=v;r['target']=t;r['stratum']=k
 buckets[k].append(r)
assert total==load('data/pool.json')['retained']
print({k:len(v) for k,v in buckets.items()},flush=True)
members=[];stats={}
ood=['ami_cleaned','earnings22_cleaned_aa_chunked','monsoon_en_in','urgent2024','librispeech_test_other']
for k,n in quota.items():
 def priority(r):
  x,y=words(r['base']),words(r['target'])
  boundary=k.endswith('_restore') and (x[0]!=y[0] or x[-1]!=y[-1])
  return (0 if boundary else 1,h(121415,r['sample_id']))
 rows=sorted(buckets[k],key=priority)
 assert len(rows)>=n,(k,len(rows),n)
 ts=['spgispeech'] if k.startswith('sp') else ['voxpopuli_cleaned_aa']+ood[:2] if k.startswith('vox') else ood+['gigaspeech_cleaned']
 source=Counter(r['cluster'] for r in rows)
 target=[sum(dc[d][c]/sum(dc[d].values()) for d in ts)/len(ts) for c in range(12)]
 ratios=[max(.28,min(3.5,(target[c]/((source[c]+1)/(len(rows)+12)))**.65)) for c in range(12)]
 stats[k]=dict(n=n,available=len(rows),target_domains=ts,source=source,target=target,ratios=ratios)
 for r in rows[:n]:
  assert len(r['distances'])==12 and r['support']>0 and r['margin']>=0
  r['raw_w']=ratios[r['cluster']] * max(.75,min(1.25,r['support']/.15)) * (1+min(.25,r['margin']))
  r['uniform']=1.
 mean=sum(r['raw_w'] for r in rows[:n])/n
 for r in rows[:n]:r['sure']=round(r['raw_w']/mean,7)
 members+=rows[:n]
rng=random.Random(121415);rng.shuffle(members)
# Shuffle windows then bucket locally to keep lengths similar and avoid a duration curriculum.
packs=[]
for j in range(0,len(members),256):
 win=sorted(members[j:j+256],key=lambda r:r['duration_sec'])
 packs.extend(win[l:l+16] for l in range(0,len(win),16))
rng.shuffle(packs);members=sum(packs,[])
meta=index(read(D/'data/test_metadata.jsonl'));pcm={r['pcm_sha256'] for r in meta.values()};groups={g for r in meta.values() for g in r['groups']}
assert len(index(members))==len({r['pcm_float32_sha256'] for r in members})==3584
overlap=dict(sample_id=len(index(members).keys()&meta.keys()),pcm=len({r['pcm_float32_sha256'] for r in members}&pcm),parent=len({g for r in members for g in r['groups']}&groups))
assert not any(overlap.values())
lines('data/trainB.jsonl',members)
lines('data/diffB.jsonl',({k:r[k] for k in ('sample_id','pcm_float32_sha256','stratum','cluster','margin','support','raw_w','sure','uniform')} for r in members if r['sure']!=1.))
save('data/selectionB.json',dict(at=now(),overlap=overlap,metadata=sha(D/'data/test_metadata.jsonl'),dev=dc,contract=contract,source=str(P),fit=str(fit),quota=quota,stats=stats,n=len(members),hours=sum(r['duration_sec'] for r in members)/3600,families=Counter(r['family'] for r in members),changed=sum(1 for r in read('data/diffB.jsonl')),missing=0,abs_change=sum(abs(r['sure']-1) for r in members)/len(members),train_sha=sha('data/trainB.jsonl')))
print(now(),len(members))
