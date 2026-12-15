from common import *
from rsi_data import groups,source_paths,sample_ids
start=now();seed=1214120532
receipt=load(P/'subset_receipt.json');assert receipt['rows']==receipt['target_rows']==10**6
files={k:P/Path(v['path']).name for k,v in receipt['artifacts'].items()}
for k,p in files.items():assert sha(p)==receipt['artifacts'][k]['sha256'],k
save('data/pool_verified.json',dict(directory=str(P),receipt=receipt,verified=now()))
ev=[a|b for a,b in zip(read('data/tags.jsonl'),read('data/meta.jsonl'),strict=True)]
ids=set.union(*map(sample_ids,ev));pcm={x['pcm_sha256'] for x in ev};gp=set.union(*map(groups,ev));paths=set.union(*map(source_paths,ev))
assert all(groups(r) and r['pcm_sha256'] for r in ev)
C=collections.Counter;counts=C();fams=C();clus=C();drop=C();bins=collections.defaultdict(list);seen=set()
for n,(r,a) in enumerate(zip(read(files['candidates']),read(files['assignments']),strict=True)):
 i=r['sample_id'];p=r['pcm_float32_sha256'];assert i==a['sample_id'] and i not in seen and p==a['pcm_float32_sha256'] and p and len(a['distances'])==12
 seen.add(i);g=groups(r);assert g
 f=r['family'];k=str(a['cluster']);s=f+'|'+k;counts[s]+=1;fams[f]+=1;clus[k]+=1
 bad=[key for key,b in [('id',sample_ids(r)&ids),('pcm',p in pcm),('group',gp&g),('path',paths&source_paths(r))] if b]
 if bad:drop.update(bad);continue
 bins[s].append((h(seed,i),n))
 if n%100000==0:print(n,now(),drop,flush=True)
assert len(seen)==1000000 and fams==receipt['subset_families'] and clus==receipt['subset_clusters']
q={s:1+n for s,n in quota({k:v-1 for k,v in counts.items()},50000-len(counts)).items()};take={n for k,v in bins.items() for _,n in sorted(v)[:q[k]]};assert len(take)==50000
del seen,bins
out={};dur=C();nsel=C()
for n,(r,a) in enumerate(zip(read(files['candidates']),read(files['assignments']),strict=True)):
 if n not in take:continue
 i=r['sample_id'];s=r['family']+'|'+str(a['cluster']);dur[s]+=r['duration_sec'];nsel[s]+=1
 assert not (sample_ids(r)&ids or groups(r)&gp or paths&source_paths(r) or r['pcm_float32_sha256'] in pcm)
 out[i]=r|a
assert dict(nsel)==q,(nsel,q)
lines('data/train50k.jsonl',out.values())
save('data/pool.json',dict(start=start,end=now(),seed=seed,rows=len(out),hours=sum(dur.values())/3600,sha256=sha('data/train50k.jsonl'),parent_counts=counts,selected=q,seconds=dur,excluded=drop,final_overlap=dict(id=0,pcm=0,group=0,path=0)))
print('pool',now(),flush=True)
pred={}
for n,r in enumerate(read(files['predictions'])):
 i=r['sample_id']
 if i in out:
  assert i not in pred and r['pcm_float32_sha256']==out[i]['pcm_float32_sha256']
  pred[i]=r
assert pred.keys()==out.keys() and n+1==1000000
lines('data/train_experts.jsonl',(pred[i] for i in out))
save('data/experts_join.json',dict(coverage=len(pred),sha256=sha('data/train_experts.jsonl'),end=now()))
