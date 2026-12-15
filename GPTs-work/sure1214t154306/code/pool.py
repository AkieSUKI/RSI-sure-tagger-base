from common import *
import re
meta=index(read(D/'data/test_metadata.jsonl'));assert len(meta)==75443
pcms={r['pcm_sha256'] for r in meta.values()};groups={g for r in meta.values() for g in r['groups']}
assert all(r['groups'] and r['pcm_sha256'] for r in meta.values())
print(len(pcms),len(groups),flush=True)
seen=set();counts=collections.Counter();drop=collections.Counter();paths={}
with open('data/candidates.jsonl','w') as out,open('data/excluded.jsonl','w') as bad:
 for n,(r,a) in enumerate(zip(read(P/'train_predictions_1m.jsonl.gz'),read(P/'train_assignments_1m.jsonl.gz'),strict=True),1):
  i=r['sample_id'];p=r['pcm_float32_sha256'];f=r['family']
  assert a['sample_id']==i and a['pcm_float32_sha256']==p and a['cluster']==r['cluster'] and a['distances']==r['distances']
  counts[f]+=1
  if n%100000==0:print(now(),n,counts,drop,flush=True)
  if f=='gigaspeech' and int(h(43,i)[:4],16)>6500:continue
  reasons=[k for k,v in [('id',i in meta),('pcm',p in pcms),('group',bool(set(r['groups'])&groups)),('missing',not r['groups'] or not p),('dup',p in seen)] if v]
  if reasons:
   drop.update(reasons);bad.write(json.dumps([i,p,r['groups'],reasons])+'\n');continue
  if not 2<=r['duration_sec']<=17:continue
  seen.add(p)
  x={k:r[k] for k in ('sample_id','pcm_float32_sha256','groups','audio','channel_policy','preprocessing_id','start_sample_16k','end_sample_16k','family','duration_sec','source_manifest','source_record_index')}
  x.update(a);x['base']=r['experts']['qwen3_asr_1_7b_hf'];x['canary']=r['experts']['canary_qwen_2_5b']
  paths[r['source_manifest']]=r['source_manifest_sha256']
  out.write(json.dumps(x,separators=(',',':'))+'\n')
assert n==1000000
save('data/pool.json',dict(n=n,counts=counts,drop=drop,retained=len(seen),test_pcm=len(pcms),test_groups=len(groups),sources=paths,inputs={str(p):sha(p) for p in P.glob('*.jsonl.gz')}))
print(now(),len(seen),len(paths))
