from common import *
import bisect,rsi_metrics as m
start=now();seed=1214120531
dev=D/'data/dev.jsonl';audit=D/'evaluator/audit_manifest.jsonl';meta=D/'data/test_metadata.jsonl';ass=D/'reference/dev_fit_k12_v2/dev_assignments.jsonl'
src=index(read(dev));A=index(read(audit));M=index(read(meta))
E=m.DATASETS[1];bins=[2,4,6,10,15,20,30];domains=collections.defaultdict(lambda:collections.defaultdict(list))
for i,r in src.items():
 if i in A:
  assert all(A[i][k]==r[k] for k in ('dataset','audio','start','end','pcm_sha256','reference'))
  assert M[i]['pcm_sha256']==r['pcm_sha256']
  domains[r['dataset']][bisect.bisect(bins,r['duration_sec'])].append(i)
eids={i for i,r in M.items() if r['dataset']==E}
assert len(eids)==341 and eids<=src.keys()&A.keys()
q=quota({d:1 for d in domains if d!=E},5000-len(eids));q[E]=len(eids)
sel=set();strata={}
for d,parts in domains.items():
 counts={k:len(v) for k,v in parts.items()};n=quota(counts,q[d]);strata[d]=dict(total=counts,take=n)
 for k,v in parts.items():sel.update(sorted(v,key=lambda i:h(seed,i))[:n[k]])
assert len(sel)==5000 and sel>=eids
ids=[i for i in src if i in sel];tags=index(a for a in read(ass) if a['sample_id'] in sel)
for i in ids:
 assert tags[i]['audio_sha256']==src[i]['pcm_sha256'] and tags[i]['audio']==src[i]['audio']
rows=[{**src[i],**M[i]} for i in ids];units=list(m.scoring_units(rows));assert len(units)==4665
files={'dev':[src[i] for i in ids],'test':[A[i] for i in ids],'meta':[M[i] for i in ids],'tags':[{**{k:v for k,v in src[i].items() if k not in ('reference','text')},**tags[i]} for i in ids]}
for name,v in files.items():lines('data/'+name+'.jsonl',v)
save('data/freeze.json',dict(start=start,end=now(),seed=seed,quota=q,bins=bins,strata=strata,units=len(units),parents=dict(collections.Counter(M[i]['parent_id'] for i in eids)),sources=dict(collections.Counter(r.get('feature_source') for r in rows)),hours=sum(r['duration_sec'] for r in rows)/3600,source_hash={str(p):sha(p) for p in (dev,audit,meta,ass)},hashes={n:sha('data/'+n+'.jsonl') for n in files}))
print(load('data/freeze.json')['hours'],q,flush=True)
