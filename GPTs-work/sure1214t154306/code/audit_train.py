from common import *
from collections import Counter
meta=index(read(D/'data/test_metadata.jsonl'));dev={x['sample_id'] for x in read(D/'data/dev.jsonl')}
assert len(dev)==74617 and dev<=meta.keys()
inputs={k:index(read(f'data/train{k}.jsonl')) for k in ('','B','D','G')}
inputs['E']=index(read('data/sourcesE.jsonl'))
joined={**inputs['E'],**inputs[''],**inputs['B'],**inputs['D']};wanted=set(joined);matches=0
for x in read(P/'train_candidates_1m.jsonl.gz'):
 i=x['sample_id']
 if i not in wanted:continue
 for db in inputs.values():
  if i not in db:continue
  r=db[i]
  assert all(r[k]==x[k] for k in ['audio','start_sample_16k','end_sample_16k','groups','family','pcm_float32_sha256','source_manifest','source_record_index']) and x['split']=='train'
 matches+=1;wanted.remove(i)
assert not wanted
out={}
for tag,rows in [('A160',list(inputs[''].values())[:2560]),('A384',list(inputs[''].values())),('BC224',list(inputs['B'].values())),('D192',list(inputs['D'].values())),('G32',list(inputs['G'].values()))]:
 counts=Counter(x['cluster'] for x in rows);weights=Counter()
 for r in rows:weights[r['cluster']]+=r['sure']
 gap=.5*sum(abs(counts[c]/len(rows)-weights[c]/sum(weights.values())) for c in counts)
 rec=dict(n=len(rows),hours=sum(r['duration_sec'] for r in rows)/3600,changed=sum(r['sure']!=r['uniform'] for r in rows),mad=sum(abs(r['sure']-1.) for r in rows)/len(rows),tv=gap,counts=counts,weighted=weights,family=Counter(r['family'] for r in rows),strata=Counter(r['stratum'] for r in rows),parents=len({g for r in rows for g in r['groups']}))
 for part,ids in [('test',meta.keys()),('dev',dev)]:
  pcm={meta[i]['pcm_sha256'] for i in ids};groups={g for i in ids for g in meta[i]['groups']}
  rec[part]=dict(sample_id=sum(r['sample_id'] in ids for r in rows),pcm=sum(r['pcm_float32_sha256'] in pcm for r in rows),parent=sum(bool(set(r['groups'])&groups) for r in rows))
  assert not any(rec[part].values())
 out[tag]=rec
rows=list(read('data/trainE.jsonl'));src=inputs['E'];seen=set()
counts=Counter();weights=Counter()
for r in rows:
 ids=r.get('components',[r['sample_id']])
 for i in ids:
  assert i not in seen;seen.add(i)
  k=src[i]['cluster'];counts[k]+=1/len(ids);weights[k]+=r['sure']/len(ids)
assert seen==src.keys() and len(seen)==3200 and len(rows)==2880
gap=.5*sum(abs(counts[c]/len(rows)-weights[c]/sum(weights.values())) for c in counts)
rec=dict(n=len(rows),sources=len(src),hours=sum(x['duration_sec'] for x in rows)/3600,changed=sum(r['sure']!=1 for r in rows),mad=sum(abs(r['sure']-1.) for r in rows)/len(rows),tv=gap,counts=counts,weighted=weights,family=Counter(r['family'] for r in src.values()),strata=Counter(r['stratum'] for r in rows),parents=len({g for r in src.values() for g in r['groups']}))
for part,ids in [('test',meta.keys()),('dev',dev)]:
 pcm={meta[i]['pcm_sha256'] for i in ids};groups={g for i in ids for g in meta[i]['groups']}
 rec[part]=dict(sample_id=sum(i in ids for i in src),pcm=sum(r['pcm_float32_sha256'] in pcm for r in src.values()),parent=sum(bool(set(r['groups'])&groups) for r in src.values()))
 assert not any(rec[part].values())
out['E180']=rec
save('data/train_audit.json' ,dict(at=now(),unique=matches,raw=str(P/'train_candidates_1m.jsonl.gz'),overlap=out))
print(now(),matches,{k:(r['n'],r['tv'],r['parents']) for k,r in out.items()})
