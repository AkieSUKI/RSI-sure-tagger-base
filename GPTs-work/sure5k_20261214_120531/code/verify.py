from common import *
import rsi_metrics as m
from concurrent.futures import ProcessPoolExecutor
from rsi_data import groups,sample_ids,source_paths
def check(n):
 path=Path('results')/n;r=load(path/'metrics.json');pred=index(read(path/'predictions.jsonl'))
 assert list(pred)==list(ev) and sha(path/'predictions.jsonl')==r['sha']
 z=m.score(list(ev.values()),pred)
 for k in ['edits','items','reference_words','per_dataset','macro_wer_9_datasets','micro_wer']:assert z[k]==r[k],(n,k)
 return n,z['edits']
if __name__=='__main__':
 b=load('BEST.json');f=load('data/freeze.json')
 for k,v in f['hashes'].items():assert sha('data/'+k+'.jsonl')==v
 assert f['hashes']['test']==f['hashes']['dev']
 ev=index(a|x for a,x in zip(read('data/test.jsonl'),read('data/meta.jsonl'),strict=True) if a['sample_id']==x['sample_id'])
 assert len(ev)==5000 and len(list(m.scoring_units(ev.values())))==4665
 run=['R0',b['single'],b['control'],b['fusion'],'F2_mask']
 with ProcessPoolExecutor(max_workers=4) as pool:
  tasks=[pool.submit(check,n) for n in run]
  tags=index(read('data/tags.jsonl'))
  assert list(tags)==list(ev) and all(t['feature_source']=='tags_test' and not ('text' in t or 'reference' in t) for t in tags.values())
  for name,u in load('jobs/utilization.json').items():
   assert u['complete'] and u['done']==5000 and u['missing']==0 and u['max_gap']<=30
   x=index(v for j in range(2) for v in read('jobs/'+name+f'/lane{j}.jsonl'))
   assert x.keys()==ev.keys() and all(x[i]['pcm']==r['pcm_sha256'] for i,r in ev.items())
   assert all(x[r['sample_id']]['prediction']==r['prediction'] for r in read('results/'+name+'/predictions.jsonl'))
  ids=set.union(*map(sample_ids,ev.values()));gps=set.union(*map(groups,ev.values()));paths=set.union(*map(source_paths,ev.values()));pcm={x['pcm_sha256'] for x in ev.values()}
  assert sha('data/train50k.jsonl')==load('data/pool.json')['sha256']
  assert sha('data/train_experts.jsonl')==load('data/experts_join.json')['sha256']
  seen=set()
  for r,a in zip(read('data/train50k.jsonl'),read('data/train_experts.jsonl'),strict=True):
   assert r['sample_id']==a['sample_id'] and r['pcm_float32_sha256']==a['pcm_float32_sha256'] and r['cluster']==a['cluster']
   assert not (ids&sample_ids(r) or paths&source_paths(r) or gps&groups(r) or r['pcm_float32_sha256'] in pcm)
   assert len(a['experts'])==5;seen.add(r['sample_id'])
  assert len(seen)==50000
  for p in Path('cache').glob('*_folds.json'):
   seenfold={};v=load(p);assert v.keys()==ev.keys()
   for i,r in ev.items():assert seenfold.setdefault(r['group'],v[i])==v[i]
  results=dict(t.result() for t in tasks)
 guard=list(read('jobs/guard.jsonl'));assert guard[-1]['event']=='clean' and len(guard[-1]['ids'])==7
 assert all(a['event']=='queue_check' and a['code']==0 and not any(j in a['listing'] for j in guard[-1]['ids']) for a in guard[-3:-1])
 out=dict(at=now(),verified=True,edits=results,pcm_verified_views=7,rows=5000,train=len(seen),overlap=0,active_jobs=0)
 save('logs/verify.json',out);print(out)
