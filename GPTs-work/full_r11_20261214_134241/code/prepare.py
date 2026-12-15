from common import *
from views import risk
import qwen3_rsi_test_eval as q
from rsi_metrics import scoring_units
start=now();old=load('policy/BEST.json')
orig={p:h for h,p in (s.split(None,1) for s in Path('policy/SHA256SUMS').read_text().splitlines())}
for p in Path('policy').glob('*.py'):assert sha(p)==orig['code/'+p.name]
assert sha('policy/BEST.json')==orig['BEST.json'] and old['single']=='R11'
for k in ('test','dev','metadata'):
 p={'test':q.TEST,'dev':q.DEV,'metadata':q.META}[k];assert sha(p)==load(EX/'inputs.json')[k+'_sha256']
q.validate_cache(q.DEFAULT_BASE);test,dev=q.load_inputs()
print('source validated',len(test),len(dev),now(),flush=True)
assert len(test)==75443 and len(dev)==74617 and len(list(scoring_units(test.values())))==75108
only=index(read(EX/'test_only.jsonl'));assert only.keys()==test.keys()-dev
for i,r in only.items():assert all(r[k]==test[i][k] for k in ['audio','start','end','pcm_sha256','reference'])
files=[B/f'predictions.rank{j}.jsonl' for j in range(16)]
pred=q.pred_map(files,dev);pred.update(q.validate_base_extra(q.DEFAULT_BASE,EX/'base_extra',sha(EX/'test_only.jsonl'),set(only)))
base=load(OLD/'data/base_contract.json')['contract'];assert sha(R/'pipeline/qwen3_full_dev_worker.py')==base['worker_sha256']
files.extend(EX/'base_extra'/f'rank{j}.jsonl.gz' for j in range(8))
for n,p in enumerate(files):
 expected=base|dict(rank=n if n<16 else n-16)
 if n>=16:expected.update(world_size=8,manifest_sha256=sha(EX/'test_only.jsonl'))
 assert load(str(p)+'.contract.json')==expected
save('data/base_contract.json',dict(contract=base,shards={str(p):sha(p) for p in files},extra=str(EX/'test_only.jsonl')))
lines('data/base.jsonl',(pred[i] for i in test))
small=index(read(OLD/'data/tags.jsonl'));fields=old['acoustic_gate']['fields'];tags={};counts=collections.Counter();sources=collections.Counter();missing=collections.Counter()
for r in read(q.TEST):
 i=r['sample_id'];assert i not in tags
 t={k:r.get(k) for k in ['sample_id','dataset','audio','start','end','duration_sec','pcm_sha256','feature_source']+fields}
 if i in small:assert all(small[i].get(k)==v for k,v in t.items())
 sources[t['feature_source']]+=1
 missing.update([k for k in fields if t.get(k)==None])
 t['route']='context' if t['dataset'] in old['acoustic_gate']['scene_override'] else 'joint' if all(t[k]!=None for k in fields) and risk(t)==0 else 'consensus'
 counts[t['route']]+=1;tags[i]=t
assert list(tags)==list(test) and len(small)==5000 and small.keys()<=tags.keys()
lines('data/tags.jsonl',tags.values())
for kind in ['pad','slow','fast','joint','context','R0']:
 p=OLD/'results'/kind/'predictions.jsonl';assert sha(p)==load(p.parent/'metrics.json')['sha']
 data=index(read(p));assert data.keys()==small.keys()
 if kind=='R0':assert all(data[i]['prediction']==pred[i]['prediction'] for i in small)
 else:
  raw=index(r for j in range(2) for r in read(OLD/'jobs'/kind/f'lane{j}.jsonl'))
  assert raw.keys()==small.keys() and all(raw[i]['pcm']==tags[i]['pcm_sha256'] and raw[i]['prediction']==data[i]['prediction'] for i in small)
  lines('data/reuse_'+kind+'.jsonl',raw.values())
work=collections.defaultdict(list)
for i,t in tags.items():
 if i in small:continue
 if t['route']=='context':work['0_context'].append(i)
 else:
  for k in ['joint','pad','slow','fast']:
   priority=int((k=='joint')!=(t['route']=='joint'))
   work[str(priority)+'_'+k].append(i)
shards=[[] for j in range(32)]
for k,v in sorted(work.items()):
 for j,i in enumerate(sorted(v,key=lambda i:(tags[i]['duration_sec'],i))):
  rank=(j%32 if j//32%2==0 else 31-j%32)
  shards[rank].append([k,i])
for j,v in enumerate(shards):save(f'data/lane{j:02}.json',v)
rec=dict(start=start,finish=now(),tags_sha=sha('data/tags.jsonl'),test_sha=sha(q.TEST),meta_sha=sha(q.META),base_sha=sha('data/base.jsonl'),routes=counts,missing=missing,sources=sources,counts={k:len(v) for k,v in work.items()},total=sum(map(len,shards)),hours=sum(t['duration_sec'] for t in tags.values())/3600,reuse=len(small))
save('data/freeze.json',rec);print(rec,flush=True)
