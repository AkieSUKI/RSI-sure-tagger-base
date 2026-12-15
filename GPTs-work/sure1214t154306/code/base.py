from common import *
import qwen3_rsi_test_eval as q
from rsi_metrics import score,scoring_units
ref=D/'reference/dev_fit_k12_v2'
cfg=load(EX/'inputs.json')
q.validate_cache(q.DEFAULT_BASE)
for k,p in [('dev',q.DEV),('test',q.TEST),('metadata',q.META)]:
 assert sha(p)==cfg[k+'_sha256']
meta=index(read(q.META));dev=index(read(q.DEV));extra=meta.keys()-dev.keys()
assert len(dev)==74617 and len(meta)==75443 and len(extra)==826
for i,r in dev.items():
 m=meta[i];assert r['pcm_sha256']==m['pcm_sha256'] and r['dataset']==m['dataset']
 r.update({k:m[k] for k in ('parent_id','chunk_index') if k in m})
files=[B/f'predictions.rank{j}.jsonl' for j in range(16)]
pred=q.pred_map(files,dev.keys())
pred.update(q.validate_base_extra(q.DEFAULT_BASE,EX/'base_extra',sha(EX/'test_only.jsonl'),extra))
files.extend(EX/'base_extra'/f'rank{j}.jsonl.gz' for j in range(8))
base=load(str(files[0])+'.contract.json')
assert sha(R/'pipeline/qwen3_full_dev_worker.py')==base['worker_sha256'] and Path(base['model'])==q.DEFAULT_BASE
for n,p in enumerate(files):
 expected=base|dict(rank=n if n<16 else n-16)
 if n>=16:expected.update(world_size=8,manifest_sha256=sha(EX/'test_only.jsonl'))
 assert load(str(p)+'.contract.json')==expected
gen=load(q.DEFAULT_BASE/'generation_config.json');assert not gen['do_sample'] and gen.get('num_beams',1)==1
lines('data/base.jsonl',(pred[i] for i in meta))
report=load(EX/'comparison.json')['models']['base']
assert report['test']['edits']==67669 and report['test']['reference_words']==1654518
save('data/base_contract.json',dict(at=now(),contract=base,shards={str(p):sha(p) for p in files},weights_sha256={p:sha(q.DEFAULT_BASE/p) for p in base['weights']},generation=gen,extra=str(EX/'test_only.jsonl'),cache_sha=sha('data/base.jsonl'),scores=report,source=str(EX/'comparison.json')))
print('validated',now(),flush=True)
for j in range(16):
 lines(f'data/dev{j:02}.jsonl',({k:r[k] for k in ('sample_id','audio','start','end','pcm_sha256','duration_sec','dataset')} for r in list(dev.values())[j::16]))
s=score(list(dev.values()),{i:pred[i] for i in dev})
assert s['per_dataset']==report['dev']['domains']
save('results/base.dev.json',s)
print(s,flush=True)
