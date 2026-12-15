from common import *
import qwen3_rsi_test_eval as q
from rsi_metrics import scoring_units
lock=load('LOCK.json')
assert time.time()>=lock['epoch']
assert sha(q.TEST)=='a737a5611210845273d44a0f5f2e18097182d3cdb7721c2cf6e8d691d165e350'
test,dev=q.load_inputs();only=index(read(EX/'test_only.jsonl'))
assert len(only)==826 and only.keys()==test.keys()-dev
for i,r in only.items():assert all(r[k]==test[i][k] for k in ('audio','start','end','duration_sec','pcm_sha256','reference'))
base=index(read('data/base.jsonl'))
assert sha('data/base.jsonl')==load('data/base_contract.json')['cache_sha']
assert base.keys()==test.keys()
for m,c in lock['models'].items():
 assert sha(c['path'])==c['sha']
 if c['dev_sha'] is None:
  assert m[1]=='u'
  continue
 assert sha(f'results/{m}/dev.pred.jsonl')==c['dev_sha']
 assert all(x['pcm']==test[x['sample_id']]['pcm_sha256'] for x in read(f'results/{m}/dev.pred.jsonl'))
for j in range(8):
 lines(f'data/extra{j:02}.jsonl',({k:r[k] for k in ('sample_id','audio','start','end','pcm_sha256','duration_sec','dataset')} for r in list(only.values())[j::8]))
units=list(scoring_units(test.values()))
save('data/holdout.json',dict(at=now(),lock_sha=sha('LOCK.json'),test_sha=sha(q.TEST),n=len(test),dev=len(dev),extra=len(only),hours=sum(r['duration_sec'] for r in test.values())/3600,units=len(units),earnings=[len(z[-1]) for z in units if z[0].startswith('earnings')],extra_sha=sha(EX/'test_only.jsonl')))
print(load('data/holdout.json'))
