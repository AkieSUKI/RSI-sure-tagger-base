from common import *
from score import evalrows
from rsi_metrics import scoring_units,official_aligner
import multiprocessing as mp
model=sys.argv[1]
base={r['key']:r for r in read('results/base/dev.units.jsonl')}
pred={}
for f in Path('jobs').glob('*/lane*.'+model+'.jsonl'):
 with f.open('rb') as stream:
  for ln in stream:
   if not ln.endswith(b'\n'):break
   r=json.loads(ln);assert r['sample_id'] not in pred;pred[r['sample_id']]=r['prediction']
units=[(d,k,ref,' '.join(pred[x['sample_id']] for x in rs)) for d,k,ref,rs in scoring_units(evalrows('dev')) if all(x['sample_id'] in pred for x in rs)]
def work(j):
 align=official_aligner()
 return [(d,k,*align(ref,hyp)) for d,k,ref,hyp in units[j::6]]
with mp.Pool(6) as pool:rows=sum(pool.map(work,range(6)),[])
s=collections.defaultdict(collections.Counter)
for d,k,e,w in rows:
 old=base[k];assert old['words']==w
 s[d].update(dict(units=1,edits=e,words=w,delta=e-old['edits'],improved=int(e<old['edits']),worse=int(e>old['edits'])))
print('Dev monitoring only, incomplete, duration biased',model,len(pred),now())
for d,v in sorted(s.items()):print(d,dict(v),round(v['delta']/v['words']*100,3))
save(f'logs/preview-{model}-{len(pred)}.json',dict(monitor_only=True,samples=len(pred),at=now(),domains=s))
