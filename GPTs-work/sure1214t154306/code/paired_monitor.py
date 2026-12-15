from common import *
from score import evalrows
from rsi_metrics import scoring_units, official_aligner
import multiprocessing as mp
model=sys.argv[1];other=model[0]+'u'+model[2:]
counts={x['key']:x['edits'] for x in read('results/'+model+'/dev.units.jsonl')}
pred={}
for path in Path('jobs').glob('*/lane*.'+other+'.jsonl'):
 with open(path,'rb') as f:
  for ln in f:
   if not ln.endswith(b'\n'):break
   x=json.loads(ln);pred[x['sample_id']]=x['prediction']
items=[(d,k,ref,' '.join(pred[r['sample_id']] for r in rs)) for d,k,ref,rs in scoring_units(evalrows('dev')) if all(r['sample_id'] in pred for r in rs)]
def scorepart(j):
 align=official_aligner();a=collections.defaultdict(collections.Counter)
 for d,k,ref,hyp in items[j::8]:
  u,w=align(ref,hyp);s=counts[k]
  a[d].update(dict(sure=s,uniform=u,words=w,changed=int(s!=u),fewer=int(s<u),more=int(s>u)))
 return a
out=collections.defaultdict(collections.Counter)
with mp.Pool(8) as pool:
 for a in pool.map(scorepart,range(8)):
  for d,x in a.items():out[d].update(x)
print('preliminary monitoring only',now(),model,len(pred),len(items))
for d,x in sorted(out.items()):print(d,x['sure']-x['uniform'],x['fewer'],x['more'],x['words'])
print('edits delta',sum(x['sure']-x['uniform'] for x in out.values()))
save(f'logs/partial-{model}-{len(pred)}.json',dict(at=now(),coverage=len(pred),units=len(items),partial=True,datasets=out))
