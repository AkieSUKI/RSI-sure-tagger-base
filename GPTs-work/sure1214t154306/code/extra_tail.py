from common import *
import re
lock=load('LOCK.json')
keys={x['sample_id']:x['dataset'] for j in range(8) for x in read(f'data/extra{j:02}.jsonl')}
assert len(keys)==826
def counts(m):return {x['key']:x['edits'] for x in read(f'results/{m}/test.units.jsonl') if x['key'] in keys}
base=counts('base');assert base.keys()==keys.keys()
for m in sys.argv[1:]:
 t=counts(m);assert t.keys()==keys.keys()
 pred={r['sample_id']:r['prediction'] for r in read(f'results/{m}/test.pred.jsonl') if r['sample_id'] in keys}
 rows=[]
 for i,d in keys.items():
  toks=re.findall(r"[a-z0-9']+",pred[i].lower())
  rows.append(dict(sample_id=i,dataset=d,base=base[i],edits=t[i],delta=t[i]-base[i],raw_words=len(toks),common=collections.Counter(toks).most_common(1)[0][1] if toks else 0))
 rows.sort(key=lambda r:-r['delta']);lines(f'results/{m}/extra_tail.jsonl',rows)
 z=[r for r in rows if r['dataset']=='urgent2024']
 assert len(z)==41
 print(m,len(z),sum(r['delta'] for r in z),[(q['base'],q['edits'],q['delta'],q['raw_words'],q['common']) for q in z[:3]],'better/equal/worse',sum(q['delta']<0 for q in z),sum(q['delta']==0 for q in z),sum(q['delta']>0 for q in z))
