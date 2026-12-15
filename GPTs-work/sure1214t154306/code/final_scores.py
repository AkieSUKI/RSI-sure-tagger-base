from guard import *
from score import evalrows,evaluate,gather
lock=load('LOCK.json');rows=evalrows('test');specs=load('jobs/ft.json')
assert len(rows)==75443
todo=['base']+list(lock['models'])
def ready(m):
 if m=='base':return True
 return Path('results',m,'dev.json').is_file() and all(Path('jobs',s['name'],f'lane{l}.{m}.done').exists() for s in specs for l in range(s['lanes']))
while todo:
 assert time.time()<hard-60
 m=next((x for x in todo if ready(x)),None)
 if m is None:
  time.sleep(5);continue
 if not Path('results',m,'test.json').exists():
  if m=='base':
   assert sha('data/base.jsonl')==load('data/base_contract.json')['cache_sha']
   p=index(read('data/base.jsonl'))
  else:
   binding=lock['models'][m];f=Path('results')/m/'dev.pred.jsonl'
   assert sha(binding['path'])==binding['sha']==load(f'weights/{m}.json')['sha']
   actual=sha(f);assert actual==load(f'results/{m}/dev.json')['sha']
   if binding['dev_sha'] is None:
    assert m[1]=='u'
    save(f'results/{m}/control_receipt.json',dict(weight=binding['sha'],dev_sha=actual,at=now()))
   else:assert actual==binding['dev_sha']
   p=index(read(f));extra=gather('ft',m)
   assert len(p)==74617 and len(extra)==826 and not p.keys()&extra.keys()
   p.update(extra)
  evaluate(rows,p,m,'test')
 assert load(f'results/{m}/test.json')['items']==75443
 todo.remove(m);print(now(),'scored',m,'remaining',todo,flush=True)
save('results/scores_done.json',dict(at=now(),models=list(lock['models']),base=True))
