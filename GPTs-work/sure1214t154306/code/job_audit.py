from guard import *
from collections import Counter
lock=load('LOCK.json');ids=registered();clean=load('jobs/clean.json')
assert len(ids)==clean['registered'] and clean['active']==0
trains={};evals=Counter();expected=Counter();disjoint=set()
snapshots={sha('code/'+n+'.py'):n for n in ['train','trainA','trainBCD']}
for job,k in ids.items():
 req=load('jobs/'+k+'.request.json');s=req['spec'];d=Path('jobs',s['name'])
 assert k==prefix+s['name'] and not req['retry'] and load('jobs/'+k+'.id.json')['id']==job
 if not (d/'done.json').exists():
  assert s['name'] in ['train-as','train-au','train-as2','train-au2'];continue
 done=load(d/'done.json')
 if s['type']=='train':
  cfg=load(s['config']);m=s['model']
  assert sha(cfg['file'])==cfg['sha'] and done['rows']==cfg['batch']*cfg['steps']
  hist=list(read(d/'loss.jsonl'));assert [z['step'] for z in hist]==list(range(1,cfg['steps']+1))
  assert all(math.isfinite(z['loss']) and math.isfinite(z['norm']) for z in hist)
  trains[m]=dict(id=job,code=snapshots[req['code']['train.py']],config=cfg,rows=done['rows'],loss_sha=sha(d/'loss.jsonl'))
 else:
  assert req['code']['decode.py']==sha('code/decode.py')
  checked=0
  for lane in range(s['lanes']):
   n=sum(len(b) for rk,j,b in read('data/'+s['tag']+'-'+str(s['rank']*s['lanes']+lane)+'.plan'))
   for m in s['models']:
    assert (s['phase'],m,s['name'],lane) not in disjoint
    disjoint.add((s['phase'],m,s['name'],lane))
    binding=load(d/f'lane{lane}.{m}.binding.json')
    assert binding['config']['sha']==lock['models'][m]['sha'] and binding['contract']==load('data/base_contract.json')['contract']
    if s['phase']=='extra':assert datetime.datetime.fromisoformat(binding['at']).timestamp()>lock['epoch']
    checked+=n;evals[m+':'+s['phase']]+=n
  assert checked==done['rows']
for m in lock['models']:
 for phase,n in [('dev',74617),('extra',826)]:expected[m+':'+phase]=n
assert expected==evals
for k,r in trains.items():
 if k.endswith('s'):
  u=trains[k[0]+'u'];assert r['config']==u['config'] and r['code']==u['code']
save('jobs/checks.json',dict(at=now(),registered=len(ids),train=trains,rows=evals,decoder_sha=sha('code/decode.py'),total_eval=sum(evals.values()),bindings=len(disjoint)))
print(len(trains),len(evals),sum(evals.values()),len(disjoint))
