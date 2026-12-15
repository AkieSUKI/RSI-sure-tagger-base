from common import *
from rsi_metrics import score,scoring_units,official_aligner,DATASETS
import multiprocessing as mp
def evalrows(phase):
 if phase=='dev':
  dev=index(read(D/'data/dev.jsonl'));assert len(dev)==74617
  for x in read(D/'data/test_metadata.jsonl'):
   if x['sample_id'] in dev:dev[x['sample_id']].update(x)
  return list(dev.values())
 assert Path('LOCK.json').exists() and phase=='test'
 from qwen3_rsi_test_eval import load_inputs
 test,_=load_inputs();return list(test.values())
def part(i):
 align=official_aligner()
 return [(d,key,*align(ref,hyp)) for d,key,ref,hyp in units[i::10]]
def evaluate(rows,pred,model,phase):
 global units
 path=Path('results')/model;path.mkdir(exist_ok=True)
 assert len(rows)==len(pred) and set(pred)=={x['sample_id'] for x in rows}
 if model!='base':
  assert all(pred[x['sample_id']]['pcm']==x['pcm_sha256'] for x in rows)
 lines(path/(phase+'.pred.jsonl'),(pred[r['sample_id']] for r in rows))
 units=[(d,key,ref,' '.join(pred[r['sample_id']]['prediction'] for r in rs)) for d,key,ref,rs in scoring_units(rows)]
 with mp.get_context('fork').Pool(10) as pool:parts=pool.map(part,range(10))
 ordered=[parts[i%10][i//10] for i in range(len(units))]
 lines(path/(phase+'.units.jsonl'),(dict(dataset=d,key=key,edits=e,words=w) for d,key,e,w in ordered))
 it=iter(zip(units,ordered,strict=True))
 def lookup(ref,hyp):
  (d,k,r,h),(ds,key,e,w)=next(it);assert (d,k,ref,hyp)==(ds,key,r,h)
  return e,w
 m=score(rows,pred,align=lookup)
 assert next(it,None)==None
 assert (m['items'],len(units),m['reference_words'])==((74617,74282,1648771) if phase=='dev' else (75443,75108,1654518))
 baseline=load('data/base_contract.json')['scores'][phase]
 if model=='base':assert baseline['domains']==m['per_dataset']
 m['delta_pp']={k:100*(m[k]-baseline[z]) for k,z in [('macro_wer_9_datasets','macro_wer'),('micro_wer','micro_wer')]}
 m['delta_edits']=m['edits']-baseline['edits']
 m['sha']=sha(path/(phase+'.pred.jsonl'));m['time']=now()
 save(path/(phase+'.tmp'),m);os.replace(path/(phase+'.tmp'),path/(phase+'.json'))
 print(model,phase,m['edits'],m['macro_wer_9_datasets']*100,m['micro_wer']*100,m['delta_pp'],flush=True)
 for k,v in sorted(m['per_dataset'].items()):
  print(k,round(v['wer']*100,4),v['edits']-baseline['domains'][k]['edits'],flush=True)
 return m
def gather(tag,model):
 specs=load('jobs/'+tag+'.json');result={}
 for spec in specs:
  assert model in spec['models']
  for lane in range(spec['lanes']):
   folder=Path('jobs')/spec['name'];pre=f'lane{lane}.{model}'
   assert (folder/(pre+'.done')).exists()
   binding=load(folder/(pre+'.binding.json'))
   assert binding['config']==load('weights/'+model+'.json') and binding['phase']==spec['phase']
   f=f"data/{tag}-{spec['rank']*spec['lanes']+lane}.plan";assert sha(f)==binding['plan_sha']
   expected=((rk,bid,x) for rk,bid,b in read(f) for x in b)
   for (rk,bid,x),p in zip(expected,read(folder/(pre+'.jsonl')),strict=True):
    i=x['sample_id'];assert i not in result and (i,rk,bid,x['pcm_sha256'])==(p['sample_id'],p['rank'],p['batch'],p['pcm'])
    result[i]=p
 return result
if __name__=='__main__':
 phase,tag,*models=sys.argv[1:];rows=evalrows(phase)
 for model in models:
  if model=='base':
   allbase=index(read('data/base.jsonl'));pred={x['sample_id']:allbase[x['sample_id']] for x in rows}
  else:
   pred=gather(tag,model)
   if phase=='test':
    lock=load('LOCK.json')['models'][model];f=Path('results')/model/'dev.pred.jsonl'
    assert sha(load(f'weights/{model}.json')['path'])==lock['sha']
    actual=sha(f);assert actual==load(f'results/{model}/dev.json')['sha']
    if lock['dev_sha'] is None:
     assert model[1]=='u'
     save(f'results/{model}/control_receipt.json',dict(weight=lock['sha'],dev_sha=actual,at=now()))
    else:assert actual==lock['dev_sha']
    dev=index(read(f));assert len(pred)==826 and not pred.keys()&dev.keys()
    pred.update(dev)
  evaluate(rows,pred,model,phase)
