from common import *
import rsi_metrics as m
from concurrent.futures import ProcessPoolExecutor
def init():
 global align
 align=m.official_aligner()
def task(pair):return align(*pair)
def evaluate(name,pred,details=None):
 t=time.time();out=Path('results')/name;out.mkdir(exist_ok=True)
 meta=index(read(D/'data/test_metadata.jsonl'))
 rows=[{k:r[k] for k in ('dataset','sample_id','reference')}|meta[r['sample_id']] for r in read(D/'evaluator/audit_manifest.jsonl')]
 assert len(rows)==len(pred)==75443 and len(set(pred))==75443
 lines(out/'predictions.jsonl',(pred[x['sample_id']] for x in rows))
 units=list(m.scoring_units(rows));assert len(units)==75108
 pairs=[(ref,' '.join(m.prediction_text(pred[r['sample_id']]) for r in rs)) for d,i,ref,rs in units]
 answer=[None]*len(units);changed=[]
 if name!='R0':
  prior=index(read('data/base.jsonl'));u0=list(read('results/R0/units.jsonl'))
  for j,(d,i,ref,rs) in enumerate(units):
   assert u0[j]['id']==i and d==u0[j]['dataset']
   if all(pred[r['sample_id']]['prediction']==prior[r['sample_id']]['prediction'] for r in rs):answer[j]=(u0[j]['edits'],u0[j]['words'])
 changed=[j for j,a in enumerate(answer) if a==None]
 print(name,'scoring',len(changed),'changed units',now(),flush=True)
 with ProcessPoolExecutor(max_workers=8,initializer=init) as pool:
  for j,v in zip(changed,pool.map(task,(pairs[j] for j in changed),chunksize=128),strict=True):answer[j]=v
 seq=iter(zip(pairs,answer))
 def traced(a,b):
  pair,v=next(seq);assert pair==(a,b);return v
 res=m.score(rows,pred,align=traced)
 assert res['reference_words']==1654518 and res['items']==75443 and next(seq,None) is None
 lines(out/'units.jsonl',(dict(dataset=d,id=i,group=rs[0]['group'],edits=e,words=w,items=len(rs)) for (d,i,ref,rs),(e,w) in zip(units,answer,strict=True)))
 res.update(score_s=time.time()-t,finished=now(),method=details,sha=sha(out/'predictions.jsonl'))
 save(out/'metrics.json',res);print(name,res['macro_wer_9_datasets']*100,res['micro_wer']*100,res['edits'],now(),flush=True)
if __name__=='__main__':evaluate('R0',index(read('data/base.jsonl')),dict(source='verified 16+8 base shards'))
