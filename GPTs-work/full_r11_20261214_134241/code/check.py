from common import *
from concurrent.futures import ProcessPoolExecutor
import rsi_metrics as m
from guard import registered
def init():
 global align
 align=m.official_aligner()
def count(p):
 r,h=p
 return align(r,h)
def check():
 start=now();f=load('data/freeze.json')
 assert sha(D/'evaluator/audit_manifest.jsonl')==f['test_sha'] and sha(D/'data/test_metadata.jsonl')==f['meta_sha'] and sha('data/tags.jsonl')==f['tags_sha']
 meta=index(read(D/'data/test_metadata.jsonl'))
 rows=[dict(reference=r['reference'])|meta[r['sample_id']] for r in read(D/'evaluator/audit_manifest.jsonl')]
 units=list(m.scoring_units(rows));assert len(units)==75108
 runs={'R0':'R0','R11':'R11','masked':'R10_mask','always':'R11_always','no_clean':None}
 result={}
 with ProcessPoolExecutor(max_workers=8,initializer=init) as pool:
  for n,prev in runs.items():
   root=Path('results')/n;r=load(root/'metrics.json');pred=index(read(root/'predictions.jsonl'));old=index(read(OLD/'results'/prev/'predictions.jsonl')) if prev else {}
   assert list(pred)==[t['sample_id'] for t in rows] and sha(root/'predictions.jsonl')==r['sha']
   if prev:assert len(old)==5000 and all(pred[i]['prediction']==t['prediction'] for i,t in old.items())
   pairs=((ref,' '.join(pred[a['sample_id']]['prediction'] for a in ss)) for d,k,ref,ss in units)
   totals=collections.defaultdict(lambda:[0,0])
   for u,v,(ed,words) in zip(units,read(root/'units.jsonl'),pool.map(count,pairs,chunksize=128),strict=True):
    d,k,ref,ss=u
    assert (d,k,ed,words)==(v['dataset'],v['id'],v['edits'],v['words'])
    totals[d][0]+=ed;totals[d][1]+=words
   assert len(totals)==9 and sum(w for e,w in totals.values())==1654518
   assert r['edits']==sum(e for e,w in totals.values()) and abs(r['macro_wer_9_datasets']-sum(e/w for e,w in totals.values())/9)<1e-10
   assert abs(r['micro_wer']-r['edits']/1654518)<1e-10
   result[n]=dict(edits=r['edits'],macro=r['macro_wer_9_datasets']*100,micro=r['micro_wer']*100)
   print(now(),n,result[n],flush=True)
 assert result['R0']['edits']==67669
 assert load('data/verified_phase1.json')['counts']==f['counts']
 for i in range(32):
  want=load(f'data/lane{i:02}.json')
  assert len(set(tuple(z) for z in want))==len(want)
 assert load('results/evidence.json')['counts']['count']==75443
 save('logs/check.json',dict(start=start,end=now(),checked=True,results=result,units_per_system=len(units),old5k_matching_per_original_system=5000,views=f['total']))
if __name__=='__main__':check()
