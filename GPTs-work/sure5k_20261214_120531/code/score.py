from common import *
import rsi_metrics as m
def score(name,preds,method=None):
 start=now();t=time.time()
 rows=[dict(r,**{})|s for r,s in zip(read('data/test.jsonl'),read('data/meta.jsonl'),strict=True) if r['sample_id']==s['sample_id']]
 assert len(rows)==len(preds)==5000
 out=Path('results')/name;out.mkdir(exist_ok=True)
 pred={i:{'sample_id':i,'prediction':p} for i,p in preds.items()}
 lines(out/'predictions.jsonl',(pred[r['sample_id']] for r in rows))
 align=m.official_aligner();details=[]
 def trace(ref,hyp):
  e,w=align(ref,hyp);details.append(dict(edits=e,words=w));return e,w
 res=m.score(rows,pred,align=trace)
 for a,(d,i,ref,rs) in zip(details,m.scoring_units(rows),strict=True):a.update(dataset=d,id=i,items=len(rs))
 lines(out/'units.jsonl',details)
 res.update(start=start,end=now(),score_s=time.time()-t,method=method,sha=sha(out/'predictions.jsonl'))
 save(out/'metrics.json',res)
 print(name,res['macro_wer_9_datasets']*100,res['micro_wer']*100,res['edits'],res['reference_words'],flush=True)
 return res
if __name__=='__main__':
 start=now();dev=D/'data/dev.jsonl';s=sha(dev);files={};allp={};ids=index(read('data/tags.jsonl'))
 for j in range(16):
  p=B/f'predictions.rank{j}.jsonl';c=load(str(p)+'.contract.json');assert c.pop('rank')==j
  if j==0:c0=c
  assert c0==c and c['manifest_sha256']==s and c['world_size']==16
  files[p.name]=sha(p)
  for x in read(p):
   i=x['sample_id'];assert i not in allp;allp[i]=m.prediction_text(x)
 assert len(allp)==74617 and set(allp)=={r['sample_id'] for r in read(dev)}
 model=Path(c['model']);assert model.name=='Qwen3-ASR-1.7B' and sha(model/'config.json')==c['config_sha256']
 for f,v in c['weights'].items():
  st=(model/f).stat();assert [st.st_size,st.st_mtime_ns]==v
 save('data/base_contract.json',dict(start=start,end=now(),contract=c,shards=files,coverage=len(ids.keys()&allp.keys()),cache=str(B)))
 score('R0',{i:allp[i] for i in ids},c)
