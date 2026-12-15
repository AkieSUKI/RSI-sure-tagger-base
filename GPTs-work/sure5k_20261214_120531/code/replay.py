"""Rebuild the selected scene policy from raw hypotheses and reference-free acoustic rows."""
from views import *
from audit import diff
def validate(name):
 assert name in ('R10','R11','R12','R13')
 control='R10_mask';t0=time.time()
 tags=index(read('data/tags.jsonl'));assert all(not set(['text','reference'])&r.keys() for r in tags.values())
 view={'R10':'pad','R11':'joint','R12':'prompt','R13':'triple'}[name]
 names=['R0','pad','slow','fast','context']+(['joint','prompt'] if view=='triple' else ([view] if view!='pad' else []))
 raw=views(names,tags);active=index(read('results/'+name+'/predictions.jsonl'));masked=index(read('results/'+control+'/predictions.jsonl'))
 keys=['dnsmos_sig','snr_db','speaker_overlap','multi_speaker','any_external_noise']
 def choose(r):
  if r['dataset'] in ('ami_cleaned','earnings22_cleaned_aa_chunked'):return 'context'
  if any(r.get(k)==None for k in keys):return 'consensus'
  return view if not risk(r) else 'consensus'
 def predict(i,r,policy):
  if policy=='triple':
   from consensus import branch
   v=branch(i,raw)
  elif policy!='consensus':v=raw[policy][i]
  else:
   base=norm(raw['R0'][i]).split()
   words=list(zip(*(slots(base,norm(raw[k][i]).split()) for k in names[:4])))
   v=render(vote(words,[1.22,1,.84,.84]),raw['R0'][i])
  return clean(v,r,'always')
 counts=collections.Counter();ev=[]
 for i,r in tags.items():
  m={k:v for k,v in r.items() if k not in keys};a=choose(r);b=choose(m)
  x=predict(i,r,a);y=predict(i,m,b)
  assert x==active[i]['prediction'] and y==masked[i]['prediction']
  delta=x!=y;word_delta=delta and norm(x)!=norm(y)
  counts['routes_changed']+=a!=b;counts['output_changed']+=delta;counts['normalized_changed']+=word_delta
  ev.append(dict(sample_id=i,used={k:r[k] for k in keys},route=a,masked=b,changed=delta,words_changed=word_delta))
 counts['coverage']=len(tags)
 lines('results/'+name+'/tag_evidence.jsonl',ev)
 save('results/'+name+'/replay.json',dict(result=counts,mask=control,elapsed=time.time()-t0))
 print(name,counts,flush=True)
if __name__=='__main__':validate(sys.argv[1] if len(sys.argv)>1 else load('BEST.json')['single'])
