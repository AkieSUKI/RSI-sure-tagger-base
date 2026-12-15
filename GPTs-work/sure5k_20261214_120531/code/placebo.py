from views import *
import random,statistics
def test(name):
 t=time.time();view={'R10':'pad','R11':'joint','R12':'prompt','R13':'triple'}[name];tags=index(read('data/tags.jsonl'))
 cand=views(['joint','prompt','pad','context'] if view=='triple' else [view,'context'],tags);raw={}
 for i,r in tags.items():
  which='context' if r['dataset'] in ('ami_cleaned','earnings22_cleaned_aa_chunked') else view
  from consensus import branch
  raw[i]=clean(branch(i,cand) if which=='triple' else cand[which][i],r,'always')
 always=name+'_always'
 score(always,raw,dict(view=view,inference_s=time.time()-t))
 evidence=index(read('results/'+name+'/tag_evidence.jsonl'))
 readunits=lambda n:list(read('results/'+n+'/units.jsonl'))
 bins=collections.defaultdict(list);ns=collections.Counter();nword=collections.Counter();offset=collections.Counter()
 for a,b,c in zip(readunits(always),readunits('R10_mask'),readunits(name),strict=True):
  i=a['id'];d=a['dataset'];assert i==b['id']==c['id']
  nword[d]+=a['words'];offset[d]+=b['edits']
  if d in ('ami_cleaned','earnings22_cleaned_aa_chunked'):
   assert a['edits']==b['edits']==c['edits'];continue
  take=evidence[i]['route']==view;ns[d]+=int(take);bins[d].append(a['edits']-b['edits'])
  assert c['edits']==(a if take else b)['edits']
 rng=random.Random(1214120535);values=[]
 for _ in range(2000):
  values.append(sum((offset[d]+sum(rng.sample(bins[d],ns[d])))/nword[d] for d in nword)*100/9)
 values.sort();v=load('results/'+name+'/metrics.json')['macro_wer_9_datasets']*100
 result=dict(seed=1214120535,reps=len(values),within_domain_counts=ns,actual=v,permuted_mean=statistics.mean(values),permuted_p025=values[50],permuted_p975=values[1950],at_or_better=sum(a<=v for a in values))
 save('results/'+name+'/placebo.json',result);print(result,flush=True)
if __name__=='__main__':test(sys.argv[1])
