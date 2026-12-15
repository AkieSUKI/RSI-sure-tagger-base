from common import *
import random,statistics
def compute(N=2000):
 routes={t['sample_id']:t['route'] for t in read('data/tags.jsonl')}
 raw=[read('results/'+k+'/units.jsonl') for k in ('R11','masked','always')]
 total=collections.Counter();words=collections.Counter();n=collections.Counter();by=collections.defaultdict(list);edits=0
 for main,mask,both in zip(*raw,strict=True):
  i=main['id'];d=main['dataset'];assert i==mask['id']==both['id']
  total[d]+=mask['edits'];words[d]+=main['words'];edits+=main['edits']
  if d in ('ami_cleaned','earnings22_cleaned_aa_chunked'):
   assert main['edits']==mask['edits']==both['edits'];continue
  chosen=routes[i]=='joint';n[d]+=int(chosen);by[d].append(both['edits']-mask['edits'])
  assert main['edits']==(both if chosen else mask)['edits']
 # Uniform sampling without replacement; use complement for larger groups.
 params=[]
 for d,z in by.items():
  inv=n[d]>len(z)//2
  params.append((d,z,min(n[d],len(z)-n[d]),inv,sum(z)))
 rng=random.Random(1214120535);ma=[];mi=[]
 for _ in range(N):
  errors=dict(total)
  for d,z,k,inv,s in params:
   sample=sum(rng.sample(z,k));errors[d]+=s-sample if inv else sample
  ma.append(sum(errors[d]/words[d] for d in words)*100/9);mi.append(sum(errors.values())*100/sum(words.values()))
 ref=load('results/R11/metrics.json')
 def calc(seq,act):
  seq.sort();return dict(real=act,mean=statistics.mean(seq),p025=seq[N//40],p975=seq[-N//40],at_or_better=sum(x<=act+1e-10 for x in seq))
 out=dict(N=N,seed=1214120535,joint_counts=n,macro=calc(ma,100*ref['macro_wer_9_datasets']),micro=calc(mi,100*ref['micro_wer']))
 save('results/shuffle.json',out);return out
if __name__=='__main__':print(compute())
