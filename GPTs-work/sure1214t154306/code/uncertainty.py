from common import *
from random import Random
from statistics import mean
source=sha('results/paired.jsonl')
if '--force' not in sys.argv and Path('results/paired_ci.json').exists():
 old=load('results/paired_ci.json')
 if old.get('input_sha256')==source and old.get('seed')==121419 and old.get('replicates')==2000:
  print('verified cached result',old['splits']);sys.exit(0)
rng=Random(121419);pairs=list(read('results/paired.jsonl'));summary={}
# Paired cluster bootstrap resamples original recording groups inside each domain.
for phase in ['dev','test']:
 domains=collections.defaultdict(dict)
 for k,d,g,isdev,n,w,b,s,u in pairs:
  if phase=='dev' and not isdev:continue
  a=domains[d].setdefault(g,[0,0,0])
  a[0]+=w;a[1]+=s-b;a[2]+=s-u
 aggregate={d:list(z.values()) for d,z in domains.items()}
 totals=collections.defaultdict(list)
 for rep in range(2000):
  draw=[]
  for d,gs in sorted(aggregate.items()):
   selection=rng.choices(gs,k=len(gs))
   v=list(map(sum,zip(*selection)))
   assert v[0]>0;draw.append(v)
  for j,ref in [(1,'base'),(2,'uniform')]:
   totals[ref+'_macro'].append(100*mean(x[j]/x[0] for x in draw))
   totals[ref+'_micro'].append(100*sum(x[j] for x in draw)/sum(x[0] for x in draw))
 summary[phase]=dict(groups={d:len(v) for d,v in aggregate.items()},CI95_pp={k:[sorted(v)[49],sorted(v)[1949]] for k,v in totals.items()})
save('results/paired_ci.json',dict(input_sha256=source,seed=121419,replicates=2000,method='resample metadata.group within domain, paired, percentile, fixed checkpoint',splits=summary))
print(summary)
