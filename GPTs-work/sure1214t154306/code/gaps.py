from common import *
from score import evalrows
from rsi_metrics import NORMALIZER_ROOT,scoring_units
sys.path.insert(0,str(NORMALIZER_ROOT))
from normalizer.normalizer import EnglishTextNormalizer
from rapidfuzz.distance import Levenshtein as L
import multiprocessing as mp
rows=evalrows('dev')
pred=index(read('data/base.jsonl'))
units=list(scoring_units(rows))
def gap(j):
 normalizer=EnglishTextNormalizer()
 count=collections.defaultdict(collections.Counter)
 for ds,k,ref,items in units[j::8]:
  hyp=' '.join(pred[r['sample_id']]['prediction'] for r in items)
  a=normalizer(ref).split();b=normalizer(hyp).split()
  c=count[ds]
  for op,i,x,m,y in L.opcodes(a,b):
   if op not in ('delete','insert'):continue
   side='start' if i==0 else 'end' if x==len(a) else 'inner'
   seq,u,v=(a,i,x) if op=='delete' else (b,m,y)
   t=v-u;rep=seq[u:v] in (seq[max(0,u-t):u],seq[v:v+t])
   c[op+'_'+side]+=t
   if rep:c[op+'_repeat']+=t
 return count
with mp.Pool(8) as p:out=p.map(gap,range(8))
res=collections.defaultdict(collections.Counter)
for z in out:
 for k,c in z.items():res[k].update(c)
save('data/gaps.json',res)
for k,c in res.items():print(k,dict(c))
