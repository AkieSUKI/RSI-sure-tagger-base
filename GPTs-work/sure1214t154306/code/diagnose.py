from common import *
from rsi_metrics import NORMALIZER_ROOT,scoring_units
sys.path.insert(0,str(NORMALIZER_ROOT))
from normalizer.normalizer import EnglishTextNormalizer
from kaldialign import align
norm=EnglishTextNormalizer()
dev=index(read(D/'data/dev.jsonl'));pred=index(read('data/base.jsonl'))
for m in read(D/'data/test_metadata.jsonl'):
 if 'parent_id' in m and m['sample_id'] in dev:dev[m['sample_id']].update(m)
def run(ds):
 c=collections.Counter();types=collections.Counter()
 for d,k,ref,rs in scoring_units([x for x in dev.values() if x['dataset']==ds]):
  hyp=' '.join(pred[x['sample_id']]['prediction'] for x in rs)
  for a,b in align(norm(ref).split(),norm(hyp).split(),'*',merge_compounds=True):
   if a!=b:
    types['ins' if a=='*' else 'del' if b=='*' else 'sub']+=1
    c[a+'→'+b]+=1
 print(ds,types,c.most_common(18),flush=True)
 return ds,dict(types=types,common=c.most_common(100))
import multiprocessing as mp
with mp.Pool(5) as p:save('data/dev_errors.json',dict(p.map(run,sorted({r['dataset'] for r in dev.values()}))))
