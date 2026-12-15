from common import *
import rsi_metrics as m
m.official_aligner()
from normalizer.normalizer import EnglishTextNormalizer
import kaldialign
norm=EnglishTextNormalizer()
pred=index(read('results/R0/predictions.jsonl'));rows=[a|b for a,b in zip(read('data/dev.jsonl'),read('data/meta.jsonl'))]
counts=collections.defaultdict(collections.Counter)
for d,k,r,items in m.scoring_units(rows):
 hyp=' '.join(pred[a['sample_id']]['prediction'] for a in items)
 for x,y in kaldialign.align(norm(r).split(),norm(hyp).split(),'*',merge_compounds=True):
  if x!=y:counts[d][x+'->'+y]+=1
for d,c in counts.items():print(d,c.most_common(14))
save('results/common_errors.json',{d:dict((k,v) for k,v in c.items() if v>=3) for d,c in counts.items()})
