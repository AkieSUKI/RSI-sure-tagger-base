from common import *
import re
def flags(s):
 t=re.findall("[a-z']+",s.lower())
 return ('you know' in ' '.join(t),any(t[i:i+n]==t[i+n:i+2*n] for n in (1,2,3) for i in range(len(t)-2*n+1)))
dev={r['sample_id']:(r['dataset'],flags(r['reference'])) for r in read(D/'data/dev.jsonl') if not r['dataset'].startswith('earnings')}
baseline=index(read('results/base/dev.pred.jsonl'))
for model in sys.argv[1:]:
 totals=collections.defaultdict(collections.Counter)
 for x in read('results/'+model+'/dev.pred.jsonl'):
  i=x['sample_id']
  if i not in dev:continue
  d,ref=dev[i];orig=flags(baseline[i]['prediction']);out=flags(x['prediction'])
  for k,feature in enumerate(['know','repeat']):
   if orig[k]:
    label=feature+('_ref' if ref[k] else '_extra')
    totals[d][label]+=1
    totals[d][label+'_kept']+=int(out[k])
 save('results/'+model+'/retention.json',totals)
 for d in ['ami_cleaned','spgispeech','gigaspeech_cleaned','monsoon_en_in']:print(model,d,dict(totals[d]))
