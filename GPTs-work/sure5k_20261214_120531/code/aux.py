from common import *
from rsi_metrics import prediction_text
tags=index(read('data/tags.jsonl'));s=sha(D/'data/dev.jsonl')
used={};cache=D/'routes/lambda07_filtered_dev/decode_cache'
for p in sorted(cache.glob('*/*/predictions.jsonl.receipt.json')):
 r=load(p);c=r['identity'];name=c['expert'].split('_')[0]
 if name in used or name=='qwen3' or c['manifest_sha256']!=s or c['adapter_sha256'] is not None:continue
 f=p.parent/'predictions.jsonl.gz';assert sha(f)==r['output_sha256']
 x=index(read(f));assert len(x)==r['rows']==74617 and tags.keys()<=x.keys()
 lines('data/'+name+'.jsonl',({'sample_id':i,'prediction':prediction_text(x[i])} for i in tags))
 used[name]=dict(path=str(p),config={k:v for k,v in c.items() if k in ('expert','base_sha256','manifest_sha256','seed','decode_command','adapter_sha256')},sha=sha(f),rows=len(tags))
 print(name,len(x),flush=True)
assert len(used)==4
save('data/aux.json',used)
