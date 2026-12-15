from common import *
from concurrent.futures import ThreadPoolExecutor
pool=load('data/pool.json')
for k,v in load(P/'subset_receipt.json')['artifacts'].items():
 if k in ('candidates','assignments','predictions'):assert pool['inputs'][str(P/Path(v['path']).name)]==v['sha256']
def join(pair):
 path,rows=pair
 assert sha(path)==pool['sources'][path]
 with gzip.open(path,'rb') as f:
  idx=0
  for r in rows:
   assert idx<r['source_record_index']
   while idx<r['source_record_index']:s=next(f);idx+=1
   x=json.loads(s);assert x['id']==r['sample_id'] and x['pcm_float32_sha256']==r['pcm_float32_sha256']
   assert hashlib.sha256(x['text'].encode()).hexdigest()==x['text_sha256']
   r['gt']=x['text']
 return rows
import itertools
def chunks():
 for k,g in itertools.groupby(read('data/candidates.jsonl'),key=lambda x:x['source_manifest']):
  yield k,list(g)
with ThreadPoolExecutor(6) as tp,open('data/gt.jsonl','w') as f:
 n=0
 for k,rs in enumerate(tp.map(join,chunks())):
  for r in rs:f.write(json.dumps(r,separators=(',',':'))+'\n')
  n+=len(rs)
  if k%20==0:print(now(),k,n,rs[0]['family'],rs[0]['gt'],flush=True)
assert n==pool['retained']
print('done',now(),n)
