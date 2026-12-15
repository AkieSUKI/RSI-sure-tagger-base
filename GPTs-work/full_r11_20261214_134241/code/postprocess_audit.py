"""Hold R11 routes and recognizer outputs fixed; disable only the final text rule."""
from common import *
import combine
from concurrent.futures import ProcessPoolExecutor
from metrics import evaluate
def skip(text,r,mode):return text
def disable():combine.clean=skip
if __name__=='__main__':
 t=time.time();tags=index(read('data/tags.jsonl'));raw=combine.collect(tags,0,False)
 ref=index(read('results/R11/predictions.jsonl'))
 with ProcessPoolExecutor(max_workers=8,initializer=disable) as pool:
  before=index(pool.map(combine.decide,((r,raw[i],'main') for i,r in tags.items() if r['dataset']=='spgispeech'),chunksize=128))
 modified=[]
 for i,r in before.items():
  assert r['route']==ref[i]['route'] and combine.clean(r['prediction'],tags[i],'always')==ref[i]['prediction']
  if r['prediction']!=ref[i]['prediction']:modified.append(i)
 lines('results/postprocess_changes.jsonl',({'sample_id':i,'before':before[i]['prediction'],'after':ref[i]['prediction'],'route':before[i]['route']} for i in modified))
 print('changed',len(modified),flush=True)
 ref.update(before)
 evaluate('no_clean',ref,dict(elapsed=time.time()-t,changed=len(modified),mode='SPGISpeech rule disabled'))
