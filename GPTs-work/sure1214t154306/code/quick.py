from common import *
from qwen3_full_dev_worker import batches
from rsi_metrics import score
from score import evalrows
def build():
 selected=[];allpacks=[]
 for k in range(16):
  rows=list(read(f'data/dev{k:02}.jsonl'))
  for j,b in enumerate(batches(rows,48,560)):
   good=any(x['dataset'].startswith('earnings') for x in b) or int(h(430,(k,j))[:8],16)%8==0
   allpacks.append([k,j,b])
   if good:selected.append([k,j])
 ids=set(map(tuple,selected))
 save('data/quick.json',selected)
 lines('data/quick.plan',(v for v in allpacks if tuple(v[:2]) in ids))
 ix=[x for k,j,b in allpacks if (k,j) in ids for x in b]
 print(len(ix),len(ids),sum(x['duration_sec'] for x in ix)/3600,collections.Counter(x['dataset'] for x in ix),flush=True)
def finished_rows(p):
 with open(p,'rb') as f:
  for line in f:
   if line.endswith(b'\n'):yield json.loads(line)
def calc(model):
 idx={x['sample_id'] for k,j,b in read('data/quick.plan') for x in b}
 rows=[r for r in evalrows('dev') if r['sample_id'] in idx]
 if model=='base':raw=read('data/base.jsonl')
 else:raw=(r for p in Path('jobs').glob('*/lane*.'+model+'.jsonl') for r in finished_rows(p))
 pred=index(r for r in raw if r['sample_id'] in idx)
 assert pred.keys()==idx
 s=score(rows,pred);save('results/quick-'+model+'.json',s)
 print(model,s['items'],s['macro_wer_9_datasets']*100,s['micro_wer']*100,s['edits'],flush=True)
if __name__=='__main__':
 for arg in sys.argv[1:]:
  if arg=='build':build()
  else:calc(arg)
