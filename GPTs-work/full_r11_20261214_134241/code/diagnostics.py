from common import *
from views import norm
import random,statistics
def group_metrics(rows):
 by=collections.defaultdict(lambda:dict(edits=0,words=0,items=0,units=0))
 for r in rows:
  a=by[r['dataset']];a['words']+=r['words'];a['edits']+=r['edits'];a['items']+=r['items'];a['units']+=1
 for a in by.values():a['wer']=a['edits']/a['words']*100
 w=sum(a['words'] for a in by.values());e=sum(a['edits'] for a in by.values())
 return dict(items=sum(a['items'] for a in by.values()),words=w,edits=e,micro=e/w*100,macro=statistics.mean(a['wer'] for a in by.values()),domains=len(by),per_domain=by)
def summaries(names):
 ids=set(index(read(OLD/'data/tags.jsonl')));dev={r['sample_id'] for r in read(D/'data/dev.jsonl')}
 group={r['group'] for r in read(D/'data/test_metadata.jsonl') if r['sample_id'] in ids}
 result={}
 for n in names:
  rows=list(read('results/'+n+'/units.jsonl'))
  sets={'full':rows,'old5k':[],'outside5k':[],'unseen_group':[],'dev':[],'extra':[]}
  for r in rows:
   parent=r['dataset'].startswith('earnings22')
   sets['old5k' if parent or r['id'] in ids else 'outside5k'].append(r)
   if r['group'] not in group:sets['unseen_group'].append(r)
   sets['dev' if parent or r['id'] in dev else 'extra'].append(r)
  result[n]={k:group_metrics(v) for k,v in sets.items()}
  z=result[n];assert [v['items'] for v in z.values()]==[75443,5000,70443,21622,74617,826]
  v=load('results/'+n+'/metrics.json');assert z['full']['edits']==v['edits'] and abs(z['full']['macro']-v['macro_wer_9_datasets']*100)<1e-8
  print(n,[(k,round(a['macro'],4),round(a['micro'],4)) for k,a in z.items()],flush=True)
 save('results/splits.json',result)
def bootstrap(n,b,N=2000):
 rows=list(read('results/'+n+'/units.jsonl'));ref=list(read('results/'+b+'/units.jsonl'))
 g=collections.defaultdict(lambda:collections.defaultdict(lambda:[0,0]))
 for r,s in zip(rows,ref,strict=True):
  assert r['id']==s['id'] and r['group']==s['group'] and r['words']==s['words']
  pair=g[r['dataset']][r['group']];pair[0]+=r['edits']-s['edits'];pair[1]+=r['words']
 rng=random.Random(1214134241)
 mac=[];mic=[]
 for _ in range(N):
  we=ww=ma=0
  for gg in g.values():
   data=list(gg.values());e=w=0
   for de,words in rng.choices(data,k=len(data)):e+=de;w+=words
   ma+=e/w;we+=e;ww+=w
  mac.append(ma*100/9);mic.append(we/ww*100)
 def ci(x):x.sort();return [x[N//40],x[N-N//40]]
 save('results/ci_'+b+'.json',dict(base=b,candidate=n,seed=1214134241,N=N,groups={k:len(v) for k,v in g.items()},macro=ci(mac),micro=ci(mic)))
def evidence():
 tags=read('data/tags.jsonl');v=read('results/R11/predictions.jsonl');m=read('results/masked/predictions.jsonl');a=read('results/always/predictions.jsonl')
 c=collections.Counter();routes=collections.defaultdict(collections.Counter)
 with open('results/evidence.jsonl','w') as f:
  for r,x,y,z in zip(tags,v,m,a,strict=True):
   i=r['sample_id'];assert i==x['sample_id']==y['sample_id']==z['sample_id']
   assert x['prediction']==(z if x['route']=='joint' else y)['prediction']
   assert y['route']==('context' if r['route']=='context' else 'consensus')
   routes[r['dataset']][r['route']]+=1
   delta=x['prediction']!=y['prediction'];words=delta and norm(x['prediction'])!=norm(y['prediction'])
   c['count']+=1;c['route']+=x['route']!=y['route'];c['raw']+=delta;c['normalized']+=words
   f.write(json.dumps(dict(sample_id=i,route=r['route'],masked=y['route'],output_changed=delta,words_changed=words,fields={k:r[k] for k in ('snr_db','dnsmos_sig','speaker_overlap','multi_speaker','any_external_noise')}))+'\n')
 assert c['count']==75443 and c['route']==48070
 save('results/evidence.json',dict(counts=c,routes=routes));print(c,flush=True)
if __name__=='__main__':
 names=['R0','R11'] if 'main' in sys.argv else ['R0','R11','masked','always']
 summaries(names)
 if len(names)>2:evidence()
 for b in ('R0','masked','always'):
  if b in names and not Path('results/ci_'+b+'.json').exists():bootstrap('R11',b)
