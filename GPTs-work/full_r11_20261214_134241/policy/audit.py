from common import *
import random,statistics
def stats():
 util={}
 for f in sorted(Path('jobs').glob('*/util.jsonl')):
  d=f.parent;x=list(read(f));y=[a for a in x if a['phase']=='decode'];z=[a for a in y if a['avg300']!=None]
  if not y:continue
  util[d.name]=dict(job=load('jobs/s5k1214120531-'+d.name+'.id.json')['id'],pci=x[0]['pci'],start=x[0]['at'],end=x[-1]['at'],elapsed=x[-1]['epoch']-x[0]['epoch'],startup=y[0]['stats'][0]['start']-x[0]['epoch'],done=x[-1]['done'],samples=len(x),missing=sum(a['util_pct']==None or a['mem_mib']==None or a['rows_s']==None for a in x),max_gap=max(b['epoch']-a['epoch'] for a,b in zip(x,x[1:])),mean=statistics.mean(a['util_pct'] for a in y),min300=min((a['avg300'] for a in z),default=0),below=[a['at'] for a in z if a['avg300']<50],peak=max(a['mem_mib'] for a in y),throughput=x[-1]['done']/(x[-1]['epoch']-y[0]['stats'][0]['start']),complete=(d/'done.json').exists())
 save('jobs/utilization.json',util);return util
def diff(a,b):
 x=index(read('results/'+a+'/predictions.jsonl'));y=index(read('results/'+b+'/predictions.jsonl'))
 assert x.keys()==y.keys() and len(x)==5000
 ids=[i for i in x if x[i]['prediction']!=y[i]['prediction']]
 save('results/'+a+'/diff_vs_'+b+'.json',dict(count=len(ids),ids=ids))
 return len(ids)
def boot(a,b,N=2000):
 meta=index(read('data/meta.jsonl'));x=list(read('results/'+a+'/units.jsonl'));y=list(read('results/'+b+'/units.jsonl'))
 g=collections.defaultdict(lambda:collections.defaultdict(lambda:[0,0]))
 for r,s in zip(x,y,strict=True):
  assert r['id']==s['id'] and r['words']==s['words']
  key=meta[r['id']]['group'] if r['id'] in meta else r['id']
  v=g[r['dataset']][key];v[0]+=r['edits']-s['edits'];v[1]+=r['words']
 rng=random.Random(1214120534);macro=[];micro=[]
 data=[list(t.values()) for t in g.values()]
 for _ in range(N):
  errors=words=wer=0
  for t in data:
   e=w=0
   for i,j in rng.choices(t,k=len(t)):e+=i;w+=j
   errors+=e;words+=w;wer+=e/w
  macro.append(wer*100/9);micro.append(100*errors/words)
 def ci(v):v.sort();return [v[int(N*.025)],v[int(N*.975)]]
 out=dict(candidate=a,control=b,reps=N,seed=1214120534,macro_pp=ci(macro),micro_pp=ci(micro),groups={d:len(t) for d,t in g.items()})
 save('results/'+a+'/bootstrap_vs_'+b+'.json',out);print(a,b,out['macro_pp'],flush=True)
if __name__=='__main__':
 stats()
 for pair in sys.argv[1:]:
  a,b=pair.split(':');diff(a,b);boot(a,b)

