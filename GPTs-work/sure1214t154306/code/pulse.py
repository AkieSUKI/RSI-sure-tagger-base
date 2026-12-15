from guard import *
from statistics import mean
def pulse():
 agg=collections.defaultdict(list);active=[]
 for p in Path('jobs').glob('*/util.jsonl'):
  d=p.parent
  if d.name in ['train-as','train-au','train-as2','train-au2']:continue
  r=list(read(p))
  if not r:continue
  x=r[-1];fin=(d/'done.json').exists()
  if not fin:
   active.append((d.name,x['avg300']));age=time.time()-x['epoch']
   if age>32 or (x['avg300']!=None and x['avg300']<50):print('CHECK',d.name,round(age),x['avg300'])
  if d.name.startswith('train'):
   if not fin:print(d.name, [s['step'] for s in x['stats']])
   continue
  for f in d.glob('lane*.*.jsonl'):
   if f.name.count('.')!=2:continue
   m=f.name.split('.')[1];agg[d.name.split('-')[0]+':'+m].append(sum(1 for ln in open(f,'rb') if ln.endswith(b'\n')))
 wins=[x for _,x in active if x!=None]
 print(now(),len(active),'live; 5min min/avg',round(min(wins),1) if wins else '-',round(mean(wins),1) if wins else '-',dict((k,sum(a)) for k,a in sorted(agg.items())),flush=True)
if __name__=='__main__':pulse()
