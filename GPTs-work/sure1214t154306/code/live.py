from guard import *
import statistics
from collections import Counter
pfx=Path('jobs'); counts=Counter();g=[];ph=[];live=[];sums=Counter();faults=[]
for jid,name in registered().items():
 k=name[len(prefix):];d=pfx/k
 if k in ('train-as','train-au','train-as2','train-au2'):continue
 if (d/'done.json').exists():continue
 q=d/'util.jsonl'
 live.append(k)
 if not q.exists():ph.append(k+' loading');continue
 with open(q,'rb') as f:
  f.seek(max(0,q.stat().st_size-10000));items=[z for z in f if z.endswith(b'\n')];v=json.loads(items[-1])
 win=v['avg300']
 if win!=None:g.append(win)
 if win!=None and win<50 or time.time()-v['epoch']>35:faults.append([k,win,round(time.time()-v['epoch'])])
 if k.startswith('train'):
  ph.append(k+' '+str([x['step'] for x in v['stats']]))
 else:
  for x in v['stats']:
   m=x['model'];counts[m]+=1;sums[m]+=x['n']
print(now()[11:19],len(live),'live',ph,dict(counts),'5-min min/avg',([round(min(g),2),round(statistics.mean(g),2)] if g else []),'flags',faults,flush=True)
for n in ['de','df','ft']:
 if (pfx/(n+'.json')).exists():
  jobs=load(pfx/(n+'.json'))
  ready=sum((pfx/j['name']/'done.json').is_file() for j in jobs)
  print(n,sum(k.startswith(prefix+n+'-') for k in registered().values()),'submitted',ready,'done',end='; ')
print()
