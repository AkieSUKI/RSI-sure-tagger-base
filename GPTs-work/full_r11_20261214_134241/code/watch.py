from guard import *
import statistics
def event(action,**kw):
 with open('logs/watch.jsonl','a') as f:f.write(json.dumps(dict(time=now(),action=action,**kw))+'\n')
def run(phase):
 event('score',phase=phase)
 return subprocess.Popen([sys.executable,'-B','code/combine.py',str(phase)],stdout=open(f'logs/score{phase}.log','w'),stderr=subprocess.STDOUT)
if __name__=='__main__':
 tasks={}
 while time.time()<hard-120:
  count=0;done=0;first=0;alerts=[];util=[];m=collections.Counter()
  for j in range(16):
   ds=sorted(d for d in Path('jobs').glob(f'c{j:02}*') if d.is_dir());d=ds[-1]
   try:x=list(read(d/'util.jsonl'))[-1]
   except Exception as ex:alerts.append([j,str(ex)]);continue
   finished=(d/'done.json').exists()
   if finished:done+=1
   if not finished and time.time()-x['epoch']>36:alerts.append([j,'monitor_stale'])
   if x['low_since']:alerts.append([j,'boost',x['avg300']])
   if x['avg300']!=None:util.append(x['avg300'])
   for s in x['stats']:
    count+=s['n']+s.get('prior',0);g=s.get('group','startup');m[g]+=1
    if g.startswith('1_') or finished:first+=1
  event('sample',done=done,phase0_lanes=first,count=count,groups=m,alerts=alerts,min_rolling=min(util,default=None),mean_rolling=statistics.mean(util) if util else None)
  if first==32 and 0 not in tasks:tasks[0]=run(0)
  if done==16 and 1 not in tasks:tasks[1]=run(1)
  if len(tasks)==2 and all(p.poll()!=None for p in tasks.values()):
   event('complete',codes={k:p.returncode for k,p in tasks.items()});break
  if Path('jobs/STOP').exists() and done<16:break
  time.sleep(15)
