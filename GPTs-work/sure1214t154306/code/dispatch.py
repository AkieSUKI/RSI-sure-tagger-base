from guard import *
from submit import launch
tr=load('jobs/trainBC.json');late=load('jobs/late.json')
work=tr+late
assert not Path('LOCK.json').exists()
while work:
 if time.time()>explore-1800 or Path('jobs/STOP').exists() or Path('LOCK.json').exists():raise TimeoutError()
 # Wait for confirmed releases, including VC cleanup after the last process exits.
 work=[s for s in work if prefix+s['name'] not in registered().values()]
 if not work:break
 active=[x[len(prefix):] for x in registered().values() if x[len(prefix):].startswith(('da1-','da2-','train-b','train-c')) and not Path('jobs',x[len(prefix):],'done.json').exists()]
 count=8-len(active)
 if count>0:
  rc,raw=vc('list')
  if not rc:
   count=min(count,8-sum(k in raw for k in registered()))
   if count>0:
    print(now(),'next',work[:count],flush=True)
    launch(work[:count])
    work=work[count:]
 if work:time.sleep(6)
print(now(),'scheduled',flush=True)
