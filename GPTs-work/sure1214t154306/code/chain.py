from guard import *
from submit import launch
prev,tag=sys.argv[1:3];prior=load(f'jobs/{prev}.json');specs=load(f'jobs/{tag}.json')
assert len(specs)==len(prior)==8 and all(prefix+s['name'] in registered().values() for s in prior)
assert all(Path('weights',m+'.json').is_file() for m in specs[0]['models'])
while specs:
 assert not Path('LOCK.json').exists() and time.time()<explore-600 and not Path('jobs/STOP').exists()
 specs=[s for s in specs if prefix+s['name'] not in registered().values()]
 if not specs:break
 finished=sum(Path('jobs',s['name'],'done.json').exists() for s in prior)
 if finished+len(specs)>8:
  rc,raw=vc('list')
  if rc==0:
   n=min(8-sum(j in raw for j in registered()),finished+len(specs)-8)
   if n>0:
    launch(specs[:n]);specs=specs[n:]
 if specs:time.sleep(10)
print('all submitted',now())
