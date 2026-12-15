from submit import launch
from guard import *
tag=sys.argv[1]
specs=load(f'jobs/{tag}.json')
assert len(specs)<=8 and all(prefix+s['name'] not in registered().values() for s in specs)
for s in specs:
 if s['type']=='decode':
  for m in s['models']:assert Path('weights',m+'.json').exists()
 else:
  c=load(s['config']);assert sha(c['file'])==c['sha']
assert load('jobs/limit16.json')['limit']==16
while specs:
 assert not Path('LOCK.json').exists() and time.time()<explore-600 and not Path('jobs/STOP').exists()
 if sum(not Path('jobs',z[len(prefix):],'done.json').exists() and z[len(prefix):] not in ['train-as','train-au','train-as2','train-au2'] for z in registered().values())<16:
  rc,raw=vc('list')
  if not rc:
   n=16-sum(j in raw for j in registered())
   if n>0:
    launch(specs[:n]);specs=specs[n:]
 if specs:time.sleep(6)
print('submitted',tag,now())
