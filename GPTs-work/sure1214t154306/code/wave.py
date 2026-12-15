from guard import *
from submit import launch
stage=sys.argv[1];specs=load('jobs/'+stage+'.json')
prev=['train-as3','train-au3'] if stage=='early' else [s['name'] for s in load('jobs/da1.json')]
assert stage in ('early','late')
def safe():
 assert not Path('jobs/STOP').exists() and time.time()<explore-600 and not Path('LOCK.json').exists()
while not all(Path('jobs',x,'done.json').exists() for x in prev):
 safe();time.sleep(4)
if stage=='early':subprocess.run([sys.executable,'-B','code/bind.py',*specs[0]['models']],check=True)
while True:
 safe()
 rc,raw=vc('list')
 if rc==0 and sum(k in raw for k in registered())+len(specs)<=8:break
 time.sleep(5)
safe();launch(specs)
